"""Batched sampling: greedy, temperature, top-k, top-p, and the checks before any draw.

Every test builds logits whose right answer is known: a distinct maximum for the greedy
and truncation cases, and a closed-form distribution for the statistical ones. The
statistical tests draw many rows of one logit vector as one batch from one seeded
generator, so they run the whole stochastic pipeline once and compare frequencies with
the exact probabilities. Each tolerance carries the measurement it comes from.

The CPU cases run in the fast gate and the MPS cases (marker ``mps``) in the MPS gate. The
``device`` fixture is duplicated per test file on purpose.
"""

import dataclasses
import math

import pytest
import torch

from nanoserve.config import SamplingParams, default_dtype
from nanoserve.engine import SamplingMetadata, build_sampling_metadata, sample
from nanoserve.engine.sampler import _truncate_sorted


@pytest.fixture(params=["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def device(request):
    return request.param


N_ROWS = 40_000
FP32_MAX = float(torch.finfo(torch.float32).max)
INT64_MAX = 2**63 - 1

# Each tolerance is the larger of ten times the measured deviation and five sigma of the
# binomial, sigma = sqrt(p (1 - p) / N_ROWS) at the most likely token, rounded up to one
# significant digit. The measurement is the largest absolute gap between a frequency and its
# exact probability for the seed the test uses, taken on an Apple M6 with torch 2.15.0 (the
# draws are deterministic there, so the test sees the measured value again). Each test also
# asserts that its wrong variant lies at least SEPARATION tolerances from the right answer.
SEPARATION = 4

# TEMP_TOL. p = 0.506: sigma = sqrt(0.506 * 0.494 / 40000) = 0.00250, five sigma = 0.0125.
#   measured (seed 6151): cpu 0.00257 (ten times is 0.0257), mps 0.00135 (0.0135).
#   The temperature-ignored variant is 0.159 away: 5.3 tolerances on cpu, 7.9 on mps.
TEMP_TOL = {"cpu": 0.03, "mps": 0.02}
TEMP_ROW = [2.0, 1.0, 0.0, -50.0]
TEMP_SEED = 6151

# TOPK_TOL. Worst p = 0.668 for k = 2 (sigma 0.00235, five sigma 0.0118) and 0.423 for the
#   full vector (sigma 0.00247, five sigma 0.0123), over k = 2 and the four keep-everything
#   cases. measured (seed 7283): cpu 0.00176 (ten times is 0.0176), mps 0.00287 (0.0287).
#   The cut-ignored variant is 0.246 away: 8.2 tolerances on cpu, 12.3 on mps.
TOPK_TOL = {"cpu": 0.02, "mps": 0.03}
TOPK_ROW = [1.5, 0.3, 2.2, -0.4, 0.9, 1.1, -1.0]
TOPK_SEED = 7283

# TOPP_TOL. Worst p = 0.6875 for p = 0.6 (sigma 0.00232, five sigma 0.0116) and 0.55 for the
#   full vector (sigma 0.00249, five sigma 0.0124). measured (seed 3917): cpu 0.00248 (ten
#   times is 0.0248), mps 0.00175 (0.0175). The no-nucleus variant is 0.1375 away from the
#   two-token answer: 4.6 tolerances on cpu, 6.9 on mps; the one-token variant is 0.3125 away.
TOPP_TOL = {"cpu": 0.03, "mps": 0.02}
TOPP_ROW = [math.log(p) for p in (0.12, 0.55, 0.08, 0.25)]
TOPP_SEED = 3917

# THIRDS_TOL. p = 1/3: sigma = sqrt((1/3) (2/3) / 40000) = 0.00236, five sigma = 0.0118.
#   measured (seed 5501): cpu 0.00172 (ten times is 0.0172), mps 0.00457 (0.0457).
#   Dividing by the temperature of 1.0 instead of the huge one would give about 0.58, 0.26
#   and 0.13 for the three kept ids, which is 0.25 away; leaving the cut off would draw the
#   fourth id a quarter of the time, and the test asserts it is never drawn.
THIRDS_TOL = {"cpu": 0.02, "mps": 0.05}
THIRDS_ROW = [0.5, 2.0, -1.0, 1.2]
THIRDS_SEED = 5501


def generator(seed, device):
    return torch.Generator(device).manual_seed(seed)


def rows_of(row, n, device, dtype=torch.float32):
    return torch.tensor(row, dtype=dtype).repeat(n, 1).to(device)


def draw_many(row, params, device, seed, n=N_ROWS):
    """Draw ``n`` tokens from one logit vector, as one batch from one seeded generator."""
    meta = build_sampling_metadata([params] * n, device)
    return sample(rows_of(row, n, device), meta, [generator(seed, device)] * n)


def frequencies(tokens, vocab):
    return torch.bincount(tokens.cpu(), minlength=vocab).double() / tokens.numel()


def exact_probs(row, temperature=1.0, keep=None):
    """The exact distribution: softmax of the scaled logits over the kept ids."""
    logits = torch.tensor(row, dtype=torch.float64) / temperature
    ids = list(range(len(row))) if keep is None else list(keep)
    probs = torch.zeros(len(row), dtype=torch.float64)
    probs[ids] = torch.softmax(logits[ids], dim=-1)
    return probs


def deviation(freq, expected):
    return (freq - expected).abs().max().item()


def stochastic(**kwargs):
    return SamplingParams(temperature=kwargs.pop("temperature", 1.0), **kwargs)


def greedy_meta(n, device, **kwargs):
    return build_sampling_metadata([SamplingParams(temperature=0.0, **kwargs)] * n, device)


def state(generator_):
    return generator_.get_state().clone()


# Greedy ----------------------------------------------------------------------------------


def test_greedy_is_argmax_and_ignores_top_k_top_p_and_generator(device):
    logits = torch.tensor(
        [
            [0.3, 2.9, -1.0, 0.8, 1.7],
            [4.5, 0.1, 0.2, 3.9, 4.4],
            [-2.0, -3.0, -0.5, -4.0, -2.5],
        ],
        device=device,
    )
    params = [
        SamplingParams(temperature=0.0, top_k=1, top_p=0.01),
        SamplingParams(temperature=0.0, top_k=3, top_p=0.5),
        SamplingParams(temperature=0.0),
    ]
    meta = build_sampling_metadata(params, device)
    expected = [1, 0, 2]
    assert sample(logits, meta, [None, None, None]).tolist() == expected
    # A greedy row's generator is ignored, and it is not advanced either.
    g = generator(11, device)
    before = state(g)
    assert sample(logits, meta, [g, None, g]).tolist() == expected
    assert torch.equal(state(g), before)


def test_greedy_is_decided_by_is_greedy_alone(device):
    """A hand-built metadata with a positive temperature and ``is_greedy`` set is greedy.

    The logits are nearly flat, so a sampler that looked at the temperature would draw
    other tokens within a few rows.
    """
    n = 64
    logits = rows_of([0.10, 0.12, 0.11, 0.09, 0.13, 0.08], n, device)
    meta = SamplingMetadata(
        temperatures=torch.ones(n, dtype=torch.float32, device=device),
        top_k=torch.full((n,), -1, dtype=torch.int64, device=device),
        top_p=torch.ones(n, dtype=torch.float32, device=device),
        is_greedy=torch.ones(n, dtype=torch.bool, device=device),
    )
    assert sample(logits, meta, [None] * n).tolist() == [4] * n


# Temperature -----------------------------------------------------------------------------


def test_temperature_scales_the_distribution(device):
    freq = frequencies(
        draw_many(TEMP_ROW, stochastic(temperature=2.0), device, TEMP_SEED), len(TEMP_ROW)
    )
    expected = exact_probs(TEMP_ROW, temperature=2.0)
    assert deviation(freq, expected) <= TEMP_TOL[device]
    # The temperature-ignored variant draws from softmax(TEMP_ROW), which is further from
    # the right answer than the tolerance by the factor asserted here.
    ignored = exact_probs(TEMP_ROW, temperature=1.0)
    assert deviation(ignored, expected) > SEPARATION * TEMP_TOL[device]


# Top-k and top-p -------------------------------------------------------------------------


def test_top_k_keeps_exactly_k_and_renormalizes(device):
    vocab = len(TOPK_ROW)
    freq = frequencies(draw_many(TOPK_ROW, stochastic(top_k=2), device, TOPK_SEED), vocab)
    expected = exact_probs(TOPK_ROW, keep=[2, 0])
    assert (freq[[1, 3, 4, 5, 6]] == 0).all()
    assert deviation(freq, expected) <= TOPK_TOL[device]
    # Ignoring the cut would give the full softmax, which is further away than the tolerance.
    assert deviation(exact_probs(TOPK_ROW), expected) > SEPARATION * TOPK_TOL[device]

    everything = exact_probs(TOPK_ROW)
    for k in (vocab, vocab + 1, 2**40, INT64_MAX):
        freq = frequencies(draw_many(TOPK_ROW, stochastic(top_k=k), device, TOPK_SEED), vocab)
        assert deviation(freq, everything) <= TOPK_TOL[device], k


def test_top_p_keeps_the_smallest_set_reaching_p(device):
    # The probabilities are 0.12, 0.55, 0.08, 0.25 for ids 0 to 3, so the descending
    # order is ids 1, 3, 0, 2.
    vocab = len(TOPP_ROW)
    cases = {
        0.6: exact_probs(TOPP_ROW, keep=[1, 3]),  # 0.55 is below 0.6, 0.80 reaches it
        0.5: exact_probs(TOPP_ROW, keep=[1]),  # 0.55 alone reaches 0.5
        1.0: exact_probs(TOPP_ROW),
        1e-9: exact_probs(TOPP_ROW, keep=[1]),
    }
    for top_p, expected in cases.items():
        freq = frequencies(draw_many(TOPP_ROW, stochastic(top_p=top_p), device, TOPP_SEED), vocab)
        assert deviation(freq, expected) <= TOPP_TOL[device], top_p
        if top_p in (0.5, 1e-9):
            assert freq[1] == 1.0
    # Keeping the nucleus matters: the full distribution is further from the two-token
    # answer than the tolerance.
    assert deviation(cases[1.0], cases[0.6]) > SEPARATION * TOPP_TOL[device]
    assert deviation(cases[0.5], cases[0.6]) > SEPARATION * TOPP_TOL[device]


def test_top_k_and_top_p_combine(device):
    """The nucleus is taken over the top-k survivors, not over the full distribution.

    The probabilities are 0.3, 0.4, 0.3. Top-k 2 keeps the 0.4 token and one 0.3 token,
    which renormalize to about 0.57 and 0.43. The 0.57 already reaches ``top_p`` 0.5, so
    only the 0.4 token survives. On the full distribution 0.4 is below 0.5 and a second
    token would stay.
    """
    row = [math.log(p) for p in (0.3, 0.4, 0.3)]
    tokens = draw_many(row, stochastic(top_k=2, top_p=0.5), device, 2087, n=2000)
    assert set(tokens.tolist()) == {1}


def test_truncate_sorted_masks(device):
    def run(logits, top_k, top_p):
        logits = torch.tensor(logits, dtype=torch.float32, device=device)
        k = torch.tensor(top_k, dtype=torch.int64, device=device)
        p = torch.tensor(top_p, dtype=torch.float32, device=device)
        return torch.isfinite(_truncate_sorted(logits, k, p)).tolist()

    # Probabilities 0.5, 0.5 - 1e-9 and 1e-9: the exclusive cumulative sum reaches 1.0 at the
    # tail in float32, so the cut would drop it, and top_p of 1.0 skips the cut.
    tail = [[math.log(0.5), math.log(0.5 - 1e-9), math.log(1e-9)]]
    assert run(tail, [-1], [1.0]) == [[True, True, True]]
    assert run(tail, [-1], [1e-9]) == [[True, False, False]]

    # Two exact halves: the exclusive cumulative sum before the second is exactly 0.5, so
    # top_p of 0.5 is reached (the comparison is "at least") and one token stays, while a
    # hair above 0.5 keeps both.
    halves = [[0.0, 0.0, -50.0]]
    assert run(halves, [-1], [0.5]) == [[True, False, False]]
    assert run(halves, [-1], [0.51]) == [[True, True, False]]

    # The first entry survives even a top_p of zero, so a row never becomes empty.
    assert run(halves, [-1], [0.0]) == [[True, False, False]]

    # Top-k keeps k entries by rank, and ties do not change the count. Zero and negative
    # values disable the cut.
    ties = [[1.0, 1.0, 1.0, 1.0, 0.0]]
    assert sum(run(ties, [2], [1.0])[0]) == 2
    assert sum(run(ties, [4], [1.0])[0]) == 4
    assert sum(run(ties, [0], [1.0])[0]) == 5
    assert sum(run(ties, [-3], [1.0])[0]) == 5

    # Rows are independent, and the first entry is never removed.
    rows = [[2.0, 1.0, 0.0, -1.0]] * 3
    assert run(rows, [1, 3, -1], [1.0, 1.0, 1e-9]) == [
        [True, False, False, False],
        [True, True, True, False],
        [True, False, False, False],
    ]


# Overflow and temperature extremes -------------------------------------------------------


def test_scaling_overflow_is_clamped_not_nan(device):
    n = 64
    params = [stochastic(temperature=1e-5)] * n
    meta = build_sampling_metadata(params, device)
    logits = rows_of([1e34, 0.0, -1e34, 5.0], n, device)
    tokens = sample(logits, meta, [generator(41, device)] * n)
    assert tokens.tolist() == [0] * n


def test_negative_scaling_overflow_keeps_masked_entries_masked(device):
    """Every finite entry scales to minus infinity, yet the row is still a distribution.

    The three finite entries become equally unlikely and the masked entry stays impossible.
    """
    n = 600
    meta = build_sampling_metadata([stochastic(temperature=1e-5)] * n, device)
    logits = rows_of([-1e34, -1e34, -math.inf, -2e34], n, device)
    tokens = sample(logits, meta, [generator(43, device)] * n)
    assert 2 not in tokens.tolist()
    assert {0, 1, 3} <= set(tokens.tolist())


def test_temperature_below_float32_range_acts_as_the_minimum(device):
    """A temperature of 1e-50 is stored as 0.0, and the sampler clamps it before dividing.

    Without the clamp the logit 0.0 would turn into 0 / 0, which is NaN.
    """
    n = 64
    meta = build_sampling_metadata([stochastic(temperature=1e-50)] * n, device)
    assert meta.temperatures.tolist() == [0.0] * n
    logits = rows_of([0.0, 0.7, -0.4, 0.3], n, device)
    tokens = sample(logits, meta, [generator(45, device)] * n)
    assert tokens.tolist() == [1] * n


def test_infinite_temperature_in_a_hand_built_meta_is_clamped(device):
    """A temperature of infinity would turn a masked logit into NaN, so it is clamped."""
    n = 64
    meta = SamplingMetadata(
        temperatures=torch.full((n,), math.inf, dtype=torch.float32, device=device),
        top_k=torch.full((n,), -1, dtype=torch.int64, device=device),
        top_p=torch.ones(n, dtype=torch.float32, device=device),
        is_greedy=torch.zeros(n, dtype=torch.bool, device=device),
    )
    logits = rows_of([0.5, -math.inf, 1.5, 0.0], n, device)
    tokens = sample(logits, meta, [generator(47, device)] * n)
    assert 1 not in tokens.tolist()


def test_huge_temperature_is_uniform_not_nan(device):
    params = stochastic(temperature=1e300, top_k=3)
    meta = build_sampling_metadata([params], device)
    assert meta.temperatures.dtype is torch.float32
    assert torch.isfinite(meta.temperatures).all()
    assert meta.temperatures.item() == FP32_MAX

    freq = frequencies(draw_many(THIRDS_ROW, params, device, THIRDS_SEED), len(THIRDS_ROW))
    # The three highest logits are ids 1, 3 and 0, each drawn about a third of the time.
    expected = exact_probs([0.0] * 4, keep=[1, 3, 0])
    assert freq[2] == 0
    assert deviation(freq, expected) <= THIRDS_TOL[device]


def test_tiny_temperature_is_nearly_greedy(device):
    n = 200
    meta = build_sampling_metadata([stochastic(temperature=1e-7)] * n, device)
    logits = rows_of([0.2, 1.2, 0.7, -0.3, 0.9], n, device)
    tokens = sample(logits, meta, [generator(53, device)] * n)
    assert tokens.tolist() == [1] * n


# Batches and shapes ----------------------------------------------------------------------


def test_mixed_batch_rows_use_their_own_parameters(device):
    logits = torch.tensor(
        [
            [0.1, 0.2, 0.0, 0.3, 2.0, 0.4],  # greedy: argmax 4 whatever top-k and top-p say
            [0.0, 60.0, 0.5, 0.2, 0.1, 0.3],  # pure temperature, gap far above the noise
            [0.2, 0.1, 0.3, 0.0, 0.4, 0.9],  # top-k 1: the largest, 5
            [0.4, 0.3, 1.1, 0.2, 0.5, 0.1],  # top-p near zero: the largest, 2
            [3.0, 0.1, 0.2, 0.3, 0.0, 0.4],  # greedy: argmax 0
        ],
        device=device,
    )
    params = [
        SamplingParams(temperature=0.0, top_k=3, top_p=0.4),
        SamplingParams(temperature=0.5),
        SamplingParams(temperature=1.5, top_k=1),
        SamplingParams(temperature=1.0, top_p=1e-9),
        SamplingParams(temperature=0.0),
    ]
    meta = build_sampling_metadata(params, device)
    shared = generator(59, device)
    other = generator(61, device)
    for gens in ([None, shared, shared, shared, None], [None, shared, other, shared, None]):
        for _ in range(10):
            assert sample(logits, meta, gens).tolist() == [4, 1, 5, 2, 0]


def test_zero_rows_returns_empty_long_tensor(device):
    logits = torch.empty(0, 5, device=device)
    meta = build_sampling_metadata([], device)
    out = sample(logits, meta, [])
    assert out.shape == (0,)
    assert out.dtype is torch.int64
    assert out.device.type == device


def test_output_dtype_and_device(device):
    logits = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.5, 0.2, 0.9]], device=device)
    params = [SamplingParams(temperature=0.0), stochastic(), stochastic(top_k=2)]
    g = generator(67, device)
    out = sample(logits, build_sampling_metadata(params, device), [None, g, g])
    assert out.dtype is torch.int64
    assert out.shape == (3,)
    assert out.device == logits.device


def test_bf16_logits_equal_their_float32_upcast(device):
    if device == "mps" and default_dtype("mps") is not torch.bfloat16:
        pytest.skip("BF16 is not available on this MPS build")
    n = 64
    cpu = torch.Generator().manual_seed(5)
    # Distinct multiples of 0.25, exact in BF16, so the greedy rows have no ties.
    values = torch.stack([torch.randperm(9, generator=cpu) for _ in range(n)]).float() * 0.25 - 1.0
    bf16 = values.to(torch.bfloat16).to(device)
    assert torch.equal(bf16.float(), values.to(device))
    params = [SamplingParams(temperature=0.0)] * 16 + [
        stochastic(temperature=0.7, top_k=5, top_p=0.9)
    ] * (n - 16)
    meta = build_sampling_metadata(params, device)
    low = sample(bf16, meta, [None] * 16 + [generator(71, device)] * (n - 16))
    high = sample(bf16.float(), meta, [None] * 16 + [generator(71, device)] * (n - 16))
    assert torch.equal(low, high)


def test_realistic_vocab_size(device):
    vocab = 151936
    cpu = torch.Generator().manual_seed(9)
    logits = torch.randn(3, vocab, generator=cpu).to(device)
    top5 = torch.topk(logits, 5, dim=-1).indices.cpu()
    meta = build_sampling_metadata([stochastic(top_k=5)] * 3, device)
    g = generator(73, device)
    for _ in range(10):
        tokens = sample(logits, meta, [g] * 3).cpu()
        for row in range(3):
            assert tokens[row].item() in top5[row].tolist()


# Validation before any draw --------------------------------------------------------------


@pytest.mark.parametrize("bad", ["nan", "inf", "all_neg_inf"])
@pytest.mark.parametrize("greedy_bad", [True, False], ids=["greedy-row", "stochastic-row"])
def test_non_finite_logits_raise_without_consuming_generators(device, bad, greedy_bad):
    good = [0.2, 1.1, 0.4, 0.9]
    bad_row = {
        "nan": [0.2, math.nan, 0.4, 0.9],
        "inf": [0.2, math.inf, 0.4, 0.9],
        "all_neg_inf": [-math.inf] * 4,
    }[bad]
    logits = torch.tensor([good, bad_row, good], device=device)
    params = [
        stochastic(),
        SamplingParams(temperature=0.0) if greedy_bad else stochastic(),
        stochastic(),
    ]
    meta = build_sampling_metadata(params, device)
    g = generator(79, device)
    other = generator(83, device)
    gens = [g, None if greedy_bad else g, other]
    before = state(g), state(other)
    with pytest.raises(ValueError, match="row 1"):
        sample(logits, meta, gens)
    assert torch.equal(state(g), before[0])
    assert torch.equal(state(other), before[1])


def test_some_negative_infinity_with_a_finite_maximum_is_accepted(device):
    logits = torch.tensor(
        [[-math.inf, 1.0, -math.inf, 0.5], [0.0, -math.inf, -math.inf, -math.inf]]
    )
    meta = build_sampling_metadata([stochastic(), SamplingParams(temperature=0.0)], device)
    out = sample(logits.to(device), meta, [generator(89, device), None])
    assert out[0].item() in (1, 3)
    assert out[1].item() == 0


def bad_cases(device):
    """Each case is ``(logits, meta, generators)`` that must be rejected, plus the live generators."""
    g = generator(97, device)
    logits = torch.tensor([[0.2, 1.1, 0.4, 0.9, 0.0]] * 3, device=device)
    meta = build_sampling_metadata([stochastic(temperature=0.8)] * 3, device)
    gens = [g] * 3
    elsewhere = "cpu" if device == "mps" else "meta"
    wrong_place = SamplingMetadata(
        temperatures=torch.empty(3, dtype=torch.float32, device=elsewhere),
        top_k=torch.empty(3, dtype=torch.int64, device=elsewhere),
        top_p=torch.empty(3, dtype=torch.float32, device=elsewhere),
        is_greedy=torch.empty(3, dtype=torch.bool, device=elsewhere),
    )
    mixed = build_sampling_metadata(
        [SamplingParams(temperature=0.0), stochastic(), stochastic()], device
    )
    cases = {
        "logits-1d": (logits[0], meta, gens),
        "logits-3d": (logits.unsqueeze(0), meta, gens),
        "logits-integer": (logits.long(), meta, gens),
        "no-vocabulary": (logits[:, :0], meta, gens),
        "temperatures-length": (
            logits,
            dataclasses.replace(meta, temperatures=meta.temperatures[:2]),
            gens,
        ),
        "top-k-length": (logits, dataclasses.replace(meta, top_k=meta.top_k[:2]), gens),
        "top-p-2d": (logits, dataclasses.replace(meta, top_p=meta.top_p.unsqueeze(1)), gens),
        "is-greedy-length": (
            logits,
            dataclasses.replace(meta, is_greedy=torch.cat([meta.is_greedy, meta.is_greedy])),
            gens,
        ),
        "temperatures-dtype": (
            logits,
            dataclasses.replace(meta, temperatures=meta.temperatures.half()),
            gens,
        ),
        "top-k-dtype": (logits, dataclasses.replace(meta, top_k=meta.top_k.int()), gens),
        "top-p-dtype": (logits, dataclasses.replace(meta, top_p=meta.top_p.half()), gens),
        "is-greedy-dtype": (
            logits,
            dataclasses.replace(meta, is_greedy=meta.is_greedy.to(torch.uint8)),
            gens,
        ),
        "meta-device": (logits, wrong_place, gens),
        "generators-short": (logits, meta, [g, g]),
        "generators-long": (logits, meta, [g, g, g, g]),
        "stochastic-row-without-generator": (logits, mixed, [None, g, None]),
        "generator-not-a-generator": (logits, meta, [g, g, 7]),
    }
    if device == "mps":
        cases["generator-on-the-wrong-device"] = (logits, meta, [g, torch.Generator("cpu"), g])
    return g, cases


def bad_case_ids():
    return list(bad_cases("cpu")[1]) + ["generator-on-the-wrong-device"]


@pytest.mark.parametrize("case", bad_case_ids())
def test_bad_inputs_rejected_before_any_draw(device, case):
    g, cases = bad_cases(device)
    if case not in cases:
        pytest.skip("this case needs a second device type")
    logits, meta, gens = cases[case]
    before = state(g)
    with pytest.raises(ValueError):
        sample(logits, meta, gens)
    assert torch.equal(state(g), before)


# Packing ---------------------------------------------------------------------------------


def test_build_sampling_metadata_packs_in_row_order(device):
    params = [
        SamplingParams(temperature=0.75, top_k=40, top_p=0.9),
        SamplingParams(temperature=0.0, top_k=-1, top_p=1.0),
        SamplingParams(temperature=1.5, top_k=INT64_MAX, top_p=0.25),
        SamplingParams(temperature=1e-7),
        SamplingParams(temperature=1e-50),
    ]
    meta = build_sampling_metadata(params, device)
    assert meta.temperatures.dtype is torch.float32
    assert meta.top_k.dtype is torch.int64
    assert meta.top_p.dtype is torch.float32
    assert meta.is_greedy.dtype is torch.bool
    for tensor in (meta.temperatures, meta.top_k, meta.top_p, meta.is_greedy):
        assert tensor.shape == (5,)
        assert tensor.device.type == device
    assert meta.temperatures[:3].tolist() == pytest.approx([0.75, 0.0, 1.5])
    assert meta.top_k.tolist() == [40, -1, INT64_MAX, -1, -1]
    assert meta.top_p[:3].tolist() == pytest.approx([0.9, 1.0, 0.25])
    # Only a temperature of exactly zero is greedy; 1e-7 and 1e-50 are stochastic.
    assert meta.is_greedy.tolist() == [False, True, False, False, False]
    # A temperature too small for float32 is stored as 0.0, and the sampler clamps it.
    assert meta.temperatures[4].item() == 0.0

    empty = build_sampling_metadata([], device)
    assert empty.temperatures.shape == (0,)
    assert empty.temperatures.dtype is torch.float32
    assert empty.top_k.dtype is torch.int64
    assert empty.top_p.dtype is torch.float32
    assert empty.is_greedy.dtype is torch.bool
