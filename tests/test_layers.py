"""The layer primitives must match the Hugging Face Qwen3 modules they replace.

Each test builds the HF module (or function) from a small config whose dimensions all
differ from each other (``TINY_DIMS``), runs it on CPU in float32, and compares it with
our function on the same inputs moved to the device under test. The MPS cases never fall
back to CPU. Every tolerance below was measured: the observed maximum absolute difference
is in the comment next to it, and the tolerance is the smallest round number at least ten
times larger. A measured difference of exactly 0 is asserted with ``torch.equal``.
"""

import math

import pytest
import torch
from transformers import Gemma3TextConfig, Qwen3Config
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3MLP,
    Gemma3RMSNorm,
    Gemma3TextScaledWordEmbedding,
)
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)

from nanoserve.model.layers import (
    apply_rope,
    build_rope_cache,
    geglu_mlp,
    linear,
    rms_norm,
    rms_norm_gemma,
    scaled_embedding,
    swiglu_mlp,
)
from tests.model_helpers import assert_close
from tests.tiny_model import NORM_JITTER, TINY_DIMS

HIDDEN = TINY_DIMS["hidden_size"]
INTERMEDIATE = TINY_DIMS["intermediate_size"]
HQ = TINY_DIMS["num_attention_heads"]
HKV = TINY_DIMS["num_key_value_heads"]
HEAD_DIM = TINY_DIMS["head_dim"]
EPS = TINY_DIMS["rms_norm_eps"]


@pytest.fixture(params=["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def device(request):
    return request.param


def make_config(theta: float = TINY_DIMS["rope_theta"]) -> Qwen3Config:
    dims = {k: v for k, v in TINY_DIMS.items() if k != "rope_theta"}
    return Qwen3Config(**dims, rope_parameters={"rope_type": "default", "rope_theta": theta})


def randn(*shape, seed: int, dtype=torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).to(dtype)


# ---------------------------------------------------------------------------------------
# rms_norm

RMS_SHAPES = [(5, HIDDEN), (5, HQ, HEAD_DIM)]  # the second is the per-head QK-Norm shape
# Measured maximum absolute difference against HF in float32 (fixed seeds, tiny eps 1e-5): 0 on
# CPU for both shapes; on MPS 2.4e-7 for both (with the earlier eps of 1e-6: 0 for (5, 48) and
# 3.6e-7 for (5, 6, 16)). Re-measured after the eps change (R11).
RMS_TOL = {
    ("cpu", (5, HIDDEN)): 0,
    ("cpu", (5, HQ, HEAD_DIM)): 0,
    ("mps", (5, HIDDEN)): 3e-6,
    ("mps", (5, HQ, HEAD_DIM)): 3e-6,
}


def hf_rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hf = Qwen3RMSNorm(x.shape[-1], eps=EPS)
    with torch.no_grad():
        hf.weight.copy_(weight)
    return hf.to(x.dtype)(x).detach()


@pytest.mark.parametrize("shape", RMS_SHAPES, ids=str)
def test_rms_norm_matches_hf(shape, device):
    x = randn(*shape, seed=1)
    weight = 1 + NORM_JITTER * randn(shape[-1], seed=2)
    expected = hf_rms_norm(x, weight)
    actual = rms_norm(x.to(device), weight.to(device), EPS)
    assert actual.shape == x.shape
    assert_close(actual, expected, RMS_TOL[device, shape])


@pytest.mark.parametrize("shape", RMS_SHAPES, ids=str)
def test_rms_norm_bf16_matches_hf_op_order(shape):
    """HF casts back to the input dtype before multiplying by the weight (R2); so must we.

    The weight is not 1, so multiplying before the cast would round differently.
    """
    x = randn(*shape, seed=1, dtype=torch.bfloat16)
    weight = (1 + NORM_JITTER * randn(shape[-1], seed=2)).to(torch.bfloat16)
    expected = hf_rms_norm(x, weight)
    actual = rms_norm(x, weight, EPS)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------------------
# rope

ROPE_POSITIONS = {
    "prefill-0-3": [0, 1, 2, 3],
    "decode-7-3-100": [7, 3, 100],
    "far-30000": [30000],
}
ROPE_THETAS = [1_000_000.0, 10000.0]
# Measured maximum absolute difference against HF, per (device, positions, theta), for the
# cos/sin cache and for the rotated q and k (fixed seeds). CPU is exactly 0 everywhere.
# MPS, cache / rotate:
#   prefill-0-3     either theta   1.2e-7 / 2.4e-7
#   decode-7-3-100  theta 1e6      6.0e-8 / 4.8e-7
#   decode-7-3-100  theta 1e4      7.2e-7 / 1.5e-6
#   far-30000       theta 1e6      6.0e-8 / 4.8e-7
#   far-30000       theta 1e4      2.4e-4 / 4.7e-4  (the worst case: MPS's inv_freq differs from
#                                  CPU's by about 1 ulp, and position 30000 amplifies it)
ROPE_TOL = {
    (device, name, theta): {"cache": 0, "rotate": 0}
    for device in ("cpu",)
    for name in ROPE_POSITIONS
    for theta in ROPE_THETAS
}
ROPE_TOL.update(
    {
        ("mps", "prefill-0-3", 1_000_000.0): {"cache": 2e-6, "rotate": 3e-6},
        ("mps", "prefill-0-3", 10000.0): {"cache": 2e-6, "rotate": 3e-6},
        ("mps", "decode-7-3-100", 1_000_000.0): {"cache": 6e-7, "rotate": 5e-6},
        ("mps", "decode-7-3-100", 10000.0): {"cache": 8e-6, "rotate": 2e-5},
        ("mps", "far-30000", 1_000_000.0): {"cache": 6e-7, "rotate": 5e-6},
        ("mps", "far-30000", 10000.0): {"cache": 3e-3, "rotate": 5e-3},
    }
)


def hf_rope(positions: list[int], theta: float, q: torch.Tensor, k: torch.Tensor):
    """HF's cos/sin and rotated q/k, converted from (B, H, T, D) back to (T, H, D)."""
    rotary = Qwen3RotaryEmbedding(make_config(theta))
    position_ids = torch.tensor([positions])
    cos, sin = rotary(q, position_ids)
    q_rot, k_rot = apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos, sin, unsqueeze_dim=1
    )
    return cos[0], sin[0], q_rot[0].transpose(0, 1), k_rot[0].transpose(0, 1)


@pytest.mark.parametrize("theta", ROPE_THETAS)
@pytest.mark.parametrize("name", ROPE_POSITIONS)
def test_rope_matches_hf(name, theta, device):
    positions = ROPE_POSITIONS[name]
    steps = len(positions)
    q = randn(steps, HQ, HEAD_DIM, seed=3)
    k = randn(steps, HKV, HEAD_DIM, seed=4)
    expected_cos, expected_sin, expected_q, expected_k = hf_rope(positions, theta, q, k)

    pos = torch.tensor(positions, device=device)
    cos, sin = build_rope_cache(pos, HEAD_DIM, theta, torch.float32)
    assert cos.shape == sin.shape == (steps, HEAD_DIM)
    q_rot, k_rot = apply_rope(q.to(device), k.to(device), cos, sin)

    tol = ROPE_TOL[device, name, theta]
    assert q_rot.shape == q.shape and k_rot.shape == k.shape
    assert_close(cos, expected_cos, tol["cache"])
    assert_close(sin, expected_sin, tol["cache"])
    assert_close(q_rot, expected_q, tol["rotate"])
    assert_close(k_rot, expected_k, tol["rotate"])


def test_rope_thetas_give_different_results():
    """If theta were ignored the per-theta cases above would still pass against each other."""
    pos = torch.tensor([0, 1, 2, 3, 100])
    cos_a, _ = build_rope_cache(pos, HEAD_DIM, 1_000_000.0, torch.float32)
    cos_b, _ = build_rope_cache(pos, HEAD_DIM, 10000.0, torch.float32)
    assert (cos_a - cos_b).abs().max() > 0.1


def test_rope_cache_casts_to_dtype():
    pos = torch.tensor([0, 5, 9])
    cos32, sin32 = build_rope_cache(pos, HEAD_DIM, 10000.0, torch.float32)
    cos16, sin16 = build_rope_cache(pos, HEAD_DIM, 10000.0, torch.bfloat16)
    assert cos16.dtype == sin16.dtype == torch.bfloat16
    assert torch.equal(cos16, cos32.to(torch.bfloat16))
    assert torch.equal(sin16, sin32.to(torch.bfloat16))


@pytest.mark.parametrize(
    "positions, head_dim, theta, match",
    [
        (torch.arange(3), 15, 10000.0, "head_dim"),
        (torch.arange(3), 0, 10000.0, "head_dim"),
        (torch.arange(3), -16, 10000.0, "head_dim"),
        (torch.arange(3), 16.0, 10000.0, "head_dim"),
        (torch.arange(6).reshape(2, 3), 16, 10000.0, "positions"),
        (torch.arange(3.0), 16, 10000.0, "positions"),
        (torch.tensor([True, False]), 16, 10000.0, "positions"),
        (torch.arange(3, dtype=torch.float16), 16, 10000.0, "positions"),
        (torch.zeros(3, dtype=torch.complex64), 16, 10000.0, "positions"),
        (torch.arange(3), 16, 0, "theta"),
        (torch.arange(3), 16, -1.0, "theta"),
        (torch.arange(3), 16, math.inf, "theta"),
        (torch.arange(3), 16, -math.inf, "theta"),
        (torch.arange(3), 16, math.nan, "theta"),
    ],
    ids=[
        "odd-head-dim",
        "zero-head-dim",
        "negative-head-dim",
        "float-head-dim",
        "2d-positions",
        "float-positions",
        "bool-positions",
        "half-positions",
        "complex-positions",
        "zero-theta",
        "negative-theta",
        "inf-theta",
        "negative-inf-theta",
        "nan-theta",
    ],
)
def test_rope_cache_rejects_bad_input(positions, head_dim, theta, match):
    with pytest.raises(ValueError, match=match):
        build_rope_cache(positions, head_dim, theta, torch.float32)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    ],
    ids=str,
)
def test_rope_cache_accepts_every_integer_dtype(dtype):
    values = [0, 3, 100]
    expected = build_rope_cache(
        torch.tensor(values, dtype=torch.int64), HEAD_DIM, 10000.0, torch.float32
    )
    actual = build_rope_cache(torch.tensor(values, dtype=dtype), HEAD_DIM, 10000.0, torch.float32)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


# ---------------------------------------------------------------------------------------
# swiglu and linear

# Measured maximum absolute difference against HF (outputs reach about 11 and 4.7): 0 on CPU;
# on MPS 1.9e-6 for swiglu and 4.8e-7 for linear.
SWIGLU_TOL = {"cpu": 0, "mps": 2e-5}
LINEAR_TOL = {"cpu": 0, "mps": 5e-6}


def test_swiglu_matches_hf_mlp(device):
    hf = Qwen3MLP(make_config())
    with torch.no_grad():
        for seed, proj in enumerate((hf.gate_proj, hf.up_proj, hf.down_proj), start=10):
            proj.weight.copy_(0.2 * randn(*proj.weight.shape, seed=seed))
    x = randn(5, HIDDEN, seed=5)
    with torch.no_grad():
        expected = hf(x)
    gate_w, up_w, down_w = (
        p.weight.detach().to(device) for p in (hf.gate_proj, hf.up_proj, hf.down_proj)
    )
    assert gate_w.shape == up_w.shape == (INTERMEDIATE, HIDDEN)  # (out, in), non-square
    assert down_w.shape == (HIDDEN, INTERMEDIATE)
    actual = swiglu_mlp(x.to(device), gate_w, up_w, down_w)
    assert actual.shape == x.shape
    assert_close(actual, expected, SWIGLU_TOL[device])


def test_linear_matches_hf_nn_linear(device):
    hf = torch.nn.Linear(HIDDEN, 64, bias=False)  # a (64, 48) weight
    with torch.no_grad():
        hf.weight.copy_(0.2 * randn(64, HIDDEN, seed=6))
    x = randn(5, HIDDEN, seed=7)
    with torch.no_grad():
        expected = hf(x)
    actual = linear(x.to(device), hf.weight.detach().to(device))
    assert actual.shape == (5, 64)
    assert_close(actual, expected, LINEAR_TOL[device])


# ---------------------------------------------------------------------------------------
# Gemma: rms_norm_gemma, geglu_mlp, scaled_embedding

VOCAB = TINY_DIMS["vocab_size"]
EMBED_SCALE = HIDDEN**0.5  # not a BF16-representable number, so the dtype of the scale matters


def make_gemma_config() -> Gemma3TextConfig:
    dims = {k: v for k, v in TINY_DIMS.items() if k != "rope_theta"}
    return Gemma3TextConfig(**dims, sliding_window=7, query_pre_attn_scalar=24)


def gemma_norm_weight(width: int, dtype=torch.float32) -> torch.Tensor:
    """Gemma norms are ``1 + w``, so the weight is centred on 0, not on 1."""
    return (NORM_JITTER * randn(width, seed=2)).to(dtype)


def hf_rms_norm_gemma(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hf = Gemma3RMSNorm(x.shape[-1], eps=EPS)
    with torch.no_grad():
        hf.weight.copy_(weight)
    return hf.to(x.dtype)(x).detach()


# Measured maximum absolute difference against HF in float32 (fixed seeds, eps 1e-5): 0 on CPU
# for both shapes; 2.4e-7 on MPS for both.
GEMMA_RMS_TOL = {
    ("cpu", (5, HIDDEN)): 0,
    ("cpu", (5, HQ, HEAD_DIM)): 0,
    ("mps", (5, HIDDEN)): 3e-6,
    ("mps", (5, HQ, HEAD_DIM)): 3e-6,
}


@pytest.mark.parametrize("shape", RMS_SHAPES, ids=str)
def test_rms_norm_gemma_matches_hf(shape, device):
    x = randn(*shape, seed=1)
    weight = gemma_norm_weight(shape[-1])
    expected = hf_rms_norm_gemma(x, weight)
    actual = rms_norm_gemma(x.to(device), weight.to(device), EPS)
    assert actual.shape == x.shape
    assert_close(actual, expected, GEMMA_RMS_TOL[device, shape])


@pytest.mark.parametrize("shape", RMS_SHAPES, ids=str)
def test_rms_norm_gemma_bf16_matches_hf_op_order(shape):
    """Gemma multiplies by ``1 + weight`` in float32 and casts to the input dtype last (R7).

    Qwen3's order (cast, then multiply by the weight in BF16) rounds differently.
    """
    x = randn(*shape, seed=1, dtype=torch.bfloat16)
    weight = gemma_norm_weight(shape[-1], torch.bfloat16)
    expected = hf_rms_norm_gemma(x, weight)
    actual = rms_norm_gemma(x, weight, EPS)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_rms_norm_gemma_differs_from_qwen_norm():
    """The same input, weight and eps give clearly different results, so the wrong norm fails."""
    x = randn(5, HIDDEN, seed=1)
    weight = gemma_norm_weight(HIDDEN)
    gemma = rms_norm_gemma(x, weight, EPS)
    qwen = rms_norm(x, weight, EPS)
    assert (gemma - qwen).abs().max().item() > 1e-3


# Measured maximum absolute difference against HF (outputs reach about 11): 0 on CPU; 1.9e-6 on
# MPS. The exact-GELU variant differs from HF by 1.3e-3 on CPU (measured), above ten times the
# larger tolerance (2e-4).
GEGLU_TOL = {"cpu": 0, "mps": 2e-5}


def hf_geglu_mlp():
    hf = Gemma3MLP(make_gemma_config())
    with torch.no_grad():
        for seed, proj in enumerate((hf.gate_proj, hf.up_proj, hf.down_proj), start=10):
            proj.weight.copy_(0.2 * randn(*proj.weight.shape, seed=seed))
    x = randn(5, HIDDEN, seed=5)
    with torch.no_grad():
        expected = hf(x)
    weights = tuple(p.weight.detach() for p in (hf.gate_proj, hf.up_proj, hf.down_proj))
    return x, expected, weights


def test_geglu_mlp_matches_hf_mlp(device):
    x, expected, (gate_w, up_w, down_w) = hf_geglu_mlp()
    assert gate_w.shape == up_w.shape == (INTERMEDIATE, HIDDEN)  # (out, in), non-square
    assert down_w.shape == (HIDDEN, INTERMEDIATE)
    actual = geglu_mlp(x.to(device), gate_w.to(device), up_w.to(device), down_w.to(device))
    assert actual.shape == x.shape
    assert_close(actual, expected, GEGLU_TOL[device])


def test_geglu_uses_the_tanh_approximation():
    """HF's config says tanh, and our function is far from the exact-GELU result."""
    assert make_gemma_config().hidden_activation == "gelu_pytorch_tanh"
    x, expected, (gate_w, up_w, down_w) = hf_geglu_mlp()
    gelu = torch.nn.functional.gelu
    gate = torch.nn.functional.linear(x, gate_w)
    up = torch.nn.functional.linear(x, up_w)
    exact = torch.nn.functional.linear(gelu(gate, approximate="none") * up, down_w)
    floor = 10 * max(GEGLU_TOL.values())
    assert (exact - expected).abs().max().item() > floor
    assert (exact - geglu_mlp(x, gate_w, up_w, down_w)).abs().max().item() > floor


# Measured maximum absolute difference against HF: 0 for float32 and bfloat16 on CPU.
EMBED_DTYPES = [torch.float32, torch.bfloat16]


@pytest.mark.parametrize("dtype", EMBED_DTYPES, ids=str)
def test_scaled_embedding_matches_hf(dtype):
    # padding_idx=None: token 0 below is an ordinary row, not HF's padding row.
    hf = Gemma3TextScaledWordEmbedding(VOCAB, HIDDEN, padding_idx=None, embed_scale=EMBED_SCALE)
    with torch.no_grad():
        hf.weight.copy_(0.2 * randn(VOCAB, HIDDEN, seed=20))
    hf = hf.to(dtype)
    input_ids = torch.tensor([[3, 0, 96, 3, 41], [7, 7, 1, 50, 2]])
    with torch.no_grad():
        expected = hf(input_ids)
    actual = scaled_embedding(input_ids, hf.weight.detach(), EMBED_SCALE)
    assert actual.shape == (2, 5, HIDDEN)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)
