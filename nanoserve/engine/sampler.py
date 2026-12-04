"""Batched sampling: greedy, temperature, top-k, and top-p, with one generator per request.

One forward pass gives one row of logits per sequence that samples this step, and
``sample`` turns those rows into token ids. Greedy rows take an ``argmax`` in one batched
call. Every other row is drawn from its own generator, and the rows that share a generator
form a group.

Each group runs the whole stochastic pipeline (sort, scale, truncate, softmax, draw) on its
own slice of rows. We do this because a batched reduction on the GPU can round a row
differently depending on how many rows sit beside it. A request with its own seeded
generator is a group of one, so its token depends only on that generator and its own row of
logits, whatever else is in the batch. The model's logits need not be batch-invariant, so the
guarantee starts at the logits the sampler receives.

Everything is checked before the first generator is touched: shapes, dtypes, devices,
lengths, that temperatures and top-p values are finite, that no temperature is negative, and
that each row has a finite maximum. The logits must be float32, float16 or bfloat16, the
dtypes the model produces; any other dtype is rejected, because a finite float64 value
outside the float32 range would turn into infinity after the upcast. A rejected call
therefore leaves every generator exactly where it was.

Truncation applies top-k first and then top-p on the distribution renormalized over the
top-k survivors, which is the order Hugging Face and vLLM use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from nanoserve.config import SamplingParams, _require_seed

_FP32_MAX = float(torch.finfo(torch.float32).max)
# The reference's deliberate floor on the temperature: a stochastic row whose temperature is
# below this (including one too small for float32, which is stored as 0.0) behaves as 1e-5.
# A request temperature of exactly 0.0 is the greedy path (``is_greedy``) and never reaches
# this clamp. The floor is a choice, not a guard against overflow.
_MIN_TEMPERATURE = 1e-5
_LOGIT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@dataclass(frozen=True)
class SamplingMetadata:
    """The decoding parameters of each sampling row, as tensors aligned with the logits rows.

    All four are one-dimensional with one entry per row and live on the logits device:
    ``temperatures`` (float32), ``top_k`` (int64, where a value of zero or below disables the
    cut), ``top_p`` (float32, where any value of at least 1.0 disables the cut), and
    ``is_greedy`` (bool).
    """

    temperatures: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    is_greedy: torch.Tensor


def build_sampling_metadata(params: Sequence[SamplingParams], device: str) -> SamplingMetadata:
    """Pack one ``SamplingParams`` per row into tensors on ``device``, in row order.

    A temperature too large for float32 is clamped to the largest float32 value, because
    ``torch.tensor`` would turn it into infinity. ``is_greedy`` comes from
    ``SamplingParams.is_greedy``, so only a temperature of exactly zero is greedy.
    """
    temperatures = [min(float(p.temperature), _FP32_MAX) for p in params]
    return SamplingMetadata(
        temperatures=torch.tensor(temperatures, dtype=torch.float32, device=device),
        top_k=torch.tensor([p.top_k for p in params], dtype=torch.int64, device=device),
        top_p=torch.tensor([p.top_p for p in params], dtype=torch.float32, device=device),
        is_greedy=torch.tensor([p.is_greedy for p in params], dtype=torch.bool, device=device),
    )


def make_generator(seed: int, device: str) -> torch.Generator:
    """Return a ``torch.Generator`` on ``device`` seeded with ``seed``.

    The seed is checked exactly as ``SamplingParams`` checks it, so it must be an ``int``
    (not a bool or a float, and not None) in the range ``torch`` accepts, else ``ValueError``.
    A negative seed ``s`` behaves as ``s + 2**64``. Seed 0 is a seed like any other: there is
    no test of whether the seed is truthy, because a fresh generator does not start at 0.
    """
    checked = _require_seed("seed", seed)
    return torch.Generator(device=device).manual_seed(checked)


def _check_meta(
    name: str, tensor: torch.Tensor, rows: int, dtype: torch.dtype, device: torch.device
) -> None:
    if tensor.shape != (rows,):
        raise ValueError(f"meta.{name} must have shape ({rows},), got {tuple(tensor.shape)}")
    if tensor.dtype is not dtype:
        raise ValueError(f"meta.{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"meta.{name} is on {tensor.device}, but the logits are on {device}")


def _validate(
    logits: torch.Tensor, meta: SamplingMetadata, generators: Sequence[torch.Generator | None]
) -> list[bool]:
    """Raise ``ValueError`` for any bad input, before a generator is used.

    Returns ``meta.is_greedy`` as a list of Python bools, which the caller needs anyway.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2-D (rows, vocab), got shape {tuple(logits.shape)}")
    if logits.dtype not in _LOGIT_DTYPES:
        raise ValueError(f"logits must be float32, float16 or bfloat16, got {logits.dtype}")
    rows, vocab = logits.shape
    if vocab < 1:
        raise ValueError("logits must have at least one vocabulary column")
    _check_meta("temperatures", meta.temperatures, rows, torch.float32, logits.device)
    _check_meta("top_k", meta.top_k, rows, torch.int64, logits.device)
    _check_meta("top_p", meta.top_p, rows, torch.float32, logits.device)
    _check_meta("is_greedy", meta.is_greedy, rows, torch.bool, logits.device)
    if len(generators) != rows:
        raise ValueError(f"expected one generator entry per row ({rows}), got {len(generators)}")

    greedy = meta.is_greedy.tolist()
    for row, (is_greedy, gen) in enumerate(zip(greedy, generators, strict=True)):
        if is_greedy:
            continue  # a greedy row never draws, so its entry is ignored
        if gen is None:
            raise ValueError(
                f"row {row} samples but has no generator; only greedy rows may omit it"
            )
        if not isinstance(gen, torch.Generator):
            # ValueError on purpose: every rejected input fails the same way.
            raise ValueError(  # noqa: TRY004
                f"row {row}: expected a torch.Generator, got {type(gen).__name__}"
            )
        if gen.device.type != logits.device.type:
            raise ValueError(
                f"row {row}: the generator is on {gen.device}, but the logits are on {logits.device}"
            )

    for name, tensor in (("temperatures", meta.temperatures), ("top_p", meta.top_p)):
        # A hand-built metadata can hold NaN or infinity; build_sampling_metadata never does.
        # A greedy row's temperature may be 0 and is accepted: NaN and infinity are not (and a
        # negative temperature is rejected below).
        finite_meta = torch.isfinite(tensor)
        if not bool(finite_meta.all()):
            bad = int((~finite_meta).nonzero()[0].item())
            raise ValueError(f"row {bad}: meta.{name} is not finite (NaN or infinity)")

    negative = meta.temperatures < 0
    if bool(negative.any()):
        bad = int(negative.nonzero()[0].item())
        raise ValueError(f"row {bad}: meta.temperatures is negative")

    if rows:
        # A NaN, a +inf, or an all -inf row each leave a maximum that is not finite.
        finite = torch.isfinite(logits.max(dim=-1).values)
        if not bool(finite.all()):
            bad = int((~finite).nonzero()[0].item())
            raise ValueError(f"row {bad} of the logits has no finite maximum (NaN or infinity)")
    return greedy


def _truncate_sorted(
    sorted_logits: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """Set the logits that top-k and top-p remove to ``-inf``.

    ``sorted_logits`` is ``(rows, vocab)`` in descending order, ``top_k`` is ``(rows,)``
    int64 (zero or below keeps every entry), and ``top_p`` is ``(rows,)`` float32.

    Top-k keeps the first ``k`` entries by rank, so ties never change the count. Top-p then
    works on the distribution renormalized over those survivors: an entry is removed when the
    probability mass before it already reaches ``top_p``, which keeps the smallest prefix
    whose mass reaches ``top_p``. The first entry is never removed. A ``top_p`` of at least
    1.0 skips the cut, because the sum of the mass before a tail entry can round up to 1.0
    and drop it.
    """
    vocab = sorted_logits.shape[-1]
    ranks = torch.arange(vocab, device=sorted_logits.device).unsqueeze(0)
    limit = torch.where(top_k > 0, top_k, vocab).unsqueeze(1)
    kept = sorted_logits.masked_fill(ranks >= limit, -torch.inf)

    probs = torch.softmax(kept, dim=-1)
    mass_before = probs.cumsum(dim=-1) - probs
    cut = (mass_before >= top_p.unsqueeze(1)) & (top_p < 1.0).unsqueeze(1) & (ranks > 0)
    return kept.masked_fill(cut, -torch.inf)


def _draw(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw one token per row from one generator, running the whole pipeline on these rows."""
    rows = logits.float()
    # Dividing by a positive temperature keeps the order, so we sort first and rank by the
    # original values even when a huge temperature squeezes the scaled ones together.
    sorted_logits, sorted_index = torch.sort(rows, dim=-1, descending=True)
    temperature = temperatures.clamp(_MIN_TEMPERATURE, _FP32_MAX).unsqueeze(1)
    # Subtract each row's maximum before dividing. After the sort the first column is that
    # maximum, so every scaled value is at most 0 and the top entry is exactly 0. A finite
    # logit divided by a small temperature can overflow, and a positive overflow to +inf
    # would make the softmax NaN; here the worst case is a very negative entry that becomes
    # -inf, which the softmax turns into probability 0. An entry that was already -inf stays
    # -inf, and the maximum is finite because ``sample`` checked every row.
    scaled = (sorted_logits - sorted_logits[:, :1]) / temperature

    probs = torch.softmax(_truncate_sorted(scaled, top_k, top_p), dim=-1)
    choice = torch.multinomial(probs, 1, generator=generator)
    return sorted_index.gather(1, choice).squeeze(1)


def sample(
    logits: torch.Tensor,
    meta: SamplingMetadata,
    generators: Sequence[torch.Generator | None],
) -> torch.Tensor:
    """Return one token id per row of ``logits`` as an int64 tensor on the logits device.

    ``generators`` holds one entry per row. A row that samples needs a generator on the
    logits device type; a greedy row ignores its entry, which may be None. Rows that share
    a generator object are drawn together in one call, groups in order of first appearance.
    The logits must be float32, float16 or bfloat16; any other dtype, float64 included,
    raises ``ValueError``. Invalid input raises ``ValueError`` before any generator is used.
    """
    greedy = _validate(logits, meta, generators)

    greedy_rows: list[int] = []
    groups: dict[int, tuple[torch.Generator, list[int]]] = {}
    for row, (is_greedy, gen) in enumerate(zip(greedy, generators, strict=True)):
        if is_greedy:
            greedy_rows.append(row)
        else:
            groups.setdefault(id(gen), (gen, []))[1].append(row)

    # The greedy and stochastic rows partition all rows, so every entry is written.
    tokens = torch.zeros(len(greedy), dtype=torch.int64, device=logits.device)
    if greedy_rows:
        index = torch.tensor(greedy_rows, dtype=torch.int64, device=logits.device)
        tokens[index] = logits[index].argmax(dim=-1)
    for gen, rows in groups.values():
        index = torch.tensor(rows, dtype=torch.int64, device=logits.device)
        tokens[index] = _draw(
            logits[index], meta.temperatures[index], meta.top_k[index], meta.top_p[index], gen
        )
    return tokens
