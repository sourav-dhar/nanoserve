"""Scheduling policy: how prefill and decode share one forward pass.

The scheduler's behavior is a handful of limits, kept here so they are easy to find and
change. The one that shapes the trade-off is ``max_num_batched_tokens``. Raising it lets
prefill run in larger chunks, which helps the time to first token of a new request when
the engine is lightly loaded, but a long prompt then occupies a large part of the step
and delays the next token of every sequence that is already decoding. Lowering it keeps
decode steps short, and long prompts fill in over several steps (chunked prefill). The
capstone measures this tension; the policy only states the limits.

``SchedulerPolicy`` validates every field when it is built, so a bad value fails at
construction and names the field, as ``EngineConfig`` and ``SamplingParams`` do. It is
frozen, so a limit cannot be changed afterwards and skip that validation: build a new
policy instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from nanoserve.config import EngineConfig, _require_bool, _require_int


@dataclass(frozen=True)
class SchedulerPolicy:
    """Batch-shaping limits, derived from :class:`~nanoserve.config.EngineConfig`.

    The four sizes are positive integers (any integer type, numpy integers included, is
    stored as a plain ``int``; a ``bool``, a float, or a string raises ``ValueError``).

    - ``max_num_seqs`` is the largest number of sequences resident at once.
    - ``max_num_batched_tokens`` is the largest number of tokens, prefill and decode
      together, in one step.
    - ``block_size`` is the number of tokens in one KV block.
    - ``max_model_len`` is the longest sequence, prompt and output together, that the
      loaded model accepts. It has no default, because it is a fact about the model and
      a default would hide a missing value.

    ``enable_preemption`` and ``enable_chunked_prefill`` are bools. With chunked prefill
    on, a prompt longer than the remaining token budget is split across steps; with it
    off, a prompt is scheduled whole or not at all. ``preemption_mode`` accepts only
    ``"recompute"``: a preempted sequence drops its KV and prefills again from its prompt
    and the tokens it has generated. ``"swap"`` is not implemented and raises
    ``ValueError``.
    """

    max_num_seqs: int
    max_num_batched_tokens: int
    block_size: int
    max_model_len: int
    enable_preemption: bool = True
    preemption_mode: str = "recompute"
    enable_chunked_prefill: bool = True

    def __post_init__(self) -> None:
        for name in ("max_num_seqs", "max_num_batched_tokens", "block_size", "max_model_len"):
            value = _require_int(name, getattr(self, name))
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
            object.__setattr__(self, name, value)
        _require_bool("enable_preemption", self.enable_preemption)
        _require_bool("enable_chunked_prefill", self.enable_chunked_prefill)
        if self.preemption_mode == "swap":
            raise ValueError("swap preemption is not implemented; use preemption_mode='recompute'")
        if self.preemption_mode != "recompute":
            raise ValueError(f"preemption_mode must be 'recompute', got {self.preemption_mode!r}")

    @classmethod
    def from_engine_config(cls, cfg: EngineConfig) -> SchedulerPolicy:
        """Copy the four sizes and the preemption fields from ``cfg``.

        ``enable_chunked_prefill`` keeps its default. ``cfg.max_model_len`` must be set:
        the engine resolves it from the loaded model before it builds the policy, and a
        ``None`` raises ``ValueError``.
        """
        if cfg.max_model_len is None:
            raise ValueError(
                "max_model_len must be set before building a SchedulerPolicy; "
                "resolve it from the loaded model first"
            )
        return cls(
            max_num_seqs=cfg.max_num_seqs,
            max_num_batched_tokens=cfg.max_num_batched_tokens,
            block_size=cfg.block_size,
            max_model_len=cfg.max_model_len,
            enable_preemption=cfg.enable_preemption,
            preemption_mode=cfg.preemption_mode,
        )
