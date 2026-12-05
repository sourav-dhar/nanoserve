"""The request and sequence state machine.

A :class:`Sequence` is one generation in flight: a prompt, the tokens produced so far,
where it is in its life (waiting, running, preempted, finished), and, once it is admitted,
the block table that backs its KV cache. The engine advances a sequence one step at a
time, and the scheduler decides which sequences advance and by how many tokens.

One invariant keeps prefill and decode straight: the KV cache holds the token positions
``[0, num_computed_tokens)``. A step computes the KV for the positions
``[num_computed_tokens, num_computed_tokens + num_scheduled_tokens)`` and, when that range
reaches the end of the token list (the generation frontier), samples one new token. The
same rule covers a fresh prefill, a chunked prefill, a decode step, and a recompute after
preemption, with no special cases.
"""

from __future__ import annotations

import enum
import itertools
from collections.abc import Collection

from nanoserve.config import SamplingParams, _is_int
from nanoserve.kv.block_table import BlockTable
from nanoserve.utils.timing import RequestTiming


class SequenceStatus(enum.Enum):
    WAITING = "waiting"  # queued, no KV allocated yet
    RUNNING = "running"  # in the batch, KV allocated
    PREEMPTED = "preempted"  # evicted under memory pressure, will recompute
    FINISHED_STOPPED = "finished_stopped"  # hit EOS or a stop token
    FINISHED_LENGTH = "finished_length"  # hit max_tokens
    FINISHED_ABORTED = "finished_aborted"  # cancelled by the client

    @property
    def is_finished(self) -> bool:
        return self in (
            SequenceStatus.FINISHED_STOPPED,
            SequenceStatus.FINISHED_LENGTH,
            SequenceStatus.FINISHED_ABORTED,
        )


_ID_COUNTER = itertools.count()


def _check_prompt(prompt_token_ids: object) -> list[int]:
    """Return the prompt as a new list of ``int``, or raise ``ValueError``."""
    if not isinstance(prompt_token_ids, (list, tuple)) or not prompt_token_ids:
        raise ValueError(
            f"prompt_token_ids must be a non-empty list or tuple of token ids, "
            f"got {prompt_token_ids!r}"
        )
    for token in prompt_token_ids:
        if not _is_int(token) or token < 0:
            raise ValueError(f"prompt_token_ids must hold non-negative integers, found {token!r}")
    return [int(token) for token in prompt_token_ids]


def _normalize_eos(eos_token_ids: object) -> frozenset[int]:
    """Return the EOS argument of ``check_stop`` as a frozenset, or raise ``ValueError``."""
    if eos_token_ids is None:
        return frozenset()
    if _is_int(eos_token_ids):
        return frozenset((int(eos_token_ids),))
    if isinstance(eos_token_ids, (list, tuple, set, frozenset)) and all(
        _is_int(token) for token in eos_token_ids
    ):
        return frozenset(int(token) for token in eos_token_ids)
    raise ValueError(
        "eos_token_ids must be None, an int, or a list, tuple, set or frozenset of ints "
        f"(bool is not an int), got {eos_token_ids!r}"
    )


class Sequence:
    """One generation in flight.

    ``prompt_token_ids`` must be a non-empty ``list`` or ``tuple`` of non-negative
    integers (a numpy array or a tensor is refused) and is copied into a plain list of
    ``int``. Whether an id fits the model's vocabulary is the engine's check. A prompt of
    zero tokens raises ``ValueError``, because it has nothing to process and the head of
    the queue could never make progress. ``sampling_params`` must be a
    :class:`~nanoserve.config.SamplingParams`, and ``request_id`` is ``None`` (a
    ``req-<seq_id>`` name is made up) or a non-empty string.
    """

    def __init__(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
        request_id: str | None = None,
    ) -> None:
        prompt = _check_prompt(prompt_token_ids)
        if not isinstance(sampling_params, SamplingParams):
            # ValueError on purpose, as in config.py: every bad input fails the same way.
            raise ValueError(  # noqa: TRY004
                f"sampling_params must be a SamplingParams, got {sampling_params!r}"
            )
        if request_id is not None and (not isinstance(request_id, str) or not request_id):
            raise ValueError(f"request_id must be None or a non-empty string, got {request_id!r}")

        self.seq_id: int = next(_ID_COUNTER)
        self.request_id: str = f"req-{self.seq_id}" if request_id is None else request_id
        self.prompt_token_ids: list[int] = prompt
        self.output_token_ids: list[int] = []
        self.sampling_params = sampling_params

        self.status = SequenceStatus.WAITING
        self.num_computed_tokens = 0  # the KV cache holds [0, this)
        self.block_table: BlockTable | None = None
        self.timing = RequestTiming()
        self.finish_reason: str | None = None

        # Set by the scheduler each step so the engine knows the query length.
        self.num_scheduled_tokens: int = 0

    # --- token bookkeeping ---
    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_tokens(self) -> int:
        return self.prompt_len + self.num_output_tokens

    @property
    def num_tokens_to_process(self) -> int:
        """Tokens that still need their KV computed before the next sample.

        This covers every case. A fresh prefill: the whole prompt. A steady decode: the
        one frontier token. A recompute after preemption: the prompt plus every token
        already generated, since preemption dropped their KV. The scheduler and the
        engine read this instead of special-casing the prompt length.
        """
        return self.total_tokens - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        """True for a bulk step (more than one token to process), False for a decode."""
        return self.num_tokens_to_process > 1

    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    def tokens_at(self, start: int, end: int) -> list[int]:
        """Token ids at the positions ``[start, end)``, prompt first and then output.

        The range must satisfy ``0 <= start <= end <= total_tokens``; anything else raises
        ``ValueError`` rather than wrapping like a slice. The result is a new list, and the
        whole token list is not built to produce it.
        """
        if not (_is_int(start) and _is_int(end) and 0 <= start <= end <= self.total_tokens):
            raise ValueError(
                f"range [{start!r}, {end!r}) must satisfy 0 <= start <= end <= {self.total_tokens}"
            )
        prompt_len = self.prompt_len
        tokens = self.prompt_token_ids[start : min(end, prompt_len)]
        if end > prompt_len:
            tokens += self.output_token_ids[max(start, prompt_len) - prompt_len : end - prompt_len]
        return tokens

    @property
    def last_token_id(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    # --- advancing the sequence ---
    def will_sample_this_step(self) -> bool:
        """True when the scheduled range reaches the frontier, so a token is sampled."""
        return self.num_computed_tokens + self.num_scheduled_tokens >= self.total_tokens

    def advance_computed(self) -> None:
        """Record that this step's scheduled tokens are now resident in the KV cache."""
        self.num_computed_tokens += self.num_scheduled_tokens

    def append_output_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)

    # --- stopping ---
    def check_stop(self, eos_token_ids: int | Collection[int] | None) -> bool:
        """Set a finished status if a stop condition is met, and return whether it was.

        ``eos_token_ids`` is the model's end-of-sequence ids: ``None`` (none), one ``int``,
        or a ``list``, ``tuple``, ``set`` or ``frozenset`` of ints. Anything else raises
        ``ValueError`` before the sequence is touched, a ``str``, ``bytes`` or ``bytearray``
        included (each is a collection, so a loose check would let ``"13"`` through).
        ``ignore_eos`` turns off the whole list;
        ``stop_token_ids`` apply either way.

        A sequence that is already finished is left as it is and the call returns False,
        so an abort that lands between scheduling and the engine's post-processing is not
        overwritten by ``FINISHED_LENGTH``.
        """
        eos = _normalize_eos(eos_token_ids)
        if self.status.is_finished:
            return False
        sp = self.sampling_params
        last = self.output_token_ids[-1] if self.output_token_ids else None

        if last is not None and last in sp.stop_token_ids:
            self.status = SequenceStatus.FINISHED_STOPPED
            self.finish_reason = "stop"
            return True
        if last is not None and not sp.ignore_eos and last in eos:
            self.status = SequenceStatus.FINISHED_STOPPED
            self.finish_reason = "stop"
            return True
        if self.num_output_tokens >= sp.max_tokens:
            self.status = SequenceStatus.FINISHED_LENGTH
            self.finish_reason = "length"
            return True
        return False

    def mark_stop_string(self) -> None:
        """Finish as ``FINISHED_STOPPED`` / ``"stop"`` because a stop string matched.

        A stop string that completes on the last allowed token beats ``length``, so a
        sequence already ``FINISHED_LENGTH`` is switched. An aborted sequence is left alone,
        as in :meth:`check_stop`.
        """
        if self.status is SequenceStatus.FINISHED_ABORTED:
            return
        self.status = SequenceStatus.FINISHED_STOPPED
        self.finish_reason = "stop"

    def reset_for_recompute(self) -> None:
        """Preemption in recompute mode: drop the KV progress and keep the generated tokens.

        The caller frees the block table first, and a table that still holds blocks raises
        ``RuntimeError`` without changing anything, so a preemption cannot leak blocks.
        On re-admission the sequence prefills its prompt and the tokens it already
        generated from scratch, which is why the output is kept and only
        ``num_computed_tokens`` resets.
        """
        if self.block_table is not None and self.block_table.num_blocks > 0:
            raise RuntimeError(
                f"sequence {self.request_id!r} still holds {self.block_table.num_blocks} "
                "blocks; free its block table before reset_for_recompute"
            )
        self.num_computed_tokens = 0
        self.block_table = None
        self.status = SequenceStatus.PREEMPTED
        self.num_scheduled_tokens = 0
