"""Turning a sampled token id into streamed text, and deciding what the client may see.

The scheduler owns the sequence *state* (``scheduler/request.py``); this module owns the
sequence *output*. For each sampled token the :class:`OutputProcessor` appends it to the
sequence, records its timing, applies the stop conditions, detokenizes incrementally, and
returns a :class:`RequestOutput` the server can stream.

The hard part is stop strings. A stop string may arrive split across tokens, and the client
must never see any part of it. So text that could still turn into a stop string is held back
and released only once it cannot. The order of the steps matters, see :meth:`OutputProcessor.process`.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from nanoserve.config import _is_int
from nanoserve.scheduler.request import Sequence
from nanoserve.tokenizer import IncrementalDetokenizer, Tokenizer


@dataclass
class RequestOutput:
    """One streamed increment for a request.

    Attributes:
        request_id: The request's name.
        seq_id: The sequence's id.
        token_id: The token sampled this step, or ``None`` for an error finish.
        delta_text: Text that became safe to show since the last output. It can be empty (the
            text is held back) and can hold text from earlier tokens.
        finished: Whether the request is over.
        finish_reason: ``"stop"``, ``"length"``, ``"error"``, or ``None`` while running.
        num_output_tokens: How many tokens the sequence has generated so far.
    """

    request_id: str
    seq_id: int
    token_id: int | None
    delta_text: str
    finished: bool
    finish_reason: str | None
    num_output_tokens: int


def _normalize_eos_ids(eos_token_ids: object) -> frozenset[int]:
    """Return the EOS ids as a frozenset of ints, or raise ``ValueError`` (empty is an error)."""
    if (
        not isinstance(eos_token_ids, (list, tuple, set, frozenset))
        or not all(_is_int(token) for token in eos_token_ids)
        or not eos_token_ids
    ):
        raise ValueError(
            "eos_token_ids must be a non-empty list, tuple, set or frozenset of ints "
            f"(bool is not an int), got {eos_token_ids!r}"
        )
    return frozenset(int(token) for token in eos_token_ids)


def _held_length(pending: str, stops: list[str]) -> int:
    """The length of the longest suffix of ``pending`` that is a proper prefix of a stop string."""
    longest = 0
    for stop in stops:
        for length in range(min(len(stop) - 1, len(pending)), longest, -1):
            if pending.endswith(stop[:length]):
                longest = length
                break
    return longest


class OutputProcessor:
    """Detokenizes and applies stop conditions, one sampled token at a time.

    State per registered sequence, keyed by ``seq_id``: its incremental detokenizer and the
    text held back because it could still become a stop string. The state is dropped by
    :meth:`cleanup` (or :meth:`fail`): the caller calls ``cleanup(seq)`` after an output with
    ``finished=True``, or the state stays registered for good.

    Stop strings are searched in ``pending = held + delta``, where ``delta`` is whatever the
    detokenizer released for this token. Usually that is the text of one token, but the
    detokenizer holds text back around incomplete UTF-8 and can release several tokens' worth at
    once. The search runs over that whole released chunk, and the leftmost start wins (D7), so a
    stop string that starts early in a long chunk beats one that starts later even if the later
    one ends first.

    Args:
        tokenizer: Hands out one detokenizer per sequence.
        eos_token_ids: The model's EOS ids: a non-empty ``list``, ``tuple``, ``set`` or
            ``frozenset`` of ints (``bool`` is not an int; any other type, a ``str`` or a
            ``dict`` among them, is rejected). The tokenizer's own single EOS id is never
            consulted.

    Raises:
        ValueError: If ``eos_token_ids`` is empty or is not a collection of ints.
    """

    def __init__(self, tokenizer: Tokenizer, eos_token_ids: Collection[int]) -> None:
        self.tokenizer = tokenizer
        self._eos_ids = _normalize_eos_ids(eos_token_ids)
        self._detok: dict[int, IncrementalDetokenizer] = {}
        self._held: dict[int, str] = {}

    @property
    def num_registered(self) -> int:
        """How many sequences currently have state here."""
        return len(self._detok)

    def register(self, seq: Sequence) -> None:
        """Start tracking ``seq``.

        Raises:
            ValueError: If this ``seq_id`` is already registered.
        """
        if seq.seq_id in self._detok:
            raise ValueError(f"sequence {seq.request_id!r} is already registered")
        self._detok[seq.seq_id] = self.tokenizer.new_detokenizer(seq.prompt_token_ids)
        self._held[seq.seq_id] = ""

    def process(self, seq: Sequence, token_id: int) -> RequestOutput:
        """Append one sampled token and return what the client may now see.

        The steps, in this order:

        1. Append the token and record its timing, then ``done = seq.check_stop(eos_ids)``.
        2. A token-level stop (EOS or a stop token id) is not decoded: its text never appears,
           like a matched stop string, and the detokenizer is only flushed. Any other token is
           decoded, and when ``done`` the detokenizer is flushed too.
        3. Only now ``pending = held + delta``. The detokenizer itself holds text back (all of
           it since its last stable point, such as ``'caf'`` plus half of ``é``), so searching
           before the flush would let the start of a stop string leak.
        4. Search every stop string in ``pending``. The leftmost start wins: emit the text
           before it and finish with reason ``stop``, which also beats ``length``. The rest is
           discarded.
        5. No match and not done: emit all of ``pending`` except its longest suffix that is a
           proper prefix of a stop string; that suffix is held. Done without a match: emit
           everything.

        Raises:
            KeyError: If ``seq`` is not registered; nothing is changed.
        """
        seq_id = seq.seq_id
        if seq_id not in self._detok:
            raise KeyError(f"request {seq.request_id!r} is not registered with the processor")
        detok = self._detok[seq_id]

        seq.append_output_token(token_id)
        seq.timing.record_token()
        done = seq.check_stop(self._eos_ids)

        if done and seq.finish_reason == "stop":
            delta = detok.flush()
        else:
            delta = detok.add_token(token_id)
            if done:
                delta += detok.flush()

        pending = self._held[seq_id] + delta
        stops = seq.sampling_params.stop
        starts = [pending.find(stop) for stop in stops]
        starts = [start for start in starts if start != -1]
        if starts:
            emit = pending[: min(starts)]
            held = ""
            seq.mark_stop_string()
            done = True
            if not detok.finished:
                detok.flush()
        elif done:
            emit, held = pending, ""
        else:
            keep = _held_length(pending, stops)
            emit, held = pending[: len(pending) - keep], pending[len(pending) - keep :]
        self._held[seq_id] = held

        if done:
            seq.timing.record_finish()
        return RequestOutput(
            request_id=seq.request_id,
            seq_id=seq_id,
            token_id=token_id,
            delta_text=emit,
            finished=done,
            finish_reason=seq.finish_reason,
            num_output_tokens=seq.num_output_tokens,
        )

    def fail(self, seq: Sequence) -> RequestOutput:
        """Finish ``seq`` with an error: no token, no text (held text is dropped), state dropped."""
        seq.timing.record_finish()
        self.cleanup(seq)
        return RequestOutput(
            request_id=seq.request_id,
            seq_id=seq.seq_id,
            token_id=None,
            delta_text="",
            finished=True,
            finish_reason="error",
            num_output_tokens=seq.num_output_tokens,
        )

    def cleanup(self, seq: Sequence) -> None:
        """Drop the state of ``seq``; calling it again, or for an unknown sequence, is fine."""
        self._detok.pop(seq.seq_id, None)
        self._held.pop(seq.seq_id, None)
