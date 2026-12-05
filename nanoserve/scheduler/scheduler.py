"""Continuous batching: the queues, admission control, and abort.

Orca (OSDI 2022) named iteration-level scheduling: the batch is decided fresh on every
step instead of being formed once and run to completion. The scheduler owns no tensors.
It moves :class:`~nanoserve.scheduler.request.Sequence` objects between a ``waiting``
queue and a ``running`` list over a shared pool of KV blocks, and tells the engine which
sequences to run and for how many tokens.

This module holds the state and the rules that decide who may enter: ``add_sequence``
refuses a request that could never run, ``abort`` cancels one wherever it sits, and
``free_finished`` returns a finished sequence's blocks. A request that can never run is
refused when it arrives, with :class:`RequestTooLargeError`, because a request left in the
queue that no step could ever schedule would hold up everything behind it.

``schedule()`` decides one step in two phases. Phase A walks the running sequences,
oldest first, and gives each its next chunk of tokens (one token for a decode, more for a
prompt or a recompute) if the token budget and the free blocks allow; when the blocks run
out it evicts the newest running sequence instead. Phase B then admits from the head of
``waiting``, in arrival order and never skipping the head, with whatever budget and blocks
are left. A step that evicted anything skips Phase B, so the sequence just evicted is not
re-admitted into the memory shortage that evicted it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from nanoserve.kv.block_allocator import BlockAllocator
from nanoserve.kv.block_table import BlockTable
from nanoserve.scheduler.policy import SchedulerPolicy
from nanoserve.scheduler.request import Sequence, SequenceStatus


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


class RequestTooLargeError(ValueError):
    """A request that no schedule could ever run.

    It subclasses ``ValueError`` so a server can map it to a client error together with
    the other validation errors. The message names the request, the quantity, the limit,
    and which of the three admission checks fired.
    """


@dataclass
class ScheduledSequence:
    """A sequence chosen to run this step, with its query length (tokens to process)."""

    seq: Sequence
    num_tokens: int


@dataclass
class SchedulerOutput:
    """What one scheduling step decided: who runs, and how many sequences were evicted.

    ``num_discarded_tokens`` is the sum of ``num_computed_tokens`` over the sequences evicted
    this step: the KV entries thrown away that the recompute must rebuild.
    """

    scheduled: list[ScheduledSequence] = field(default_factory=list)
    num_preempted: int = 0
    num_discarded_tokens: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.scheduled) == 0

    @property
    def num_batched_tokens(self) -> int:
        return sum(s.num_tokens for s in self.scheduled)

    @property
    def num_prefill(self) -> int:
        """Scheduled sequences with more than one token to process."""
        return sum(1 for s in self.scheduled if s.num_tokens > 1)

    @property
    def num_decode(self) -> int:
        """Scheduled sequences with exactly one token to process."""
        return sum(1 for s in self.scheduled if s.num_tokens == 1)


class Scheduler:
    """Iteration-level scheduler over a shared KV block pool.

    ``waiting`` holds sequences that are queued or preempted, in priority order, and
    ``running`` holds the resident sequences, oldest first. The policy's ``block_size``
    must equal ``block_size``; a mismatch raises ``ValueError``.
    """

    def __init__(self, policy: SchedulerPolicy, allocator: BlockAllocator, block_size: int) -> None:
        if block_size != policy.block_size:
            raise ValueError(
                f"block_size {block_size!r} differs from the policy's block_size "
                f"{policy.block_size}"
            )
        self.policy = policy
        self.allocator = allocator
        self.block_size = block_size
        self.waiting: deque[Sequence] = deque()  # WAITING and PREEMPTED, in priority order
        self.running: list[Sequence] = []  # RUNNING, oldest first

    # --- admission ---
    def worst_case_blocks(self, seq: Sequence) -> int:
        """Blocks the sequence holds at its longest: ``ceil((P + M - 1) / block_size)``.

        With ``P`` the prompt length and ``M`` the ``max_tokens``, the last sampled
        token's KV is never written, so the sequence holds at most ``P + M - 1`` tokens.
        """
        longest = seq.prompt_len + seq.sampling_params.max_tokens - 1
        return _ceil_div(longest, self.block_size)

    def check_admissible(self, seq: Sequence) -> None:
        """Raise :class:`RequestTooLargeError` if no schedule could ever run ``seq``.

        With ``P`` the prompt length and ``M`` the ``max_tokens``, three checks, each
        named in the message:

        1. ``P + M`` above ``max_model_len``;
        2. the worst-case block count above the whole pool (``P + M - 1`` tokens, since
           the last token's KV is never written, so a request that exactly fills the
           pool runs);
        3. with chunked prefill off, the largest single prefill step above
           ``max_num_batched_tokens``: ``P + M - 1`` when preemption is on (a recompute
           prefills everything again), ``P`` when it is off.
        """
        prompt_len = seq.prompt_len
        max_tokens = seq.sampling_params.max_tokens
        policy = self.policy
        who = f"request {seq.request_id!r}"

        total = prompt_len + max_tokens
        if total > policy.max_model_len:
            raise RequestTooLargeError(
                f"{who} is too large: prompt ({prompt_len}) + max_tokens ({max_tokens}) = "
                f"{total} exceeds max_model_len ({policy.max_model_len})"
            )

        needed = self.worst_case_blocks(seq)
        if needed > self.allocator.num_blocks:
            raise RequestTooLargeError(
                f"{who} is too large: it needs {needed} KV blocks at its longest "
                f"(prompt + max_tokens - 1 = {total - 1} tokens, block_size "
                f"{self.block_size}), which exceeds the KV pool of "
                f"{self.allocator.num_blocks} blocks"
            )

        if not policy.enable_chunked_prefill:
            if policy.enable_preemption:
                step, what = total - 1, "prompt + max_tokens - 1, a recompute prefills it all"
            else:
                step, what = prompt_len, "the prompt"
            if step > policy.max_num_batched_tokens:
                raise RequestTooLargeError(
                    f"{who} is too large: its largest prefill step is {step} tokens "
                    f"({what}), which exceeds max_num_batched_tokens "
                    f"({policy.max_num_batched_tokens}) with chunked prefill off"
                )

    # --- queue management ---
    def _is_live(self, request_id: str) -> bool:
        return any(s.request_id == request_id for s in self.running) or any(
            s.request_id == request_id for s in self.waiting
        )

    def add_sequence(self, seq: Sequence) -> None:
        """Queue a fresh sequence, or raise without changing anything.

        The sequence must be fresh (status WAITING, no output tokens, nothing computed,
        no block table) and its ``request_id`` must not belong to a live sequence, one
        in ``waiting`` or ``running`` whatever its status; both raise ``ValueError``. A
        request that could never run raises :class:`RequestTooLargeError`. Every check
        runs before the queues, the allocator, or the sequence are touched.
        """
        if (
            seq.status is not SequenceStatus.WAITING
            or seq.output_token_ids
            or seq.num_computed_tokens != 0
            or seq.block_table is not None
        ):
            raise ValueError(
                f"add_sequence needs a fresh sequence, but {seq.request_id!r} has status "
                f"{seq.status.value}, {seq.num_output_tokens} output tokens, "
                f"{seq.num_computed_tokens} computed tokens, and "
                f"{'a' if seq.block_table is not None else 'no'} block table"
            )
        if self._is_live(seq.request_id):
            raise ValueError(
                f"duplicate request_id {seq.request_id!r}: a sequence with this id is "
                "still queued or running"
            )
        self.check_admissible(seq)
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    @property
    def num_running(self) -> int:
        return len(self.running)

    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    def abort(self, request_id: str) -> bool:
        """Cancel a request wherever it sits; return whether one was found.

        A waiting, running, or preempted sequence becomes ``FINISHED_ABORTED`` with
        ``finish_reason == "abort"``, leaves its queue, and returns its blocks. A
        sequence that already finished (and is only waiting to be freed) keeps its own
        status and reason, and an unknown id returns False.
        """
        for seq in (*self.running, *self.waiting):
            if seq.request_id == request_id:
                if seq.status.is_finished:
                    return False
                seq.status = SequenceStatus.FINISHED_ABORTED
                seq.finish_reason = "abort"
                self.free_finished(seq)
                return True
        return False

    def free_finished(self, seq: Sequence) -> None:
        """Release a finished sequence's blocks and drop it from both queues.

        A sequence that is not finished raises ``ValueError`` and is left alone. Calling
        it again for a sequence already freed does nothing.
        """
        if not seq.status.is_finished:
            raise ValueError(
                f"cannot free sequence {seq.request_id!r}: it is {seq.status.value}, not finished"
            )
        if seq.block_table is not None:
            seq.block_table.free()
            seq.block_table = None
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)

    def _preempt(self, seq: Sequence) -> int:
        """Evict a running sequence, keeping its output, and put it first in ``waiting``.

        Returns the number of KV tokens thrown away (``num_computed_tokens`` before the
        reset), which the recompute has to rebuild.

        The table is freed before ``reset_for_recompute`` (which refuses a sequence that
        still holds blocks), and the sequence goes to the front, so it is admitted before
        every request that arrived after it. Precondition: ``schedule()`` has already taken
        ``seq`` out of ``running`` (it is in neither queue when this is called); this method
        only puts it into ``waiting``.
        """
        discarded = seq.num_computed_tokens  # read before reset_for_recompute zeroes it
        if seq.block_table is not None:
            seq.block_table.free()
        seq.reset_for_recompute()
        self.waiting.appendleft(seq)
        return discarded

    # --- the scheduling step ---
    def schedule(self) -> SchedulerOutput:
        """Decide one step: which sequences run, and for how many tokens each.

        The scheduled sequences come in this order: the running ones, oldest first, then
        the newly admitted ones, in arrival order. Every scheduled sequence gets at least
        one token, and the total stays within ``max_num_batched_tokens``. A running
        sequence that is left out of the output keeps its place and its blocks; the
        sequences evicted this step are only counted, in ``num_preempted``, and now sit
        at the front of ``waiting``. ``len(running)`` never exceeds ``max_num_seqs``.

        Block pre-checks use ``blocks_needed_to_add`` against the free count, so
        :class:`~nanoserve.kv.block_allocator.OutOfBlocksError` cannot escape, and
        nothing here catches an error from the allocator. Raises ``RuntimeError`` if the
        oldest running sequence cannot get its blocks even with every other sequence
        evicted, which means the pool is smaller than admission promised (the oldest then
        stays at the front of ``running`` and the newer sequences stay evicted in
        ``waiting``, so the engine can still ``abort`` it), and, before changing
        anything, if a finished sequence is still in ``running``: the engine must
        call ``free_finished`` right after ``check_stop``.
        """
        policy = self.policy
        allocator = self.allocator
        output = SchedulerOutput()

        for seq in self.running:
            if seq.status.is_finished:
                raise RuntimeError(
                    f"finished sequence {seq.request_id!r} ({seq.status.value}) is still in "
                    "running: the engine must call free_finished right after check_stop"
                )
        # Waiting sequences need no reset: a fresh one starts at zero and
        # ``reset_for_recompute`` zeroes an evicted one.
        for seq in self.running:
            seq.num_scheduled_tokens = 0

        # Phase A: advance the running sequences, oldest first.
        budget = policy.max_num_batched_tokens
        unprocessed = deque(self.running)
        self.running = []  # the sequences already walked; ``unprocessed`` is the rest
        is_oldest = True
        while unprocessed:
            seq = unprocessed.popleft()
            table = seq.block_table
            assert table is not None
            if budget <= 0:
                # Resident but unscheduled; no one is evicted for a sequence with no budget.
                self.running.append(seq)
                is_oldest = False
                continue

            chunk = min(seq.num_tokens_to_process, budget)
            need = table.blocks_needed_to_add(chunk)
            while need > allocator.num_free_blocks and policy.enable_preemption and unprocessed:
                # The newest running sequence goes.
                output.num_discarded_tokens += self._preempt(unprocessed.pop())
                output.num_preempted += 1

            if need <= allocator.num_free_blocks:
                table.allocate_for(chunk)
                seq.num_scheduled_tokens = chunk
                output.scheduled.append(ScheduledSequence(seq, chunk))
                self.running.append(seq)
                budget -= chunk
            elif not policy.enable_preemption:
                # Admission reserves every running sequence's worst case when preemption is
                # off, so this branch is unreachable; the sequence waits for blocks.
                self.running.append(seq)
            elif is_oldest:
                # Nothing is lost on the way out: the oldest goes back to the front of
                # ``running`` (it is empty here, as the oldest is walked first), and the
                # newer sequences evicted above are already at the front of ``waiting``.
                self.running.insert(0, seq)
                raise RuntimeError(
                    f"scheduler invariant broken: the oldest running sequence "
                    f"{seq.request_id!r} needs {need} more blocks but only "
                    f"{allocator.num_free_blocks} are free with every other sequence "
                    "evicted, so the pool is smaller than admission assumed"
                )
            else:
                output.num_discarded_tokens += self._preempt(seq)
                output.num_preempted += 1
            is_oldest = False

        if output.num_preempted:
            return output

        # Phase B: admit from the head of ``waiting``, in order, never skipping the head.
        reserved = sum(self.worst_case_blocks(seq) for seq in self.running)
        while self.waiting and len(self.running) < policy.max_num_seqs and budget > 0:
            seq = self.waiting[0]
            if not policy.enable_preemption:
                reserved_with_head = reserved + self.worst_case_blocks(seq)
                if reserved_with_head > allocator.num_blocks:
                    break
            to_process = seq.num_tokens_to_process
            if policy.enable_chunked_prefill:
                room = allocator.num_free_blocks * self.block_size
                chunk = min(to_process, budget, room)
            else:
                chunk = to_process
                # S18's prefix and shared blocks will change this block count: part of the
                # prompt will then already be resident.
                if chunk > budget or _ceil_div(chunk, self.block_size) > allocator.num_free_blocks:
                    break
            if chunk <= 0:
                break

            self.waiting.popleft()
            seq.block_table = BlockTable(allocator, self.block_size)
            seq.block_table.allocate_for(chunk)
            seq.status = SequenceStatus.RUNNING
            seq.num_scheduled_tokens = chunk
            output.scheduled.append(ScheduledSequence(seq, chunk))
            self.running.append(seq)
            budget -= chunk
            if not policy.enable_preemption:
                reserved = reserved_with_head
        return output
