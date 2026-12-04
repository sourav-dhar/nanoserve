"""A fake engine loop, the scheduler's invariants, and builders, shared by the scheduler tests.

``FakeEngine`` does what the real engine step will do around ``Scheduler.schedule()``:
decide whether each scheduled sequence samples (before advancing, as the model runner
does), advance it, append a placeholder token, and release it when it stops. No model and
no tensors are involved, so the real admission, chunking, and preemption paths run.

``check_invariants`` states what must hold after every ``schedule()`` call, the
bookkeeping ones and the liveness ones, so the loop checks them on every step of every
workload and a test only needs to say what is special about its scenario. This lives in
its own module because ``tests/conftest.py`` stays self-contained. The builders
(``make_scheduler``, ``make_seq``, ``place_running``, ``snapshot``) and the two named
admission fixtures (``FIXTURES``, ``fixture_scheduler``) are used by both
``test_scheduler.py`` and ``test_scheduler_schedule.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nanoserve.config import SamplingParams
from nanoserve.kv import BlockAllocator, BlockTable
from nanoserve.scheduler import (
    Scheduler,
    SchedulerOutput,
    SchedulerPolicy,
    Sequence,
    SequenceStatus,
)

BLOCK_SIZE = 5

# Two pools that let each admission limit fire alone: the *length* one has 12 blocks of 5
# (60 tokens) and ``max_model_len`` 40, so the pool never binds below the model length; the
# *pool* one has 7 blocks (35 tokens) and ``max_model_len`` 200, so the model length never
# binds. Values are ``(num_blocks, max_model_len)``.
FIXTURES = {"length": (12, 40), "pool": (7, 200)}


def make_scheduler(
    num_blocks,
    max_model_len,
    *,
    max_num_batched_tokens=64,
    max_num_seqs=3,
    block_size=BLOCK_SIZE,
    **policy,
):
    policy = SchedulerPolicy(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        max_model_len=max_model_len,
        **policy,
    )
    return Scheduler(policy, BlockAllocator(num_blocks), block_size)


def fixture_scheduler(name):
    """A scheduler built from the ``FIXTURES`` row ``name``."""
    return make_scheduler(*FIXTURES[name])


def make_seq(prompt_len=7, max_tokens=4, request_id=None, **sampling):
    return Sequence(
        list(range(100, 100 + prompt_len)),
        SamplingParams(max_tokens=max_tokens, **sampling),
        request_id,
    )


def place_running(scheduler, seq, num_tokens):
    """Do by hand what ``schedule()`` will do: a table with blocks, and a running slot."""
    seq.block_table = BlockTable(scheduler.allocator, scheduler.block_size)
    seq.block_table.allocate_for(num_tokens)
    seq.num_computed_tokens = num_tokens
    seq.status = SequenceStatus.RUNNING
    scheduler.running.append(seq)


def snapshot(scheduler):
    return (
        list(scheduler.waiting),
        list(scheduler.running),
        scheduler.allocator.num_used_blocks,
        scheduler.allocator.num_free_blocks,
    )


def default_sample_token(seq: Sequence, step: int) -> int:
    """A token that varies with the sequence and the step, so a stop id is hit mid-run.

    It depends on the step and not on how many tokens the sequence has, so a recompute
    after a preemption does not replay the same run of tokens.
    """
    return (seq.seq_id * 7 + step) % 11


def check_invariants(
    scheduler: Scheduler,
    output: SchedulerOutput | None = None,
    *,
    oldest: Sequence | None = None,
) -> None:
    """Assert the invariants that must hold right after ``schedule()``.

    Always: the pool is accounted for (used plus free is the whole pool, and the blocks
    held by the running tables are exactly the used blocks), at most ``max_num_seqs``
    sequences are resident, no waiting sequence holds a table, and every running table's
    ``num_tokens`` is its ``num_computed_tokens`` plus its ``num_scheduled_tokens``.

    With ``output`` it also checks liveness: the output is not empty while work is
    queued, ``oldest`` (the first running sequence before the call) is in it, every chunk
    is at least one token, the total is within the token budget, and, with chunked
    prefill off, every scheduled sequence samples (a whole prefill or a decode).
    """
    policy = scheduler.policy
    allocator = scheduler.allocator

    assert allocator.num_used_blocks + allocator.num_free_blocks == allocator.num_blocks
    held = sum(seq.block_table.num_blocks for seq in scheduler.running)
    assert held == allocator.num_used_blocks, (
        f"running tables hold {held} blocks but the pool says {allocator.num_used_blocks} are used"
    )
    assert len(scheduler.running) <= policy.max_num_seqs, (
        f"{len(scheduler.running)} sequences resident, cap {policy.max_num_seqs}"
    )
    for seq in scheduler.waiting:
        assert seq.block_table is None, f"waiting sequence {seq.request_id!r} holds a table"
    for seq in scheduler.running:
        table = seq.block_table
        assert table is not None, f"running sequence {seq.request_id!r} has no table"
        assert table.num_tokens == seq.num_computed_tokens + seq.num_scheduled_tokens, (
            f"{seq.request_id!r}: table holds {table.num_tokens} tokens, computed "
            f"{seq.num_computed_tokens} + scheduled {seq.num_scheduled_tokens}"
        )

    if output is None:
        return

    if scheduler.has_unfinished():
        assert not output.is_empty, "schedule() returned nothing while work is queued"
    scheduled = [item.seq for item in output.scheduled]
    if oldest is not None:
        assert oldest in scheduled, f"the oldest running sequence {oldest.request_id!r} did not run"
    for item in output.scheduled:
        assert item.num_tokens >= 1, f"{item.seq.request_id!r} scheduled with no tokens"
        assert item.num_tokens == item.seq.num_scheduled_tokens
    assert output.num_batched_tokens <= policy.max_num_batched_tokens
    if not policy.enable_chunked_prefill:
        for item in output.scheduled:
            assert item.seq.will_sample_this_step(), (
                f"{item.seq.request_id!r} is a partial prefill with chunked prefill off"
            )


@dataclass
class StepRecord:
    """What one ``schedule()`` call did, taken before the engine advanced anything."""

    step: int
    output: SchedulerOutput
    sampled: list[bool]  # per scheduled entry: does it reach the frontier and sample
    admitted: list[Sequence]  # entered ``running`` this step
    preempted: list[Sequence]  # left ``running`` for ``waiting`` this step
    oldest: Sequence | None  # first of ``running`` before the call


@dataclass
class Trace:
    """The record of a fake-engine run."""

    records: list[StepRecord] = field(default_factory=list)
    finished: list[Sequence] = field(default_factory=list)  # in completion order
    peak_used_blocks: int = 0

    @property
    def steps(self) -> int:
        return len(self.records)

    @property
    def outputs(self) -> list[SchedulerOutput]:
        return [record.output for record in self.records]

    @property
    def preemptions(self) -> int:
        return sum(record.output.num_preempted for record in self.records)

    def chunks(self, seq: Sequence) -> list[tuple[int, bool]]:
        """``(num_tokens, samples)`` for every step in which ``seq`` was scheduled."""
        return [
            (item.num_tokens, sampled)
            for record in self.records
            for item, sampled in zip(record.output.scheduled, record.sampled, strict=True)
            if item.seq is seq
        ]


class FakeEngine:
    """Drives a scheduler one step at a time, so a test can act between steps."""

    def __init__(self, scheduler: Scheduler, *, sample_token=None, eos=None, check=True) -> None:
        self.scheduler = scheduler
        self.sample_token = sample_token or default_sample_token
        self.eos = eos
        self.check = check
        self.trace = Trace()

    def step(self) -> SchedulerOutput:
        scheduler = self.scheduler
        step = self.trace.steps
        running_before = list(scheduler.running)
        oldest = running_before[0] if running_before else None

        output = scheduler.schedule()
        if self.check:
            check_invariants(scheduler, output, oldest=oldest)

        # will_sample_this_step is read before advancing, exactly as the model runner does.
        sampled = [item.seq.will_sample_this_step() for item in output.scheduled]
        self.trace.records.append(
            StepRecord(
                step=step,
                output=output,
                sampled=sampled,
                admitted=[s for s in scheduler.running if s not in running_before],
                preempted=[s for s in running_before if s not in scheduler.running],
                oldest=oldest,
            )
        )
        self.trace.peak_used_blocks = max(
            self.trace.peak_used_blocks, scheduler.allocator.num_used_blocks
        )

        for item, samples in zip(output.scheduled, sampled, strict=True):
            seq = item.seq
            seq.advance_computed()
            if samples:
                seq.append_output_token(self.sample_token(seq, step))
                if seq.check_stop(self.eos):
                    scheduler.free_finished(seq)
                    self.trace.finished.append(seq)
        return output

    def run(self, *, max_steps: int = 500) -> Trace:
        """Step until nothing is unfinished; fail on the bound rather than loop forever."""
        while self.scheduler.has_unfinished():
            if self.trace.steps >= max_steps:
                raise AssertionError(
                    f"still unfinished after {max_steps} steps: "
                    f"{self.scheduler.num_waiting} waiting, {self.scheduler.num_running} running"
                )
            self.step()
        return self.trace


def run_to_completion(
    scheduler: Scheduler, *, sample_token=None, eos=None, max_steps: int = 500, check: bool = True
) -> Trace:
    """Run the fake engine until nothing is unfinished, or fail after ``max_steps``.

    ``sample_token(seq, step)`` picks each sampled token, by default
    :func:`default_sample_token`. With ``check`` the invariants are asserted on every step.
    """
    engine = FakeEngine(scheduler, sample_token=sample_token, eos=eos, check=check)
    return engine.run(max_steps=max_steps)
