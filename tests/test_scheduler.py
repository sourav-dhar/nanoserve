"""Scheduler queues, admission control, abort, and the scheduling step.

Two fixtures let each admission limit fire alone. The *length fixture* has a pool of 12
blocks of 5 (60 tokens) and ``max_model_len`` 40, so the pool never binds below the model
length. The *pool fixture* has a pool of 7 blocks (35 tokens) and ``max_model_len`` 200,
so the model length never binds. The queue and admission tests place a running sequence's
table and queue slot by hand. The ``schedule()`` tests run the fake engine loop in
``scheduler_helpers.py``, which also asserts the scheduler's invariants on every step.
"""

import random
from dataclasses import dataclass

import pytest
from scheduler_helpers import FakeEngine, check_invariants, default_sample_token, run_to_completion

from nanoserve.config import SamplingParams
from nanoserve.kv import BlockAllocator, BlockTable
from nanoserve.scheduler import (
    RequestTooLargeError,
    ScheduledSequence,
    Scheduler,
    SchedulerOutput,
    SchedulerPolicy,
    Sequence,
    SequenceStatus,
)

BLOCK_SIZE = 5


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


@pytest.fixture
def length_fixture():
    return make_scheduler(num_blocks=12, max_model_len=40)


@pytest.fixture
def pool_fixture():
    return make_scheduler(num_blocks=7, max_model_len=200)


FIXTURES = {"length": (12, 40), "pool": (7, 200)}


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


# --- output types ---


def test_scheduler_output_properties():
    seqs = [make_seq() for _ in range(4)]
    out = SchedulerOutput()
    assert out.is_empty
    assert out.num_batched_tokens == 0
    assert (out.num_prefill, out.num_decode, out.num_preempted) == (0, 0, 0)

    out = SchedulerOutput(
        [
            ScheduledSequence(seqs[0], 7),
            ScheduledSequence(seqs[1], 1),
            ScheduledSequence(seqs[2], 2),
            ScheduledSequence(seqs[3], 1),
        ],
        num_preempted=3,
    )
    assert not out.is_empty
    assert out.num_batched_tokens == 11
    assert out.num_prefill == 2
    assert out.num_decode == 2
    assert out.num_preempted == 3


# --- helpers ---


@pytest.mark.parametrize(
    ("prompt_len", "max_tokens", "expected"),
    [(7, 4, 2), (6, 1, 2), (11, 25, 7), (11, 26, 8), (1, 1, 1), (2, 4, 1), (3, 5, 2)],
)
def test_worst_case_blocks(length_fixture, prompt_len, max_tokens, expected):
    # ceil((P + M - 1) / 5): the last sampled token's KV is never written.
    assert length_fixture.worst_case_blocks(make_seq(prompt_len, max_tokens)) == expected


# --- admission ---


@pytest.mark.parametrize(
    ("fixture", "prompt_len", "max_tokens", "message"),
    [
        # P + M above max_model_len (length fixture).
        ("length", 13, 29, "exceeds max_model_len"),
        ("length", 7, 100, "exceeds max_model_len"),
        # A prompt alone at (the one multiple of the block size here: the limit itself)
        # or above max_model_len: any max_tokens >= 1 puts P + M above it.
        ("length", 40, 1, "exceeds max_model_len"),
        ("length", 43, 1, "exceeds max_model_len"),
        # More blocks than the pool (pool fixture): 11 + 26 - 1 = 36 tokens, 8 blocks of 7.
        ("pool", 11, 26, "exceeds the KV pool"),
        ("pool", 33, 20, "exceeds the KV pool"),
    ],
)
def test_oversize_request_rejected(fixture, prompt_len, max_tokens, message):
    # The roadmap gate: a request that can never run is refused at admission, naming the
    # check that fired, and leaves nothing queued for the engine to wait on forever.
    num_blocks, max_model_len = FIXTURES[fixture]
    scheduler = make_scheduler(num_blocks, max_model_len)
    seq = make_seq(prompt_len, max_tokens, request_id="big")
    with pytest.raises(RequestTooLargeError, match=message) as excinfo:
        scheduler.add_sequence(seq)
    assert "big" in str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)
    assert not scheduler.has_unfinished()
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0


@pytest.mark.parametrize(
    ("fixture", "prompt_len", "max_tokens", "accepted"),
    [
        # Length fixture: P + M == 40 is accepted, 41 is rejected.
        ("length", 13, 27, True),
        ("length", 13, 28, False),
        # Pool fixture: P + M - 1 == 35 is exactly the pool, 36 is one over.
        ("pool", 11, 25, True),
        ("pool", 11, 26, False),
    ],
)
def test_admission_boundaries_are_exact(fixture, prompt_len, max_tokens, accepted):
    num_blocks, max_model_len = FIXTURES[fixture]
    scheduler = make_scheduler(num_blocks, max_model_len)
    seq = make_seq(prompt_len, max_tokens)
    if not accepted:
        with pytest.raises(RequestTooLargeError):
            scheduler.add_sequence(seq)
        assert not scheduler.has_unfinished()
        return

    scheduler.add_sequence(seq)
    assert list(scheduler.waiting) == [seq]
    if fixture == "pool":
        # The boundary is physical, not only arithmetic: the whole sequence (prompt plus
        # every output token whose KV is written) fits the pool exactly.
        table = BlockTable(scheduler.allocator, BLOCK_SIZE)
        table.allocate_for(prompt_len + max_tokens - 1)
        assert scheduler.allocator.num_used_blocks == scheduler.allocator.num_blocks
        table.free()


def test_rejected_request_changes_nothing(length_fixture):
    scheduler = length_fixture
    resident = make_seq(7, 4, request_id="resident")
    place_running(scheduler, resident, 7)
    queued = make_seq(6, 3, request_id="queued")
    scheduler.add_sequence(queued)
    before = snapshot(scheduler)
    assert before[2] == 2  # the resident sequence's two blocks

    too_big = make_seq(13, 29, request_id="too-big")
    with pytest.raises(RequestTooLargeError):
        scheduler.add_sequence(too_big)
    assert snapshot(scheduler) == before
    assert too_big.status is SequenceStatus.WAITING
    assert too_big.block_table is None

    duplicate = make_seq(5, 2, request_id="queued")
    with pytest.raises(ValueError, match="duplicate request_id"):
        scheduler.add_sequence(duplicate)
    assert snapshot(scheduler) == before
    assert duplicate.status is SequenceStatus.WAITING
    assert duplicate.block_table is None


@pytest.mark.parametrize("enable_preemption", [True, False])
def test_chunking_off_rejects_request_over_token_budget(enable_preemption):
    # Review Focus 3. With chunked prefill off a step schedules a whole prefill or none of
    # it, so a prefill larger than the token budget (12) could never run. With preemption
    # on a recompute re-prefills everything, so the quantity is P + M - 1; with it off the
    # prompt is the largest step. The pool (30 blocks) and model length (200) never bind.
    def scheduler(chunked):
        return make_scheduler(
            num_blocks=30,
            max_model_len=200,
            max_num_batched_tokens=12,
            enable_chunked_prefill=chunked,
            enable_preemption=enable_preemption,
        )

    if enable_preemption:
        rejected, accepted = (7, 7), (7, 6)  # P + M - 1 is 13 and 12
    else:
        rejected, accepted = (13, 2), (12, 30)  # P is 13 and 12, whatever M is

    off = scheduler(chunked=False)
    with pytest.raises(RequestTooLargeError, match="exceeds max_num_batched_tokens"):
        off.add_sequence(make_seq(*rejected))
    assert not off.has_unfinished()
    off.add_sequence(make_seq(*accepted))
    assert off.num_waiting == 1

    # With chunking on neither is rejected.
    on = scheduler(chunked=True)
    on.add_sequence(make_seq(*rejected))
    on.add_sequence(make_seq(*accepted))
    assert on.num_waiting == 2


# --- freshness and ids ---


def _finished(seq):
    seq.status = SequenceStatus.FINISHED_LENGTH


def _running(seq):
    seq.status = SequenceStatus.RUNNING


def _preempted(seq):
    seq.status = SequenceStatus.PREEMPTED


def _with_output(seq):
    seq.append_output_token(5)


def _with_progress(seq):
    seq.num_computed_tokens = 3


def _with_table(seq, scheduler):
    seq.block_table = BlockTable(scheduler.allocator, BLOCK_SIZE)


@pytest.mark.parametrize(
    "spoil",
    [_finished, _running, _preempted, _with_output, _with_progress, _with_table],
    ids=lambda f: f.__name__.lstrip("_"),
)
def test_add_sequence_requires_fresh_sequence(length_fixture, spoil):
    scheduler = length_fixture
    seq = make_seq(7, 4)
    if spoil is _with_table:
        spoil(seq, scheduler)
    else:
        spoil(seq)
    before = snapshot(scheduler)
    status = seq.status
    with pytest.raises(ValueError, match="fresh"):
        scheduler.add_sequence(seq)
    assert snapshot(scheduler) == before
    assert seq.status is status  # the refused sequence is not relabeled WAITING


def test_duplicate_live_request_id_rejected(length_fixture):
    scheduler = length_fixture
    first = make_seq(7, 4, request_id="dup")
    scheduler.add_sequence(first)
    with pytest.raises(ValueError, match="duplicate request_id"):
        scheduler.add_sequence(make_seq(6, 3, request_id="dup"))
    assert list(scheduler.waiting) == [first]

    # A running sequence is live, and so is one that is finished but not yet freed.
    runner = make_seq(7, 4, request_id="run")
    place_running(scheduler, runner, 7)
    with pytest.raises(ValueError, match="duplicate request_id"):
        scheduler.add_sequence(make_seq(6, 3, request_id="run"))
    runner.status = SequenceStatus.FINISHED_LENGTH
    with pytest.raises(ValueError, match="duplicate request_id"):
        scheduler.add_sequence(make_seq(6, 3, request_id="run"))

    # The id is reusable once free_finished has removed the sequence.
    scheduler.free_finished(runner)
    reused = make_seq(6, 3, request_id="run")
    scheduler.add_sequence(reused)
    assert reused in scheduler.waiting

    # ... and once abort has removed it.
    assert scheduler.abort("dup") is True
    again = make_seq(6, 3, request_id="dup")
    scheduler.add_sequence(again)
    assert again in scheduler.waiting


def test_user_id_equal_to_an_auto_id_is_a_duplicate(length_fixture):
    scheduler = length_fixture
    auto = make_seq(7, 4)  # request_id is req-<seq_id>
    assert auto.request_id.startswith("req-")
    scheduler.add_sequence(auto)
    with pytest.raises(ValueError, match="duplicate request_id"):
        scheduler.add_sequence(make_seq(6, 3, request_id=auto.request_id))
    assert list(scheduler.waiting) == [auto]


# --- construction and counts ---


def test_scheduler_rejects_block_size_mismatch():
    policy = SchedulerPolicy(3, 64, BLOCK_SIZE, 40)
    with pytest.raises(ValueError, match="block_size"):
        Scheduler(policy, BlockAllocator(12), BLOCK_SIZE + 1)


def test_has_unfinished_and_counts(length_fixture):
    scheduler = length_fixture
    assert not scheduler.has_unfinished()
    assert (scheduler.num_waiting, scheduler.num_running) == (0, 0)

    waiting = make_seq(7, 4)
    scheduler.add_sequence(waiting)
    assert scheduler.has_unfinished()
    assert (scheduler.num_waiting, scheduler.num_running) == (1, 0)

    runner = make_seq(6, 4)
    place_running(scheduler, runner, 6)
    assert (scheduler.num_waiting, scheduler.num_running) == (1, 1)

    assert scheduler.abort(waiting.request_id)
    assert scheduler.has_unfinished()  # the running one remains
    assert (scheduler.num_waiting, scheduler.num_running) == (0, 1)

    assert scheduler.abort(runner.request_id)
    assert not scheduler.has_unfinished()
    assert (scheduler.num_waiting, scheduler.num_running) == (0, 0)


# --- abort and free_finished ---


def test_abort_waiting_running_and_unknown(length_fixture):
    scheduler = length_fixture
    allocator = scheduler.allocator

    waiting = make_seq(7, 4, request_id="waiting")
    preempted = make_seq(8, 4, request_id="preempted")
    bystander_waiting = make_seq(6, 3, request_id="bystander-waiting")
    runner = make_seq(7, 4, request_id="runner")
    bystander_runner = make_seq(9, 4, request_id="bystander-runner")
    for seq in (waiting, preempted, bystander_waiting):
        scheduler.add_sequence(seq)
    # What a preemption leaves behind: PREEMPTED, in waiting, KV already freed.
    preempted.append_output_token(5)
    preempted.status = SequenceStatus.PREEMPTED
    place_running(scheduler, runner, 7)  # 2 blocks
    place_running(scheduler, bystander_runner, 9)  # 2 blocks
    assert allocator.num_used_blocks == 4

    assert scheduler.abort("waiting") is True
    assert waiting.status is SequenceStatus.FINISHED_ABORTED
    assert waiting.finish_reason == "abort"
    assert waiting not in scheduler.waiting

    assert scheduler.abort("preempted") is True
    assert preempted.status is SequenceStatus.FINISHED_ABORTED
    assert preempted.finish_reason == "abort"
    assert preempted not in scheduler.waiting
    assert preempted.output_token_ids == [5]

    assert scheduler.abort("runner") is True
    assert runner.status is SequenceStatus.FINISHED_ABORTED
    assert runner.finish_reason == "abort"
    assert runner not in scheduler.running
    assert runner.block_table is None
    assert allocator.num_used_blocks == 2  # only the bystander's blocks remain

    assert scheduler.abort("no-such-request") is False
    # A second abort of the same id finds nothing.
    for request_id in ("waiting", "preempted", "runner"):
        assert scheduler.abort(request_id) is False

    # The others were not touched.
    assert list(scheduler.waiting) == [bystander_waiting]
    assert list(scheduler.running) == [bystander_runner]
    assert bystander_waiting.status is SequenceStatus.WAITING
    assert bystander_waiting.finish_reason is None
    assert bystander_runner.status is SequenceStatus.RUNNING
    assert bystander_runner.finish_reason is None
    assert bystander_runner.block_table.num_blocks == 2

    assert scheduler.abort("bystander-runner") is True
    assert scheduler.abort("bystander-waiting") is True
    assert allocator.num_used_blocks == 0
    assert not scheduler.has_unfinished()


def test_abort_does_not_overwrite_a_finished_sequence(length_fixture):
    # A sequence that finished but has not been freed yet keeps its own finish reason.
    scheduler = length_fixture
    runner = make_seq(7, 1, request_id="done")
    place_running(scheduler, runner, 7)
    runner.append_output_token(5)
    assert runner.check_stop(None)
    assert scheduler.abort("done") is False
    assert runner.status is SequenceStatus.FINISHED_LENGTH
    assert runner.finish_reason == "length"
    assert runner in scheduler.running
    assert scheduler.allocator.num_used_blocks == 2


def test_free_finished_requires_finished_and_is_idempotent(length_fixture):
    scheduler = length_fixture
    allocator = scheduler.allocator
    runner = make_seq(7, 1, request_id="runner")
    other = make_seq(9, 4, request_id="other")
    place_running(scheduler, runner, 7)
    place_running(scheduler, other, 9)
    assert allocator.num_used_blocks == 4

    # An unfinished sequence is refused and left exactly as it was.
    before = snapshot(scheduler)
    with pytest.raises(ValueError, match="finished"):
        scheduler.free_finished(runner)
    assert snapshot(scheduler) == before
    assert runner.status is SequenceStatus.RUNNING
    assert runner.block_table is not None

    runner.append_output_token(5)
    assert runner.check_stop(None)
    scheduler.free_finished(runner)
    assert runner not in scheduler.running
    assert runner.block_table is None
    assert allocator.num_used_blocks == 2
    assert list(scheduler.running) == [other]

    # Idempotent: a second call changes nothing and does not double free.
    scheduler.free_finished(runner)
    assert allocator.num_used_blocks == 2
    assert list(scheduler.running) == [other]

    # A finished sequence that never ran (no table, in no queue) is fine too.
    never_ran = make_seq(7, 4)
    never_ran.status = SequenceStatus.FINISHED_ABORTED
    scheduler.free_finished(never_ran)
    assert allocator.num_used_blocks == 2


# --- the scheduling step, through the fake engine loop ---
#
# Every run below goes through ``scheduler_helpers.FakeEngine``, which asserts the pool
# accounting, the resident cap, the table lengths, and the liveness properties (a
# non-empty output while work is queued, the oldest running sequence scheduled, the token
# budget, whole prefills with chunking off) after every ``schedule()`` call.


def test_single_sequence_prefill_then_decode():
    scheduler = make_scheduler(num_blocks=8, max_model_len=100)
    seq = make_seq(7, 4)  # 7 is not a multiple of the block size 5
    scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler)

    assert [n for n, _ in trace.chunks(seq)] == [7, 1, 1, 1]
    assert trace.steps == 4
    assert seq.status is SequenceStatus.FINISHED_LENGTH
    assert seq.finish_reason == "length"
    assert seq.output_token_ids == [(seq.seq_id * 7 + step) % 11 for step in range(4)]
    # The last sampled token's KV is never written: 7 + 4 - 1 = 10 tokens, 2 blocks.
    assert seq.num_computed_tokens == 10
    assert trace.peak_used_blocks == 2
    assert scheduler.allocator.num_used_blocks == 0
    assert not scheduler.has_unfinished()


def test_many_sequences_all_complete():
    scheduler = make_scheduler(
        num_blocks=12, max_model_len=100, block_size=3, max_num_seqs=4, max_num_batched_tokens=9
    )
    seqs = [make_seq(5, 6) for _ in range(10)]
    for seq in seqs:
        scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler)

    assert [len(seq.output_token_ids) for seq in seqs] == [6] * 10
    assert all(seq.status is SequenceStatus.FINISHED_LENGTH for seq in seqs)
    assert scheduler.allocator.num_used_blocks == 0
    assert len(trace.finished) == 10


def test_stop_token_id_ends_generation():
    scheduler = make_scheduler(num_blocks=8, max_model_len=100)
    seq = make_seq(7, 9, stop_token_ids=[4])
    scheduler.add_sequence(seq)
    # Sample 9, 6, 4: the third token is a stop id.
    tokens = iter([9, 6, 4, 8])
    trace = run_to_completion(scheduler, sample_token=lambda seq, step: next(tokens))

    assert seq.output_token_ids == [9, 6, 4]
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"
    assert trace.steps == 3
    assert scheduler.allocator.num_used_blocks == 0


def test_eos_ends_generation_unless_ignored():
    scheduler = make_scheduler(num_blocks=12, max_model_len=100)
    stops = make_seq(7, 9)
    ignores = make_seq(6, 5, ignore_eos=True)
    for seq in (stops, ignores):
        scheduler.add_sequence(seq)
    run_to_completion(scheduler, sample_token=lambda seq, step: 3 if step >= 2 else 1, eos=3)

    assert stops.output_token_ids == [1, 1, 3]
    assert stops.status is SequenceStatus.FINISHED_STOPPED
    assert ignores.status is SequenceStatus.FINISHED_LENGTH
    assert len(ignores.output_token_ids) == 5


def test_oversize_request_rejected_does_not_hang_the_engine(pool_fixture):
    # The end-to-end half of the roadmap gate: the request that could never run is refused
    # at admission, and the normal request behind it finishes within a step bound.
    scheduler = pool_fixture
    too_big = make_seq(11, 26, request_id="too-big")
    with pytest.raises(RequestTooLargeError):
        scheduler.add_sequence(too_big)
    normal = make_seq(7, 4, request_id="normal")
    scheduler.add_sequence(normal)

    trace = run_to_completion(scheduler, max_steps=4)  # one prefill and three decodes
    assert normal.status is SequenceStatus.FINISHED_LENGTH
    assert len(normal.output_token_ids) == 4
    assert not scheduler.has_unfinished()
    assert scheduler.allocator.num_used_blocks == 0
    assert trace.steps == 4


def test_pool_exact_request_runs_to_completion_alone(pool_fixture):
    # P + M - 1 == 35 is exactly the pool (7 blocks of 5), and 11 is not a multiple of 5.
    scheduler = pool_fixture
    seq = make_seq(11, 25)
    scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler, max_steps=25)

    assert len(seq.output_token_ids) == 25
    assert seq.status is SequenceStatus.FINISHED_LENGTH
    assert trace.peak_used_blocks == scheduler.allocator.num_blocks
    assert trace.preemptions == 0
    assert scheduler.allocator.num_used_blocks == 0

    # One token more is refused at admission.
    with pytest.raises(RequestTooLargeError, match="exceeds the KV pool"):
        scheduler.add_sequence(make_seq(11, 26))
    assert not scheduler.has_unfinished()


def test_chunked_prefill_splits_by_budget_and_samples_only_on_the_last_chunk():
    scheduler = make_scheduler(num_blocks=8, max_model_len=100, max_num_batched_tokens=7)
    seq = make_seq(20, 2)
    scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler)

    assert trace.chunks(seq) == [(7, False), (7, False), (6, True), (1, True)]
    assert len(seq.output_token_ids) == 2


def test_token_budget_and_every_chunk_positive():
    scheduler = make_scheduler(
        num_blocks=12, max_model_len=100, block_size=3, max_num_seqs=4, max_num_batched_tokens=9
    )
    for prompt_len, max_tokens in [(20, 5), (4, 6), (13, 3), (7, 5), (2, 6), (18, 4), (9, 5)]:
        scheduler.add_sequence(make_seq(prompt_len, max_tokens))
    trace = run_to_completion(scheduler)

    assert trace.steps > 0
    for output in trace.outputs:
        assert output.num_batched_tokens <= 9
        assert all(item.num_tokens >= 1 for item in output.scheduled)
    # The long prompts could not have fit one step, so chunking really happened.
    assert any(output.num_prefill for output in trace.outputs)
    assert scheduler.allocator.num_used_blocks == 0


# --- fairness ---


@pytest.mark.parametrize("max_num_seqs", [1, 3])
def test_fcfs_admission_order(max_num_seqs):
    scheduler = make_scheduler(
        num_blocks=12, max_model_len=100, block_size=3, max_num_seqs=max_num_seqs
    )
    seqs = [make_seq(p, m) for p, m in [(8, 4), (3, 6), (11, 2), (5, 5), (2, 3), (9, 4)]]
    for seq in seqs:
        scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler)

    assert trace.preemptions == 0  # so every admission is a first admission
    assert [seq for record in trace.records for seq in record.admitted] == seqs
    if max_num_seqs == 1:
        assert trace.finished == seqs


def test_head_of_line_is_not_bypassed():
    # Chunking off, pool 7 blocks of 5. The runner holds 5 blocks, so 2 are free. The head
    # needs 3 and a later request needs 2: it would fit, but it may not overtake the head.
    scheduler = make_scheduler(num_blocks=7, max_model_len=200, enable_chunked_prefill=False)
    engine = FakeEngine(scheduler)
    runner = make_seq(24, 3, request_id="runner")
    scheduler.add_sequence(runner)
    engine.step()
    assert scheduler.allocator.num_free_blocks == 2
    head = make_seq(14, 2, request_id="head")
    small = make_seq(7, 2, request_id="small")
    scheduler.add_sequence(head)
    scheduler.add_sequence(small)

    output = engine.step()
    assert [item.seq for item in output.scheduled] == [runner]
    assert list(scheduler.waiting) == [head, small]
    assert small.num_computed_tokens == 0

    engine.run()
    admitted = [seq for record in engine.trace.records for seq in record.admitted]
    assert admitted == [runner, head, small]


def test_running_decodes_scheduled_before_new_prefill():
    scheduler = make_scheduler(
        num_blocks=12, max_model_len=100, max_num_seqs=4, max_num_batched_tokens=12
    )
    engine = FakeEngine(scheduler)
    a, b = make_seq(3, 8), make_seq(4, 8)
    scheduler.add_sequence(a)
    scheduler.add_sequence(b)
    engine.step()  # both prefill
    engine.step()  # both decode
    long_prompt = make_seq(30, 2)
    scheduler.add_sequence(long_prompt)

    output = engine.step()
    assert [(item.seq, item.num_tokens) for item in output.scheduled] == [
        (a, 1),
        (b, 1),
        (long_prompt, 10),  # only what is left of the budget of 12
    ]
    assert not long_prompt.will_sample_this_step()
    assert list(scheduler.running) == [a, b, long_prompt]


def _contention_trio():
    # Pool 6 blocks of 5; three prompts of 9 take 2 blocks each and fill the pool exactly.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200)
    seqs = [make_seq(9, 12, request_id=name) for name in "abc"]
    for seq in seqs:
        scheduler.add_sequence(seq)
    return scheduler, FakeEngine(scheduler), seqs


def test_preemption_victim_is_the_newest_running():
    scheduler, engine, (a, b, c) = _contention_trio()
    engine.step()  # prefill: 2 blocks each
    engine.step()  # decode: 10 tokens each, still 2 blocks
    assert scheduler.allocator.num_free_blocks == 0

    # The 11th token needs a third block. a asks first and the pool is empty.
    output = engine.step()
    assert output.num_preempted == 1
    assert c.status is SequenceStatus.PREEMPTED
    assert list(scheduler.waiting) == [c]
    assert [item.seq for item in output.scheduled] == [a, b]
    assert list(scheduler.running) == [a, b]
    assert [seq for record in engine.trace.records for seq in record.preempted] == [c]


def _preempted_b_scenario():
    # Pool 6 blocks of 5, max_num_seqs 2. a and b run; c waited from the start. Both need
    # a fourth block at the same step, and b (the newest running) is preempted for it.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200, max_num_seqs=2)
    engine = FakeEngine(scheduler)
    a, b, c = make_seq(9, 12, request_id="a"), make_seq(9, 12, request_id="b"), make_seq(4, 2, "c")
    for seq in (a, b, c):
        scheduler.add_sequence(seq)
    for _ in range(30):  # a bound, so a scheduler that never preempts fails instead of hanging
        engine.step()
        if engine.trace.records[-1].preempted:
            return scheduler, engine, (a, b, c)
    pytest.fail("the scenario never preempted b")


def test_preempted_sequence_keeps_output_and_resumes_before_newer_waiters():
    scheduler, engine, (_, b, c) = _preempted_b_scenario()
    preempting_step = engine.trace.steps - 1
    assert engine.trace.records[-1].preempted == [b]

    # c was waiting before b was evicted, and b goes ahead of it with its output intact.
    assert list(scheduler.waiting) == [b, c]
    assert b.status is SequenceStatus.PREEMPTED
    assert b.block_table is None
    assert b.num_computed_tokens == 0
    kept = list(b.output_token_ids)
    assert len(kept) == 7  # one from the prefill and six decodes
    assert b.num_tokens_to_process == 9 + 7

    engine.run()
    records = engine.trace.records
    after = [s for r in records if r.step > preempting_step for s in r.admitted]
    assert after[0] is b  # b is re-admitted before c, which had been waiting longer
    assert c in after
    assert b.output_token_ids[:7] == kept
    assert len(b.output_token_ids) == 12
    assert b.status is SequenceStatus.FINISHED_LENGTH

    # Whatever happened in between, the last re-prefill before b sampled again covers the
    # prompt and every kept token: 9 + 7 tokens.
    last_preempted = max(r.step for r in records if b in r.preempted)
    resume = [
        (item.num_tokens, sampled)
        for record in records[last_preempted + 1 :]
        for item, sampled in zip(record.output.scheduled, record.sampled, strict=True)
        if item.seq is b
    ]
    first_sample = next(i for i, (_, sampled) in enumerate(resume) if sampled)
    assert sum(n for n, _ in resume[: first_sample + 1]) == 9 + 7
    assert scheduler.allocator.num_used_blocks == 0


def test_preempted_sequence_is_not_readmitted_in_the_same_step():
    _, engine, (a, b, _) = _preempted_b_scenario()
    record = engine.trace.records[-1]
    assert record.preempted == [b]
    # The step that preempts b schedules only older sequences, and admits nobody.
    assert [item.seq for item in record.output.scheduled] == [a]
    assert record.admitted == []
    assert a.block_table.num_blocks == 4

    engine.step()
    assert b in [item.seq for item in engine.trace.records[-1].output.scheduled]


def test_oldest_running_sequence_is_never_preempted_and_always_scheduled():
    scheduler = make_scheduler(
        num_blocks=8, max_model_len=100, block_size=3, max_num_seqs=4, max_num_batched_tokens=11
    )
    for prompt_len, max_tokens in [(5, 6), (8, 6), (6, 6), (7, 6), (5, 6), (8, 6)]:
        scheduler.add_sequence(make_seq(prompt_len, max_tokens))
    trace = run_to_completion(scheduler)

    assert trace.preemptions > 0  # the premise: there was memory contention
    for record in trace.records:
        if record.oldest is not None:
            assert record.oldest not in record.preempted
            assert record.oldest in [item.seq for item in record.output.scheduled]
    assert scheduler.allocator.num_used_blocks == 0


def test_oldest_cannot_preempt_itself_raises():
    # R1 (b) says a request fits the pool alone. Take blocks by hand so that it no longer
    # does: the oldest then has nobody to evict and must not evict itself or loop.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200)
    seq = make_seq(20, 5)  # 24 tokens at most, 5 blocks
    scheduler.add_sequence(seq)
    engine = FakeEngine(scheduler)
    engine.step()  # prefill: 4 blocks, 2 free
    stolen = [scheduler.allocator.allocate(), scheduler.allocator.allocate()]
    assert scheduler.allocator.num_free_blocks == 0

    with pytest.raises(RuntimeError, match="invariant"):
        scheduler.schedule()
    assert len(stolen) == 2


def test_max_num_seqs_is_a_resident_cap():
    # This setup breaks R7's assumption on purpose, so that a running sequence goes
    # unscheduled, which correct code makes impossible. Preemption is off, the budget is 15,
    # and the pool has 14 blocks of 5. The stolen blocks are never given back.
    scheduler = make_scheduler(
        num_blocks=14,
        max_model_len=200,
        max_num_seqs=2,
        max_num_batched_tokens=15,
        enable_preemption=False,
    )
    engine = FakeEngine(scheduler, check=False)
    stuck = make_seq(35, 2, request_id="stuck")
    scheduler.add_sequence(stuck)
    engine.step()  # a chunk of 15 tokens: 3 blocks, 11 free
    stolen = [scheduler.allocator.allocate() for _ in range(9)]
    assert scheduler.allocator.num_free_blocks == 2
    waiters = [make_seq(2, 2, request_id=f"w{i}") for i in range(4)]
    for seq in waiters:
        scheduler.add_sequence(seq)

    # stuck needs 3 more blocks for its next chunk and only 2 are free, so it stays
    # resident and unscheduled. One resident slot is open and the 2 free blocks would
    # admit two waiters, but the cap counts resident sequences, not scheduled ones.
    output = engine.step()
    assert stuck in scheduler.running
    assert stuck not in [item.seq for item in output.scheduled]
    assert list(scheduler.running) == [stuck, waiters[0]]
    assert list(scheduler.waiting) == waiters[1:]
    for _ in range(3):
        engine.step()
        assert len(scheduler.running) <= 2
    assert len(stolen) == 9


def test_no_preemption_contention_completes_without_preemption():
    # Review Focus 2. Pool 10 blocks of 5; each request peaks at ceil(22 / 5) = 5 blocks, so
    # two fit together exactly and three cannot. Without the reservation all three would be
    # admitted (3 blocks each after the prefill), grow into each other, and wait for one
    # another forever.
    scheduler = make_scheduler(num_blocks=10, max_model_len=200, enable_preemption=False)
    seqs = [make_seq(11, 12) for _ in range(3)]
    for seq in seqs:
        scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler, max_steps=40)

    assert [len(seq.output_token_ids) for seq in seqs] == [12, 12, 12]
    assert all(record.output.num_preempted == 0 for record in trace.records)
    assert max(len(record.output.scheduled) for record in trace.records) == 2
    assert scheduler.allocator.num_used_blocks == 0


def test_budget_exhausted_sequences_stay_resident_and_are_not_preempted():
    # Four sequences are resident, then the budget is lowered by hand to 3 tokens: the
    # three oldest take it and the newest keeps its place, its blocks, and its status.
    scheduler = make_scheduler(num_blocks=10, max_model_len=200, max_num_seqs=4)
    engine = FakeEngine(scheduler)
    seqs = [make_seq(4, 5) for _ in range(4)]
    for seq in seqs:
        scheduler.add_sequence(seq)
    engine.step()
    assert list(scheduler.running) == seqs
    scheduler.policy.max_num_batched_tokens = 3

    output = engine.step()
    assert [item.seq for item in output.scheduled] == seqs[:3]
    assert output.num_preempted == 0
    assert list(scheduler.running) == seqs
    assert seqs[3].status is SequenceStatus.RUNNING
    assert seqs[3].num_scheduled_tokens == 0

    engine.run()
    assert [len(seq.output_token_ids) for seq in seqs] == [5] * 4
    assert scheduler.allocator.num_used_blocks == 0


@pytest.mark.parametrize("enable_preemption", [True, False])
def test_chunking_off_waits_for_whole_prompt_blocks(enable_preemption):
    # Pool 7 blocks of 5. The runner holds 5, so 2 are free. The head's prompt (14 tokens)
    # fits the token budget and the pool, but not the blocks free right now: it waits whole
    # instead of taking a partial chunk.
    scheduler = make_scheduler(
        num_blocks=7,
        max_model_len=200,
        enable_chunked_prefill=False,
        enable_preemption=enable_preemption,
    )
    engine = FakeEngine(scheduler)
    runner = make_seq(24, 3)
    head = make_seq(14, 2)
    scheduler.add_sequence(runner)
    scheduler.add_sequence(head)

    engine.step()
    assert list(scheduler.running) == [runner]
    engine.step()
    assert head.num_computed_tokens == 0
    assert head.block_table is None
    engine.run()
    assert engine.trace.chunks(head)[0] == (14, True)  # admitted whole, at once


@pytest.mark.parametrize("enable_preemption", [True, False])
def test_chunking_off_waits_for_whole_prompt_budget(enable_preemption):
    # Budget 12. A running decode uses 1 token of it, so a head with 12 prompt tokens does
    # not fit the 11 left. It waits; it is not admitted with 11 and chunked.
    scheduler = make_scheduler(
        num_blocks=12,
        max_model_len=200,
        max_num_batched_tokens=12,
        enable_chunked_prefill=False,
        enable_preemption=enable_preemption,
    )
    engine = FakeEngine(scheduler)
    decoder = make_seq(2, 6)
    scheduler.add_sequence(decoder)
    engine.step()  # prefill of 2 tokens
    head = make_seq(12, 1)
    scheduler.add_sequence(head)

    while not decoder.status.is_finished:
        output = engine.step()
        assert head not in [item.seq for item in output.scheduled]
        assert head.num_computed_tokens == 0
    engine.run()
    assert engine.trace.chunks(head) == [(12, True)]  # whole, once the decoder is gone


def test_out_of_blocks_never_escapes_schedule():
    # The pool has exactly one block more than the largest peak, and many sequences compete
    # for it, so the pre-check has to turn every shortage into a preemption.
    shapes = [(11, 8), (7, 6), (9, 7), (6, 9), (8, 5), (11, 8), (5, 7), (9, 6), (10, 8)]
    peak = max(-(-(p + m - 1) // BLOCK_SIZE) for p, m in shapes)
    scheduler = make_scheduler(num_blocks=peak + 1, max_model_len=200, max_num_seqs=4)
    seqs = [make_seq(p, m) for p, m in shapes]
    for seq in seqs:
        scheduler.add_sequence(seq)
    trace = run_to_completion(scheduler)

    assert trace.preemptions > 0
    assert [len(seq.output_token_ids) for seq in seqs] == [m for _, m in shapes]
    assert scheduler.allocator.num_used_blocks == 0


def test_abort_mid_prefill_and_preempted():
    # (a) Abort a running sequence in the middle of a chunked prefill.
    scheduler = make_scheduler(num_blocks=12, max_model_len=100, max_num_batched_tokens=7)
    engine = FakeEngine(scheduler)
    long_prompt = make_seq(20, 3, request_id="long")
    other = make_seq(4, 3, request_id="other")
    scheduler.add_sequence(long_prompt)
    scheduler.add_sequence(other)
    engine.step()  # long prefills 7 of 20 tokens, other waits for budget
    assert not long_prompt.will_sample_this_step() or long_prompt.num_computed_tokens == 7
    assert long_prompt.block_table.num_blocks == 2
    assert scheduler.abort("long") is True
    assert scheduler.allocator.num_used_blocks == 0
    assert long_prompt.status is SequenceStatus.FINISHED_ABORTED
    assert long_prompt not in scheduler.running
    engine.run()
    assert len(other.output_token_ids) == 3
    assert scheduler.allocator.num_used_blocks == 0

    # (b) Abort a preempted sequence while it sits in ``waiting``.
    scheduler, engine, (a, b, c) = _preempted_b_scenario()
    assert b.status is SequenceStatus.PREEMPTED
    assert scheduler.abort("b") is True
    assert b.status is SequenceStatus.FINISHED_ABORTED
    assert b.finish_reason == "abort"
    assert b not in scheduler.waiting
    assert list(scheduler.waiting) == [c]
    engine.run()
    assert len(a.output_token_ids) == 12
    assert len(c.output_token_ids) == 2
    assert scheduler.allocator.num_used_blocks == 0
    check_invariants(scheduler)


# --- the liveness property, over random workloads ---

RANDOM_SEEDS = range(11, 71)
# (enable_preemption, enable_chunked_prefill); seeds are consecutive, so each combination
# gets the same number of cases.
POLICY_COMBINATIONS = [(True, True), (True, False), (False, True), (False, False)]
STOP_TOKEN_POOL = range(11)  # the values default_sample_token can produce


@dataclass
class CaseResult:
    accepted: int
    rejected: int
    preemptions: int
    aborted: int
    steps: int


def run_random_case(seed) -> CaseResult | None:
    """Drive one random workload through the fake engine; None when nothing was admitted.

    The seed's ``random.Random`` draws the configuration and the workload; ``seed % 4``
    fixes the policy combination. Requests arrive over time as well as at the start, and
    one request is aborted at a random step.
    """
    rng = random.Random(seed)
    block_size = rng.choice((3, 5))
    num_blocks = rng.randint(6, 14)
    max_num_seqs = rng.choice((2, 3, 8))
    max_num_batched_tokens = rng.choice((7, 16, 64))
    enable_preemption, enable_chunked_prefill = POLICY_COMBINATIONS[seed % 4]
    scheduler = make_scheduler(
        num_blocks,
        max_model_len=200,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        block_size=block_size,
        enable_preemption=enable_preemption,
        enable_chunked_prefill=enable_chunked_prefill,
    )

    arrivals: dict[int, list[Sequence]] = {}
    requests = []
    for i in range(rng.randint(3, 14)):
        stops = rng.sample(STOP_TOKEN_POOL, rng.randint(1, 3)) if rng.random() < 0.4 else []
        seq = make_seq(
            rng.randint(1, 30), rng.randint(1, 12), request_id=f"s{seed}-{i}", stop_token_ids=stops
        )
        arrival = 0 if rng.random() < 0.5 else rng.randint(1, 25)
        arrivals.setdefault(arrival, []).append(seq)
        requests.append(seq)
    abort_target = rng.choice(requests)
    abort_tick = rng.randint(0, 20)
    last_arrival = max(arrivals)
    step_cap = 100 * sum(s.prompt_len + s.sampling_params.max_tokens for s in requests)

    sampled: dict[str, list[int]] = {}

    def sample_token(seq, step):
        token = default_sample_token(seq, step)
        sampled.setdefault(seq.request_id, []).append(token)
        return token

    engine = FakeEngine(scheduler, sample_token=sample_token)
    accepted, rejected, abort_tried, aborted = [], 0, False, False
    tick = 0
    while tick <= last_arrival or scheduler.has_unfinished():
        for seq in arrivals.get(tick, []):
            try:
                scheduler.add_sequence(seq)
            except RequestTooLargeError:
                rejected += 1
            else:
                accepted.append(seq)
        if tick >= abort_tick and abort_target in accepted and not abort_tried:
            # False when the target had already finished: it is then checked like the rest.
            aborted = scheduler.abort(abort_target.request_id)
            abort_tried = True
        if scheduler.has_unfinished():
            engine.step()
            assert engine.trace.steps <= step_cap, f"no end within {step_cap} steps"
        tick += 1

    if not accepted:
        return None
    assert not scheduler.has_unfinished()
    assert scheduler.allocator.num_used_blocks == 0, "blocks leaked"
    check_invariants(scheduler)
    for seq in accepted:
        out = seq.output_token_ids
        assert out == sampled.get(seq.request_id, []), f"{seq.request_id}: a token was lost"
        if aborted and seq is abort_target:
            assert seq.status is SequenceStatus.FINISHED_ABORTED
            assert seq.finish_reason == "abort"
            continue
        stops = seq.sampling_params.stop_token_ids
        max_tokens = seq.sampling_params.max_tokens
        assert not any(t in stops for t in out[:-1]), f"{seq.request_id}: ran past a stop token"
        if out[-1] in stops:
            assert seq.status is SequenceStatus.FINISHED_STOPPED
            assert len(out) <= max_tokens
        else:
            assert seq.status is SequenceStatus.FINISHED_LENGTH
            assert len(out) == max_tokens
    preemptions = engine.trace.preemptions
    assert enable_preemption or preemptions == 0
    for record in engine.trace.records:
        if record.output.num_preempted:
            # R6: a step that evicted someone admits nobody, so the evicted sequence is
            # not taken straight back into the shortage that evicted it (a sequence that
            # was evicted and re-admitted in one step would not be in record.preempted).
            assert not record.admitted, f"step {record.step} preempted and then admitted"
            assert len(record.preempted) == record.output.num_preempted, (
                f"step {record.step} evicted {record.output.num_preempted} but "
                f"{len(record.preempted)} left running"
            )
    return CaseResult(len(accepted), rejected, preemptions, int(aborted), engine.trace.steps)


def test_random_workloads_always_complete_without_leaks():
    # The net under the named tests: whatever the pool, the caps, the budget and the two
    # switches, every admitted request finishes (or is aborted), the pool ends empty, and
    # check_invariants holds on every step (it includes the liveness checks).
    results = []
    for seed in RANDOM_SEEDS:
        try:
            results.append(run_random_case(seed))
        except Exception as exc:
            raise AssertionError(f"seed {seed} failed: {type(exc).__name__}: {exc}") from exc

    ran = [r for r in results if r is not None]
    skipped = len(results) - len(ran)
    assert skipped < len(results) / 5, f"{skipped} of {len(results)} cases admitted nothing"
    # The matrix is not vacuous: contention really happened, and an abort really landed.
    assert sum(r.preemptions for r in ran) > 0
    assert sum(r.aborted for r in ran) > 0
    assert sum(r.rejected for r in ran) > 0
