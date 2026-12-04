"""Scheduler queues, admission control, and abort.

Two fixtures let each admission limit fire alone. The *length fixture* has a pool of 12
blocks of 5 (60 tokens) and ``max_model_len`` 40, so the pool never binds below the model
length. The *pool fixture* has a pool of 7 blocks (35 tokens) and ``max_model_len`` 200,
so the model length never binds. ``schedule()`` arrives in a later task, so a test that
needs a running sequence with blocks places its table and its queue slot by hand.
"""

import pytest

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


def make_scheduler(num_blocks, max_model_len, *, max_num_batched_tokens=64, **policy):
    policy = SchedulerPolicy(
        max_num_seqs=3,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=BLOCK_SIZE,
        max_model_len=max_model_len,
        **policy,
    )
    return Scheduler(policy, BlockAllocator(num_blocks), BLOCK_SIZE)


@pytest.fixture
def length_fixture():
    return make_scheduler(num_blocks=12, max_model_len=40)


@pytest.fixture
def pool_fixture():
    return make_scheduler(num_blocks=7, max_model_len=200)


FIXTURES = {"length": (12, 40), "pool": (7, 200)}


def make_seq(prompt_len=7, max_tokens=4, request_id=None):
    return Sequence(
        list(range(100, 100 + prompt_len)), SamplingParams(max_tokens=max_tokens), request_id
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
