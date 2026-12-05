"""``Scheduler.schedule()``, through the fake engine loop in ``scheduler_helpers.py``.

The queue, admission, and abort tests are in ``test_scheduler.py``.
"""

import random
from dataclasses import dataclass

import pytest
from scheduler_helpers import (
    BLOCK_SIZE,
    FakeEngine,
    check_invariants,
    default_sample_token,
    fixture_scheduler,
    make_scheduler,
    make_seq,
    place_running,
    run_to_completion,
    snapshot,
)

from nanoserve.scheduler import RequestTooLargeError, Sequence, SequenceStatus


@pytest.fixture
def pool_fixture():
    return fixture_scheduler("pool")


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
    long_seq = make_seq(20, 5)
    scheduler.add_sequence(long_seq)
    for prompt_len, max_tokens in [(4, 6), (13, 3), (7, 5), (2, 6), (18, 4), (9, 5)]:
        scheduler.add_sequence(make_seq(prompt_len, max_tokens))
    trace = run_to_completion(scheduler)

    assert trace.steps > 0
    for output in trace.outputs:
        assert output.num_batched_tokens <= 9
        assert all(item.num_tokens >= 1 for item in output.scheduled)
    # The 20-token prompt could not have fit one step of 9 tokens, so chunking really
    # happened: its prompt took more than one scheduled entry before it first sampled.
    long_chunks = trace.chunks(long_seq)
    prefill_entries = long_chunks[: [sampled for _, sampled in long_chunks].index(True) + 1]
    assert len(prefill_entries) > 1
    assert sum(n for n, _ in prefill_entries) == 20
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


def test_preemption_counts_discarded_tokens():
    # The loop path: a asks for a block, the pool is empty, and the newest running sequence (c)
    # is evicted for it. The count is what c had computed just before schedule() reset it.
    _scheduler, engine, (_, _, c) = _contention_trio()
    engine.step()  # prefill: 2 blocks each
    engine.step()  # decode: 10 tokens each
    expected = c.num_computed_tokens
    assert expected > 0

    output = engine.step()

    assert output.num_preempted == 1
    assert c.num_computed_tokens == 0  # reset_for_recompute has run, so the count was read before
    assert output.num_discarded_tokens == expected


def test_preemption_discards_every_victims_tokens():
    # Two victims in one step (b and c, 10 tokens each, a holds 5): the counts add up.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200)
    a, b, c = make_seq(26, 2, "a"), make_seq(10, 3, "b"), make_seq(10, 3, "c")
    place_running(scheduler, a, 5)
    place_running(scheduler, b, 10)
    place_running(scheduler, c, 10)

    output = FakeEngine(scheduler).step()

    assert output.num_preempted == 2
    assert output.num_discarded_tokens == 20


def test_self_preemption_counts_discarded_tokens():
    # The other call site: b is the newest running sequence, needs a third block, and the pool
    # is empty with nobody newer to evict, so b is evicted itself. a still has room in its block.
    scheduler = make_scheduler(num_blocks=3, max_model_len=200)
    a, b = make_seq(2, 12, "a"), make_seq(10, 12, "b")
    for seq, num_tokens in ((a, 2), (b, 10)):
        place_running(scheduler, seq, num_tokens)
        seq.append_output_token(7)  # the token the next decode step feeds in
    assert scheduler.allocator.num_free_blocks == 0

    output = scheduler.schedule()

    assert output.num_preempted == 1
    assert b.status is SequenceStatus.PREEMPTED
    assert [item.seq for item in output.scheduled] == [a]
    assert output.num_discarded_tokens == 10


def test_no_preemption_no_discard():
    scheduler = make_scheduler(num_blocks=8, max_model_len=100)
    a, b = make_seq(7, 4, "a"), make_seq(9, 4, "b")
    for seq in (a, b):
        scheduler.add_sequence(seq)
    engine = FakeEngine(scheduler)
    engine.run()
    assert engine.trace.steps >= 3
    assert [output.num_preempted for output in engine.trace.outputs] == [0] * engine.trace.steps
    assert [output.num_discarded_tokens for output in engine.trace.outputs] == [0] * (
        engine.trace.steps
    )


def test_second_oldest_needing_a_block_evicts_the_newest_not_the_oldest():
    # The victim is the newest running sequence, whoever asks. Pool 6 blocks of 5, every
    # sequence one token short of its next decode: a has room in its block, b needs a third
    # block, c is the newest. The pool is empty when b asks, so c goes and a is untouched.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200)
    a, b, c = make_seq(2, 12, request_id="a"), make_seq(10, 12, "b"), make_seq(10, 12, "c")
    for seq, num_tokens in ((a, 2), (b, 10), (c, 10)):
        place_running(scheduler, seq, num_tokens)
        seq.append_output_token(7)  # the token the next decode step feeds in
    stolen = [scheduler.allocator.allocate()]  # leaves no free block
    assert scheduler.allocator.num_free_blocks == 0
    assert [s.block_table.num_blocks for s in (a, b, c)] == [1, 2, 2]

    output = scheduler.schedule()

    assert output.num_preempted == 1
    assert c.status is SequenceStatus.PREEMPTED
    assert list(scheduler.waiting) == [c]
    assert list(scheduler.running) == [a, b]
    assert [(item.seq, item.num_tokens) for item in output.scheduled] == [(a, 1), (b, 1)]
    assert a.status is SequenceStatus.RUNNING
    assert a.block_table.num_blocks == 1
    assert b.block_table.num_blocks == 3
    for block in stolen:
        scheduler.allocator.free(block)
    check_invariants(scheduler, output, oldest=a)


def _preempted_b_scenario(**b_sampling):
    # Pool 6 blocks of 5, max_num_seqs 2. a and b run; c waited from the start. Both need
    # a fourth block at the same step, and b (the newest running) is preempted for it.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200, max_num_seqs=2)
    engine = FakeEngine(scheduler)
    a, c = make_seq(9, 12, request_id="a"), make_seq(4, 2, "c")
    b = make_seq(9, 12, request_id="b", **b_sampling)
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


def test_preemption_with_chunking_off_recomputes_whole():
    # The contention trio again, with chunked prefill off and a budget of 30: admission
    # needs a budget of P + M - 1 = 20 tokens for a request (preemption is on, so a
    # recompute re-prefills everything), and the three prompts of 9 fit one step together. When c
    # is evicted its recompute is admitted whole, sized prompt plus the tokens it kept, and
    # samples at once.
    scheduler = make_scheduler(
        num_blocks=6, max_model_len=200, max_num_batched_tokens=30, enable_chunked_prefill=False
    )
    engine = FakeEngine(scheduler)
    a, b, c = (make_seq(9, 12, request_id=name) for name in "abc")
    for seq in (a, b, c):
        scheduler.add_sequence(seq)
    for _ in range(10):  # a bound, so a scheduler that never preempts fails instead of hanging
        engine.step()
        if engine.trace.records[-1].preempted:
            break
    else:
        pytest.fail("the scenario never preempted anyone")
    assert engine.trace.records[-1].preempted == [c]
    kept = len(c.output_token_ids)
    assert kept > 0
    before = len(engine.trace.chunks(c))

    engine.run()
    resume = engine.trace.chunks(c)[before:]
    assert resume[0] == (9 + kept, True)  # whole, in one step, and it samples
    assert all(sampled for _, sampled in engine.trace.chunks(c))  # never a partial prefill
    assert [len(seq.output_token_ids) for seq in (a, b, c)] == [12, 12, 12]
    assert scheduler.allocator.num_used_blocks == 0


def test_several_victims_in_one_step_keep_arrival_order_in_waiting():
    # Pool 6 blocks of 5, by hand: a holds 1 block with 21 prompt tokens still to process,
    # b and c hold 2 blocks each, so one block is free. a's chunk needs 5 blocks. Evicting c
    # frees 2 (3 free) and is not enough; b is evicted as well (5 free), and a runs.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200)
    a, b, c = make_seq(26, 2, "a"), make_seq(10, 3, "b"), make_seq(10, 3, "c")
    place_running(scheduler, a, 5)
    place_running(scheduler, b, 10)
    place_running(scheduler, c, 10)
    assert scheduler.allocator.num_free_blocks == 1
    engine = FakeEngine(scheduler)

    output = engine.step()
    assert output.num_preempted == 2
    assert [(item.seq, item.num_tokens) for item in output.scheduled] == [(a, 21)]
    assert list(scheduler.running) == [a]
    # c was evicted first, then b went in front of it: arrival order is kept.
    assert list(scheduler.waiting) == [b, c]
    assert b.status is c.status is SequenceStatus.PREEMPTED
    assert b.block_table is None and c.block_table is None
    assert engine.trace.records[-1].admitted == []

    engine.run()
    assert [len(seq.output_token_ids) for seq in (a, b, c)] == [2, 3, 3]
    assert scheduler.allocator.num_used_blocks == 0


@pytest.mark.parametrize("how", ["stop_token_ids", "eos"])
def test_stop_after_a_recompute_finishes_and_frees(how):
    # b is preempted with seven tokens kept; the first token it samples after the recompute
    # is its stop id (or the EOS id). It must finish as "stop" with the kept tokens in front
    # and release everything, and the others must be unaffected.
    scheduler, engine, (a, b, c) = _preempted_b_scenario(
        **({"stop_token_ids": [99]} if how == "stop_token_ids" else {})
    )
    kept = list(b.output_token_ids)
    assert len(kept) == 7
    engine.eos = 99 if how == "eos" else None
    engine.sample_token = lambda seq, step: 99 if seq is b else default_sample_token(seq, step)

    engine.run()
    assert b.output_token_ids == kept + [99]
    assert b.status is SequenceStatus.FINISHED_STOPPED
    assert b.finish_reason == "stop"
    assert b.block_table is None
    assert (len(a.output_token_ids), len(c.output_token_ids)) == (12, 2)
    assert scheduler.allocator.num_used_blocks == 0
    assert not scheduler.has_unfinished()


def test_finished_sequence_left_in_running_raises():
    # The engine must call free_finished right after check_stop. A finished sequence still
    # in running is a broken contract: schedule() says so, and changes nothing.
    scheduler = make_scheduler(num_blocks=8, max_model_len=100)
    done, other = make_seq(7, 1, "done"), make_seq(6, 3, "other")
    place_running(scheduler, done, 7)
    place_running(scheduler, other, 6)
    done.append_output_token(5)
    assert done.check_stop(None)
    other.num_scheduled_tokens = 4  # stale, to show the walk did not start
    before = snapshot(scheduler)

    with pytest.raises(RuntimeError, match="free_finished"):
        scheduler.schedule()
    assert snapshot(scheduler) == before
    assert other.num_scheduled_tokens == 4

    scheduler.free_finished(done)
    output = scheduler.schedule()
    assert [item.seq for item in output.scheduled] == [other]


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
    # Admission guarantees that a request fits the pool alone. Take blocks by hand so that
    # it no longer does: the oldest then has nobody to evict and must not evict itself or
    # loop. It raises, and the oldest is left where the engine can still reach it.
    scheduler = make_scheduler(num_blocks=6, max_model_len=200)
    seq = make_seq(20, 5, request_id="a")  # 24 tokens at most, 5 blocks
    scheduler.add_sequence(seq)
    engine = FakeEngine(scheduler)
    engine.step()  # prefill: 4 blocks, 2 free
    stolen = [scheduler.allocator.allocate(), scheduler.allocator.allocate()]
    assert scheduler.allocator.num_free_blocks == 0

    with pytest.raises(RuntimeError, match="invariant"):
        scheduler.schedule()
    assert len(stolen) == 2

    # Nothing is lost: the oldest is still running, with its blocks, and can be aborted.
    assert list(scheduler.running) == [seq]
    assert list(scheduler.waiting) == []
    assert seq.status is SequenceStatus.RUNNING
    assert seq.block_table.num_blocks == 4
    assert scheduler.has_unfinished()
    for block in stolen:  # the hand-taken blocks are in no table; give them back first
        scheduler.allocator.free(block)
    check_invariants(scheduler)
    assert scheduler.abort("a") is True
    assert seq.block_table is None
    assert scheduler.allocator.num_used_blocks == 0
    assert not scheduler.has_unfinished()


def test_oldest_cannot_preempt_itself_keeps_newer_evictions_waiting():
    # Same breakdown with a newer sequence resident: it is evicted before the error, so it
    # sits in ``waiting`` (not in both queues, not lost) and the oldest stays running.
    scheduler = make_scheduler(num_blocks=8, max_model_len=200)
    a, b = make_seq(26, 2, request_id="a"), make_seq(4, 2, request_id="b")
    place_running(scheduler, a, 5)  # 1 block; the rest of the prompt needs 5 more
    place_running(scheduler, b, 4)
    b.append_output_token(7)  # ready to decode, so it is a real running sequence
    stolen = [scheduler.allocator.allocate() for _ in range(scheduler.allocator.num_free_blocks)]
    assert scheduler.allocator.num_free_blocks == 0

    with pytest.raises(RuntimeError, match="invariant"):
        scheduler.schedule()

    assert list(scheduler.running) == [a]
    assert list(scheduler.waiting) == [b]
    assert b.status is SequenceStatus.PREEMPTED
    assert b.block_table is None
    for block in stolen:
        scheduler.allocator.free(block)
    check_invariants(scheduler)
    assert scheduler.abort("a") is True
    assert scheduler.abort("b") is True
    assert scheduler.allocator.num_used_blocks == 0
    assert not scheduler.has_unfinished()


def test_max_num_seqs_is_a_resident_cap():
    # With preemption off, admission reserves every running sequence's worst case, so a
    # running sequence is never left unscheduled. This setup breaks that on purpose, by
    # taking blocks by hand. The budget is 15 and the pool has 14 blocks of 5. The stolen
    # blocks are never given back.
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
    # The budget is 3 tokens and four decode-ready sequences are resident (placed by hand,
    # as a larger budget would have admitted them): the three oldest take it and the
    # newest keeps its place, its blocks, and its status.
    scheduler = make_scheduler(
        num_blocks=10, max_model_len=200, max_num_seqs=4, max_num_batched_tokens=3
    )
    engine = FakeEngine(scheduler)
    seqs = [make_seq(4, 5) for _ in range(4)]
    for seq in seqs:
        place_running(scheduler, seq, 4)
        seq.append_output_token(7)  # the prefill's sampled token, so the next step decodes
    assert list(scheduler.running) == seqs

    output = engine.step()
    assert [item.seq for item in output.scheduled] == seqs[:3]
    assert output.num_preempted == 0
    assert list(scheduler.running) == seqs
    assert seqs[3].status is SequenceStatus.RUNNING
    assert seqs[3].num_scheduled_tokens == 0

    engine.run()
    assert [len(seq.output_token_ids) for seq in seqs] == [5] * 4
    assert scheduler.allocator.num_used_blocks == 0


def test_chunking_off_waits_for_whole_prompt_blocks():
    # Pool 7 blocks of 5. The runner holds 5, so 2 are free. The head's prompt (14 tokens)
    # fits the token budget and the pool, but not the blocks free right now: it waits whole
    # instead of taking a partial chunk. Preemption stays on: with it off, the worst-case
    # reservation (6 + 3 blocks against a pool of 7) would hold the head back and the test would not
    # reach the block check at all.
    scheduler = make_scheduler(num_blocks=7, max_model_len=200, enable_chunked_prefill=False)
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

    for _ in range(10):  # the decoder needs five more steps
        if decoder.status.is_finished:
            break
        output = engine.step()
        assert head not in [item.seq for item in output.scheduled]
        assert head.num_computed_tokens == 0
    else:
        pytest.fail("the decoder never finished")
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
    assert long_prompt.num_computed_tokens == 7  # one budget of the prompt; the rest comes later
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

RANDOM_SEEDS = range(400)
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
    block_size = rng.randint(1, 6)
    num_blocks = rng.randint(3, 16)
    max_num_seqs = rng.choice((2, 3, 8))
    max_num_batched_tokens = rng.randint(1, 64)
    # Small enough that the length check fires for some requests (prompts reach 30 tokens
    # and ``max_tokens`` 12), large enough that most workloads still admit something.
    max_model_len = rng.randint(8, 200)
    enable_preemption, enable_chunked_prefill = POLICY_COMBINATIONS[seed % 4]
    scheduler = make_scheduler(
        num_blocks,
        max_model_len=max_model_len,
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
            # A step that evicted someone admits nobody, so the evicted sequence is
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
