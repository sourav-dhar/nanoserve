"""Sequence: construction checks, token accounting, stopping, and recompute reset.

The invariant under test is that the KV cache holds ``[0, num_computed_tokens)``; every
count a step needs is derived from that and the token lists.
"""

import itertools

import numpy as np
import pytest
import torch

from nanoserve.config import SamplingParams
from nanoserve.kv import BlockAllocator, BlockTable
from nanoserve.scheduler import Sequence, SequenceStatus


def make_seq(prompt=(11, 12, 13, 14, 15, 16, 17), **params):
    return Sequence(list(prompt), SamplingParams(**params))


def test_empty_prompt_rejected():
    # A prompt of zero tokens has nothing to process and would block the queue forever.
    with pytest.raises(ValueError, match="prompt_token_ids"):
        Sequence([], SamplingParams())
    with pytest.raises(ValueError, match="prompt_token_ids"):
        Sequence((), SamplingParams())


@pytest.mark.parametrize(
    "bad",
    [
        [3, -1],
        [3, True],
        [3, 1.0],
        "abc",
        ("a", "b"),
        np.array([1, 2, 3]),
        torch.tensor([1, 2, 3]),
        [3, None],
        5,
        None,
    ],
)
def test_prompt_ids_validated(bad):
    with pytest.raises(ValueError, match="prompt_token_ids"):
        Sequence(bad, SamplingParams())


def test_prompt_ids_accepted_and_copied():
    seq = Sequence((4, 5, 6), SamplingParams())
    assert seq.prompt_token_ids == [4, 5, 6]
    assert type(seq.prompt_token_ids) is list

    seq = Sequence([np.int64(7), np.int32(8)], SamplingParams())
    assert seq.prompt_token_ids == [7, 8]
    assert all(type(t) is int for t in seq.prompt_token_ids)

    source = [1, 2, 3]
    seq = Sequence(source, SamplingParams())
    source.append(99)
    source[0] = -5
    assert seq.prompt_token_ids == [1, 2, 3]
    assert seq.prompt_token_ids is not source


@pytest.mark.parametrize("bad", [{"top_k": 3}, "greedy", None, 0.5])
def test_sampling_params_validated(bad):
    with pytest.raises(ValueError, match="sampling_params"):
        Sequence([1, 2], bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", 7, b"req", ["a"]])
def test_request_id_validated(bad):
    with pytest.raises(ValueError, match="request_id"):
        Sequence([1, 2], SamplingParams(), request_id=bad)  # type: ignore[arg-type]


def test_request_id_default_and_seq_ids_increase():
    first = Sequence([1, 2], SamplingParams())
    second = Sequence([1, 2], SamplingParams(), request_id="mine")
    third = Sequence([1, 2], SamplingParams())
    assert first.seq_id < second.seq_id < third.seq_id
    assert first.request_id == f"req-{first.seq_id}"
    assert second.request_id == "mine"
    assert third.request_id == f"req-{third.seq_id}"
    assert first.status is SequenceStatus.WAITING
    assert first.block_table is None
    assert first.num_computed_tokens == 0
    assert first.num_scheduled_tokens == 0
    assert first.finish_reason is None


def test_status_is_finished():
    finished = {
        SequenceStatus.FINISHED_STOPPED,
        SequenceStatus.FINISHED_LENGTH,
        SequenceStatus.FINISHED_ABORTED,
    }
    for status in SequenceStatus:
        assert status.is_finished is (status in finished)


def test_token_accounting_fresh_decode_and_recompute():
    seq = make_seq()
    seq.output_token_ids = [21, 22, 23]
    assert seq.prompt_len == 7
    assert seq.num_output_tokens == 3
    assert seq.total_tokens == 10
    # Nothing computed (a fresh prefill or a recompute after preemption), then the steady
    # decode state with only the frontier token pending, then everything resident.
    expected = [(0, 10, True), (9, 1, False), (10, 0, False)]
    for computed, to_process, prefill in expected:
        seq.num_computed_tokens = computed
        assert seq.num_tokens_to_process == to_process
        assert seq.is_prefill is prefill


def test_will_sample_and_advance():
    seq = make_seq()  # 7 prompt tokens
    seq.status = SequenceStatus.RUNNING
    seq.num_scheduled_tokens = 3
    assert not seq.will_sample_this_step()
    seq.advance_computed()
    assert seq.num_computed_tokens == 3
    seq.num_scheduled_tokens = 3
    assert not seq.will_sample_this_step()  # 3 + 3 = 6 < 7
    seq.advance_computed()
    assert seq.num_computed_tokens == 6
    seq.num_scheduled_tokens = 1
    assert seq.will_sample_this_step()  # reaches the frontier
    seq.advance_computed()
    assert seq.num_computed_tokens == 7
    seq.append_output_token(40)
    assert seq.output_token_ids == [40]
    seq.num_scheduled_tokens = 1  # decode: one frontier token, which samples
    assert seq.will_sample_this_step()


def test_tokens_at_matches_naive_and_rejects_bad_ranges():
    seq = make_seq(prompt=(1, 2, 3, 4, 5, 6))
    seq.output_token_ids = [7, 8, 9, 10]
    everything = seq.all_token_ids()
    assert everything == list(range(1, 11))
    for start, end in itertools.product(range(11), repeat=2):
        if start <= end:
            assert seq.tokens_at(start, end) == everything[start:end]
    for start, end in [(-1, 3), (3, 2), (0, 11), (11, 11), (-2, -1)]:
        with pytest.raises(ValueError, match="range"):
            seq.tokens_at(start, end)
    with pytest.raises(ValueError, match="range"):
        seq.tokens_at(0.0, 3)  # type: ignore[arg-type]
    # The returned list is a copy: editing it does not edit the sequence.
    seq.tokens_at(0, 6).append(99)
    assert seq.prompt_token_ids == [1, 2, 3, 4, 5, 6]


def test_last_token_id():
    seq = make_seq(prompt=(5, 6, 7))
    assert seq.last_token_id == 7
    seq.append_output_token(30)
    assert seq.last_token_id == 30
    seq.append_output_token(31)
    assert seq.last_token_id == 31


def test_check_stop_reasons():
    # None yet.
    seq = make_seq(max_tokens=4)
    seq.append_output_token(30)
    assert not seq.check_stop(99)
    assert seq.status is SequenceStatus.WAITING
    assert seq.finish_reason is None

    # A stop token id.
    seq = make_seq(max_tokens=4, stop_token_ids=[31])
    seq.append_output_token(31)
    assert seq.check_stop(99)
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"

    # EOS.
    seq = make_seq(max_tokens=4)
    seq.append_output_token(99)
    assert seq.check_stop(99)
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"

    # No EOS id known: the token is just a token.
    seq = make_seq(max_tokens=4)
    seq.append_output_token(99)
    assert not seq.check_stop(None)

    # ignore_eos ignores EOS, but not stop_token_ids.
    seq = make_seq(max_tokens=4, ignore_eos=True)
    seq.append_output_token(99)
    assert not seq.check_stop(99)
    seq = make_seq(max_tokens=4, ignore_eos=True, stop_token_ids=[99])
    seq.append_output_token(99)
    assert seq.check_stop(99)
    assert seq.finish_reason == "stop"

    # max_tokens.
    seq = make_seq(max_tokens=3)
    for token in (30, 31):
        seq.append_output_token(token)
        assert not seq.check_stop(99)
    seq.append_output_token(32)
    assert seq.check_stop(99)
    assert seq.status is SequenceStatus.FINISHED_LENGTH
    assert seq.finish_reason == "length"

    # A stop token on the last allowed token reports "stop", not "length".
    seq = make_seq(max_tokens=1, stop_token_ids=[31])
    seq.append_output_token(31)
    assert seq.check_stop(99)
    assert seq.finish_reason == "stop"

    # EOS on the last allowed token reports "stop" too, not "length".
    seq = make_seq(max_tokens=1)
    seq.append_output_token(99)
    assert seq.check_stop(99)
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"


def test_check_stop_does_not_overwrite_a_finished_sequence():
    # An abort can land between schedule() and the engine's post-processing.
    seq = make_seq(max_tokens=1)
    seq.status = SequenceStatus.FINISHED_ABORTED
    seq.finish_reason = "abort"
    seq.append_output_token(30)  # max_tokens is now reached
    assert not seq.check_stop(99)
    assert seq.status is SequenceStatus.FINISHED_ABORTED
    assert seq.finish_reason == "abort"


def test_reset_for_recompute_requires_freed_table():
    allocator = BlockAllocator(num_blocks=6)
    seq = make_seq(prompt=(1, 2, 3, 4, 5, 6, 7))
    seq.status = SequenceStatus.RUNNING
    seq.block_table = BlockTable(allocator, block_size=3)
    seq.block_table.allocate_for(7)  # three blocks: crosses two block boundaries
    seq.output_token_ids = [30, 31]
    seq.num_computed_tokens = 7
    seq.num_scheduled_tokens = 1
    table = seq.block_table

    with pytest.raises(RuntimeError, match="free"):
        seq.reset_for_recompute()
    # Nothing changed, and no blocks leaked or were released.
    assert seq.status is SequenceStatus.RUNNING
    assert seq.block_table is table
    assert seq.num_computed_tokens == 7
    assert seq.num_scheduled_tokens == 1
    assert allocator.num_free_blocks == 3

    table.free()
    seq.reset_for_recompute()
    assert seq.num_computed_tokens == 0
    assert seq.block_table is None
    assert seq.num_scheduled_tokens == 0
    assert seq.status is SequenceStatus.PREEMPTED
    assert seq.output_token_ids == [30, 31]
    assert seq.num_tokens_to_process == 9  # the prompt and every output token again
    assert allocator.num_free_blocks == 6


def test_reset_for_recompute_without_a_table():
    seq = make_seq()
    seq.reset_for_recompute()
    assert seq.status is SequenceStatus.PREEMPTED
    assert seq.block_table is None


def _with_output(*tokens, **params):
    seq = make_seq(**params)
    for token in tokens:
        seq.append_output_token(token)
    return seq


@pytest.mark.parametrize("eos", [[11, 13], (11, 13), {11, 13}, frozenset({11, 13})])
def test_check_stop_any_id_in_list(eos):
    seq = _with_output(30, 13, max_tokens=9)
    assert seq.check_stop(eos)
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"

    seq = _with_output(30, 11, max_tokens=9)
    assert seq.check_stop(eos)
    assert seq.finish_reason == "stop"

    seq = _with_output(30, 12, max_tokens=9)
    assert not seq.check_stop(eos)
    assert seq.status is SequenceStatus.WAITING
    assert seq.finish_reason is None


def test_check_stop_int_and_none_still_work():
    seq = _with_output(99, max_tokens=9)
    assert seq.check_stop(99)
    assert seq.finish_reason == "stop"

    seq = _with_output(98, max_tokens=9)
    assert not seq.check_stop(99)

    seq = _with_output(99, max_tokens=9)
    assert not seq.check_stop(None)
    assert not seq.check_stop([])
    assert not seq.check_stop(())
    assert not seq.check_stop(set())


def test_check_stop_ignore_eos_covers_the_whole_list():
    for token in (11, 13):
        seq = _with_output(token, max_tokens=9, ignore_eos=True)
        assert not seq.check_stop([11, 13])
        assert seq.status is SequenceStatus.WAITING


def test_stop_token_ids_apply_even_with_ignore_eos():
    seq = _with_output(13, max_tokens=9, ignore_eos=True, stop_token_ids=[13])
    assert seq.check_stop([11, 13])
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"

    seq = _with_output(11, max_tokens=9, ignore_eos=True, stop_token_ids=[13])
    assert not seq.check_stop([11, 13])
    assert seq.status is SequenceStatus.WAITING


@pytest.mark.parametrize(
    "bad",
    ["13", [True], [1.5], b"x", bytearray(b"x"), True, 1.5, [13, "x"], [[13]], {"a": 1}, object()],
    ids=repr,
)
def test_check_stop_rejects_bad_eos_arg(bad):
    # max_tokens=1 so that a check that did run would change the state.
    seq = _with_output(13, max_tokens=1)
    with pytest.raises(ValueError, match="eos_token_ids"):
        seq.check_stop(bad)
    assert seq.status is SequenceStatus.WAITING
    assert seq.finish_reason is None
    assert seq.output_token_ids == [13]


def test_mark_stop_string_beats_length():
    seq = _with_output(30, 31, max_tokens=2)
    assert seq.check_stop(99)
    assert seq.status is SequenceStatus.FINISHED_LENGTH
    seq.mark_stop_string()
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"

    # A running sequence that no check_stop has finished yet.
    seq = _with_output(30, max_tokens=9)
    seq.mark_stop_string()
    assert seq.status is SequenceStatus.FINISHED_STOPPED
    assert seq.finish_reason == "stop"


def test_mark_stop_string_never_overwrites_abort():
    seq = _with_output(30, max_tokens=9)
    seq.status = SequenceStatus.FINISHED_ABORTED
    seq.finish_reason = "abort"
    seq.mark_stop_string()
    assert seq.status is SequenceStatus.FINISHED_ABORTED
    assert seq.finish_reason == "abort"
