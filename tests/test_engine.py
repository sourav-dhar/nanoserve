"""``LLMEngine.step()`` end to end on tiny CPU FP32 checkpoints, Qwen3 and Gemma 3.

The tiny tokenizer only has ids for the characters space..z (91 of them), and one token is one
character, so text maths here is plain string slicing. Prompts are id lists (any id in [0, 97)).
Every request passes an explicit ``SamplingParams(temperature=0.0, max_tokens=M, ...)`` with
``ceil((P + M - 1) / 3) <= 40`` (the pool of ``tiny_config``); the default ``max_tokens=128``
would be rejected.

Data-driven tests (the two gates) discover a greedy run first and pick their stop id or stop
string from it. Their preconditions are asserted, so a weights change cannot turn a test into a
vacuous pass. ``CHECKPOINT_SEED`` and ``GATE_PROMPT`` were chosen by probing (seeds 0 to 9,
prompt seeds 0 to 59) so that every precondition holds for BOTH architectures (qwen3 and gemma3
tiny). The gates use an UNTIED tiny Gemma: with tied embeddings the tiny Gemma repeats one token
forever under greedy decoding (0 of 600 probed runs had four distinct leading tokens), so no
seed or prompt could satisfy ``len(set(T[:4])) == 4``. The HF oracle and the chunked-prefill test
use the untied one too, for the same reason: on the tied one a greedy run is near-constant, so a
sliding-window or chunking bug could leave its ids unchanged. ``ORACLE_PROMPT_SEED`` was probed
(seeds 100 to 159) so that all three prompts give at least 6 distinct tokens out of 12 on both
architectures. The tied tiny Gemma stays covered by the other tests (idle, drop, logging).
"""

from __future__ import annotations

import dataclasses
import json
import logging

import pytest
import torch

from nanoserve.engine import llm_engine
from nanoserve.engine.llm_engine import EngineError, EngineStats, LLMEngine
from nanoserve.scheduler import SequenceStatus
from nanoserve.scheduler.scheduler import SchedulerOutput
from tests.engine_helpers import (
    CHECKPOINT_SEED,
    TABLE_CHARS,
    assert_drained,
    greedy,
    greedy_run,
    hf_greedy_ids,
    run_all,
    run_request,
    tiny_config,
    write_gate_checkpoint,
    write_tiny_engine_checkpoint,
)
from tests.tiny_model import load_hf_gemma_reference, load_hf_reference, random_token_ids

GATE_PROMPT = random_token_ids(11, seed=10)
ORACLE_PROMPT_SEED = 122  # prompt i of the oracle tests is random_token_ids(length_i, seed=122 + i)
SPECIAL_IDS = {0, 1, 9, 11, 12, 13}  # decode to "" (the default special set of the tiny tokenizer)


@pytest.fixture(scope="module", params=["qwen3", "gemma3"])
def arch_ckpt(request, tmp_path_factory):
    """``(arch, path)`` of a tiny checkpoint written with ``CHECKPOINT_SEED``, default EOS ids."""
    arch = request.param
    path = write_tiny_engine_checkpoint(
        tmp_path_factory.mktemp(arch), arch=arch, seed=CHECKPOINT_SEED
    )
    return arch, path


@pytest.fixture(scope="module", params=["qwen3", "gemma3"])
def gate_ckpt(request, tmp_path_factory):
    """``(arch, path)`` for the gates, the oracle and chunking: like ``arch_ckpt``, Gemma untied."""
    arch = request.param
    return arch, write_gate_checkpoint(tmp_path_factory.mktemp(f"gate-{arch}"), arch)


# --- step protocol -----------------------------------------------------------------------------


def test_idle_step_returns_empty(arch_ckpt):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))
    assert engine.step() == []
    assert engine.step() == []
    assert_drained(engine)


def test_step_raises_engine_error_if_schedule_is_empty_while_unfinished(arch_ckpt, monkeypatch):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))
    engine.add_request(prompt_token_ids=GATE_PROMPT, sampling_params=greedy(4), request_id="r")
    monkeypatch.setattr(engine.scheduler, "schedule", lambda: SchedulerOutput())
    with pytest.raises(EngineError, match="scheduled nothing"):
        engine.step()


def test_stops_after_one_sample_per_sequence_per_step(arch_ckpt):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))
    lengths = (11, 17, 5)
    for i, length in enumerate(lengths):
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=i),
            sampling_params=greedy(6, ignore_eos=True),
            request_id=f"r{i}",
        )
    steps = run_all(engine)
    for outputs in steps:
        ids = [o.request_id for o in outputs]
        assert len(ids) == len(set(ids))
    # Every request produced exactly its 6 tokens, one per step it was sampled in.
    for i in range(len(lengths)):
        mine = [o for step in steps for o in step if o.request_id == f"r{i}"]
        assert [o.num_output_tokens for o in mine] == [1, 2, 3, 4, 5, 6]
        assert [o.finished for o in mine] == [False] * 5 + [True]
        assert mine[-1].finish_reason == "length"
        assert all(isinstance(o.token_id, int) and type(o.token_id) is int for o in mine)
    assert_drained(engine)


def test_finished_requests_are_dropped_in_the_same_step(arch_ckpt):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path, max_num_batched_tokens=64))  # both prompts fit one step
    engine.add_request(
        prompt_token_ids=random_token_ids(5, seed=1),
        sampling_params=greedy(2, ignore_eos=True, seed=31337),
        request_id="short",
    )
    engine.add_request(
        prompt_token_ids=random_token_ids(5, seed=2),
        sampling_params=greedy(6, ignore_eos=True, seed=0),
        request_id="long",
    )
    assert engine.generators.num_cached == 0
    engine.step()  # both prefill and sample their first token
    assert set(engine._seqs) == {"short", "long"}
    assert engine.generators.num_cached == 2
    outputs = engine.step()
    finished = [o for o in outputs if o.finished]
    assert [o.request_id for o in finished] == ["short"]
    # The invariant: a _seqs entry is a live scheduler sequence, so it left in the step it ended.
    assert set(engine._seqs) == {"long"}
    assert engine.output_processor.num_registered == 1
    assert engine.generators.num_cached == 1
    assert [s.request_id for s in engine.scheduler.running] == ["long"]
    assert engine.allocator.num_used_blocks == engine.scheduler.running[0].block_table.num_blocks
    # A reused id starts clean, it is not blocked by or merged with stale state.
    engine.add_request(
        prompt_token_ids=random_token_ids(5, seed=1),
        sampling_params=greedy(2, ignore_eos=True, seed=31337),
        request_id="short",
    )
    run_all(engine)
    assert_drained(engine)


def test_sample_is_called_only_when_some_row_samples(arch_ckpt, monkeypatch):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))  # budget 7: a 17-token prompt needs three steps
    engine.add_request(
        prompt_token_ids=random_token_ids(17, seed=4),
        sampling_params=greedy(3, ignore_eos=True),
        request_id="r",
    )
    real = llm_engine.sample
    calls: list[int] = []

    def spy(logits, meta, generators):
        calls.append(logits.shape[0])
        return real(logits, meta, generators)

    monkeypatch.setattr(llm_engine, "sample", spy)
    steps = run_all(engine)
    assert [len(step) for step in steps] == [0, 0, 1, 1, 1]  # two mid-prompt steps sample nothing
    assert calls == [1, 1, 1]


def test_step_logs_python_ints_at_debug(arch_ckpt, caplog, monkeypatch):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))
    logger = engine.logger
    # get_logger turns propagation off, so caplog (a root handler) sees nothing unless we allow it.
    monkeypatch.setattr(logger, "propagate", True)

    def step_lines():
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith("step ")]

    engine.add_request(prompt_token_ids=GATE_PROMPT, sampling_params=greedy(3), request_id="r")
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        run_all(engine)
    lines = step_lines()
    assert len(lines) >= 3
    for line in lines:
        payload = json.loads(line.removeprefix("step "))
        assert not {"level", "event", "logger"} & payload.keys()
        assert "num_prefill" not in payload and "num_decode" not in payload
        assert "num_discarded_tokens" in payload
        assert type(payload["num_discarded_tokens"]) is int
        assert all(type(value) in (int, float) for value in payload.values())

    # At INFO nothing is logged, and the isEnabledFor guard means log_step is not even called
    # (so no field is computed for a line nobody will see).
    caplog.clear()
    calls: list[dict] = []
    monkeypatch.setattr(llm_engine, "log_step", lambda logger, **fields: calls.append(fields))
    engine.add_request(prompt_token_ids=GATE_PROMPT, sampling_params=greedy(3), request_id="r2")
    with caplog.at_level(logging.INFO, logger=logger.name):
        run_all(engine)
    assert step_lines() == []
    assert calls == []
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        engine.add_request(prompt_token_ids=GATE_PROMPT, sampling_params=greedy(3), request_id="r3")
        run_all(engine)
    assert len(calls) >= 3  # the spy is wired to the call the guard protects


# --- stats -------------------------------------------------------------------------------------


def test_stats_idle(arch_ckpt):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))
    assert engine.step() == []
    assert engine.step() == []  # idle steps run no model, so they are not counted
    stats = engine.stats()
    assert isinstance(stats, EngineStats)
    assert stats.kv_blocks_total == 40
    assert stats.kv_blocks_free == 40
    assert stats.kv_pool_used == 0.0
    assert stats.kv_slot_utilization is None
    assert (stats.num_running, stats.num_waiting, stats.num_steps) == (0, 0, 0)
    assert (stats.num_preemptions_total, stats.num_discarded_tokens_total) == (0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        stats.num_steps = 1  # type: ignore[misc]
    assert stats.to_dict() == dataclasses.asdict(stats)
    assert set(stats.to_dict()) == {f.name for f in dataclasses.fields(EngineStats)}


def test_stats_track_blocks_and_steps(arch_ckpt):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path))
    block_size = engine.config.block_size
    for name, length in (("a", 5), ("b", 4)):
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=3),
            sampling_params=greedy(6, ignore_eos=True),
            request_id=name,
        )
    assert engine.stats().num_waiting == 2
    steps_run = 0
    while engine.has_unfinished():
        engine.step()
        steps_run += 1
        stats = engine.stats()
        assert stats.num_steps == steps_run
        assert stats.kv_blocks_total == engine.allocator.num_blocks
        assert stats.kv_blocks_free == engine.allocator.num_free_blocks
        assert stats.kv_pool_used == (stats.kv_blocks_total - stats.kv_blocks_free) / 40
        assert (stats.num_running, stats.num_waiting) == (
            engine.scheduler.num_running,
            engine.scheduler.num_waiting,
        )
        live = [seq for seq in engine._seqs.values() if seq.block_table is not None]
        if not live:
            assert stats.kv_slot_utilization is None
            continue
        # Without prefix sharing every block belongs to one table, so allocated blocks (total
        # minus free) is the sum of the table lengths.
        allocated = sum(len(seq.block_table.blocks) for seq in live)
        assert allocated == stats.kv_blocks_total - stats.kv_blocks_free
        computed = sum(seq.num_computed_tokens for seq in live)
        assert stats.kv_slot_utilization == computed / (allocated * block_size)
        assert 0.0 < stats.kv_slot_utilization <= 1.0
    assert steps_run > 3
    assert engine.step() == []  # an idle step after the work is done changes nothing
    final = engine.stats()
    assert final.num_steps == steps_run
    assert final.kv_blocks_free == final.kv_blocks_total
    assert final.kv_slot_utilization is None


def test_stats_totals_accumulate_preemptions(arch_ckpt):
    _, path = arch_ckpt
    engine = LLMEngine(tiny_config(path, num_kv_blocks=7, max_num_batched_tokens=16))
    outputs: list[SchedulerOutput] = []
    expected_discards: list[int] = []
    real_schedule = engine.scheduler.schedule

    def recording_schedule():
        before = {seq: seq.num_computed_tokens for seq in engine.scheduler.running}
        output = real_schedule()
        outputs.append(output)
        # An independent count: what each sequence that was running and is now preempted had.
        expected_discards.append(
            sum(n for seq, n in before.items() if seq.status is SequenceStatus.PREEMPTED)
        )
        return output

    engine.scheduler.schedule = recording_schedule
    for i in range(3):
        engine.add_request(
            prompt_token_ids=random_token_ids(5, seed=i),
            sampling_params=greedy(8, ignore_eos=True),
            request_id=f"r{i}",
        )
    seen_preemptions = 0
    while engine.has_unfinished():
        engine.step()
        stats = engine.stats()
        seen_preemptions = sum(o.num_preempted for o in outputs)
        assert stats.num_preemptions_total == seen_preemptions
        assert stats.num_discarded_tokens_total == sum(o.num_discarded_tokens for o in outputs)
    assert seen_preemptions > 0  # the scenario must preempt, or the totals prove nothing
    assert [o.num_discarded_tokens for o in outputs] == expected_discards
    final = engine.stats()
    assert final.num_discarded_tokens_total == sum(expected_discards) > 0
    assert final.num_steps == sum(1 for o in outputs if not o.is_empty)
    assert_drained(engine, pool=7)


def test_kv_budget_bytes(arch_ckpt, monkeypatch):
    _, path = arch_ckpt
    assert LLMEngine(tiny_config(path)).kv_budget_bytes is None  # explicit pool: nothing sized
    monkeypatch.setattr(llm_engine, "NON_CUDA_KV_BUDGET_BYTES", 1024**2)
    engine = LLMEngine(tiny_config(path, num_kv_blocks=None))
    assert engine.kv_budget_bytes == 1024**2


# --- the two gates -----------------------------------------------------------------------------


def test_stops_on_any_eos_id(gate_ckpt, tmp_path_factory):
    arch, plain_path = gate_ckpt
    T, texts = greedy_run(LLMEngine(tiny_config(plain_path)), GATE_PROMPT, 8)
    # Preconditions of the discovery: four distinct ordinary ids, so "stop at T[3]" is first
    # reached at step 4, T[1] is not T[0], and every token has visible text.
    assert len(set(T[:4])) == 4
    assert T[0] != T[1]
    assert not SPECIAL_IDS & set(T)
    assert all(len(text) == 1 for text in texts)
    a = next(i for i in range(2, 97) if i not in T and i not in SPECIAL_IDS)

    # The EOS ids stay ordinary characters of the tokenizer (eos_special=False), so the character
    # table is the plain one and the finishing EOS token has visible text: the text assertions
    # below can fail if the engine decodes it.
    path = write_gate_checkpoint(
        tmp_path_factory.mktemp("eos"), arch, eos_ids=[a, T[3]], eos_special=False
    )
    engine = LLMEngine(tiny_config(path))
    assert engine.eos_token_ids == (a, T[3])  # the tokenizer's own id 1 is not in play

    # ignore_eos runs on to max_tokens, and every token, an EOS id included, shows its text.
    full = run_request(engine, GATE_PROMPT, greedy(8, ignore_eos=True))
    assert [o.token_id for o in full] == T
    assert full[-1].finish_reason == "length"
    assert [o.delta_text for o in full] == texts
    assert texts[3] != ""

    # The second EOS id stops the request; the first one never occurs. The stop token's text is
    # not shown (it has some, see above), and its id is the last of the output.
    outputs = run_request(engine, GATE_PROMPT, greedy(8))
    assert [o.token_id for o in outputs] == T[:4]
    assert outputs[-1].finished and outputs[-1].finish_reason == "stop"
    assert not any(o.finished for o in outputs[:-1])
    assert "".join(o.delta_text for o in outputs) == "".join(texts[:3])
    assert outputs[-1].delta_text == ""
    assert_drained(engine)

    # "Any" EOS id: the same list in the other order stops at T[3], now the FIRST entry.
    path2 = write_gate_checkpoint(
        tmp_path_factory.mktemp("eos-reversed"), arch, eos_ids=[T[3], a], eos_special=False
    )
    engine2 = LLMEngine(tiny_config(path2))
    assert engine2.eos_token_ids == (T[3], a)
    outputs = run_request(engine2, GATE_PROMPT, greedy(8))
    assert [o.token_id for o in outputs] == T[:4]
    assert outputs[-1].finish_reason == "stop"
    assert outputs[-1].delta_text == ""
    assert_drained(engine2)

    # A stop token id of the request stops even with ignore_eos, and its text is not shown.
    outputs = run_request(engine, GATE_PROMPT, greedy(8, ignore_eos=True, stop_token_ids=[T[1]]))
    assert [o.token_id for o in outputs] == T[:2]
    assert outputs[-1].finish_reason == "stop"
    assert "".join(o.delta_text for o in outputs) == texts[0]

    # Token id 1 is the tokenizer's EOS, not the model's: sampling it must not stop the request.
    # Preconditions: it is not in the model's EOS list, the model would not pick it unforced
    # (T[1] != 1, so the forcing is what puts it there), and the forced step really outputs it.
    assert 1 not in engine.eos_token_ids
    assert T[1] != 1
    real = engine.model.compute_logits
    state = {"calls": 0}

    def force_token_one(hidden, index):
        logits = real(hidden, index)
        if logits.shape[0]:
            state["calls"] += 1
            if state["calls"] == 2:
                logits = logits.clone()
                logits[:, 1] = logits.max() + 10.0
        return logits

    engine.model.compute_logits = force_token_one
    try:
        outputs = run_request(engine, GATE_PROMPT, greedy(6))
    finally:
        engine.model.compute_logits = real
    assert outputs[1].token_id == 1
    assert not outputs[1].finished
    assert len(outputs) == 6 and outputs[-1].finish_reason == "length"
    assert_drained(engine)


def test_stop_string_across_deltas(gate_ckpt):
    _, path = gate_ckpt
    n, i = 12, 4
    engine = LLMEngine(tiny_config(path))
    T, texts = greedy_run(engine, GATE_PROMPT, n)
    assert all(len(text) == 1 for text in texts)  # one token is one visible character
    X = "".join(texts)
    stop = X[i : i + 3]
    assert len(stop) == 3  # spans three tokens
    assert X.find(stop) == i  # and does not occur earlier

    outputs = run_request(engine, GATE_PROMPT, greedy(n, ignore_eos=True, stop=[stop]))
    emitted = ""
    for out in outputs:
        emitted += out.delta_text
        # No character of the stop string is ever shown: everything emitted is a prefix of X[:i].
        assert X[:i].startswith(emitted)
    assert emitted == X[:i]
    assert outputs[-1].finished and outputs[-1].finish_reason == "stop"
    assert [o.token_id for o in outputs] == T[: i + 3]  # stopped when the stop string completed
    assert not any(o.finished for o in outputs[:-1])
    assert_drained(engine)

    # Near miss at the end of the run: the stop string is the last two characters of X plus a
    # character that makes it absent from X. Its first character is held back after n - 1 tokens
    # (the longest suffix that is a proper prefix of the stop string), then released at the finish.
    near = next(X[-2:] + c for c in TABLE_CHARS if (X[-2:] + c) not in X)
    assert X[n - 3 : n - 1] != X[n - 2 :]  # so exactly one character is held after n - 1 tokens
    outputs = run_request(engine, GATE_PROMPT, greedy(n, ignore_eos=True, stop=[near]))
    assert len(outputs) == n
    assert outputs[-1].finish_reason == "length"
    assert "".join(o.delta_text for o in outputs) == X
    assert "".join(o.delta_text for o in outputs[:-1]) == X[: n - 2]  # held, not yet shown
    assert_drained(engine)


# --- oracle and chunking -----------------------------------------------------------------------

PROMPT_LENGTHS = (11, 17, 5)


def hf_reference(arch: str, path):
    return (load_hf_reference if arch == "qwen3" else load_hf_gemma_reference)(path)


def min_top_gap(hf, prompt: list[int], generated: list[int]) -> float:
    """The smallest top-1 minus top-2 logit gap over the steps that produced ``generated``."""
    with torch.inference_mode():
        logits = hf(input_ids=torch.tensor([prompt + generated])).logits[0]
    rows = logits[len(prompt) - 1 : len(prompt) + len(generated) - 1]
    top2 = rows.topk(2, dim=-1).values
    return float((top2[:, 0] - top2[:, 1]).min())


def run_three(path, **config) -> tuple[dict[str, list[int]], int]:
    """Three prompts together (lengths 11, 17, 5), greedy, 12 tokens: ids by request, steps."""
    engine = LLMEngine(tiny_config(path, **config))
    for i, length in enumerate(PROMPT_LENGTHS):
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=ORACLE_PROMPT_SEED + i),
            sampling_params=greedy(12, ignore_eos=True),
            request_id=f"r{i}",
        )
    steps = run_all(engine)
    ids: dict[str, list[int]] = {f"r{i}": [] for i in range(len(PROMPT_LENGTHS))}
    for step in steps:
        for out in step:
            ids[out.request_id].append(out.token_id)
    assert_drained(engine)
    for request_id, generated in ids.items():  # a near-constant run would prove little
        assert len(generated) == 12 and len(set(generated)) >= 6, (request_id, generated)
    return ids, len(steps)


def test_engine_matches_hf_greedy(gate_ckpt):
    arch, path = gate_ckpt
    ids, _ = run_three(path)
    hf = hf_reference(arch, path)
    gaps = []
    for i, length in enumerate(PROMPT_LENGTHS):
        prompt = random_token_ids(length, seed=ORACLE_PROMPT_SEED + i)
        assert ids[f"r{i}"] == hf_greedy_ids(hf, prompt, 12)
        gaps.append(min_top_gap(hf, prompt, ids[f"r{i}"]))
    # A greedy comparison is only meaningful when no step is close to a tie, or float noise in the
    # paged forward could flip the argmax. Measured here (Apple M6, torch 2.15.0, transformers
    # 5.22.2, CPU FP32): the smallest top-1 minus top-2 logit gap over these 36 steps was 0.0283
    # (qwen3) and 0.0480 (gemma3, untied; the tied one is degenerate, see the module docstring).
    # 1e-3 is far below that. Linux CI is the other place it must hold; if a new platform
    # measures a gap under 1e-3 here, the seed needs changing, not the tolerance.
    assert min(gaps) > 1e-3


def test_chunked_prefill_equals_unchunked(gate_ckpt):
    # Exact equality of ids, measured on this Mac (Apple M6, torch 2.15.0, transformers 5.22.2,
    # CPU FP32); Linux CI is the other place it must hold. It is checked for CPU FP32 only.
    _, path = gate_ckpt
    chunked, chunked_steps = run_three(path, max_num_batched_tokens=7)
    whole, whole_steps = run_three(path, max_num_batched_tokens=64)
    assert chunked_steps > whole_steps  # the prompts really were cut into pieces
    assert chunked == whole
