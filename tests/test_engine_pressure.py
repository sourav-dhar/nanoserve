"""``LLMEngine`` under pressure: a tight pool, random workloads, a non-finite row, seeds, aborts.

Same setup as ``tests/test_engine.py`` (tiny checkpoints, CPU FP32, explicit
``SamplingParams(max_tokens=M, ...)`` with ``ceil((P + M - 1) / 3) <= num_kv_blocks``; the tiny
tokenizer only knows the characters space..z, so stop strings use table characters only). The
tests whose logic needs varied output use the untied Gemma of ``gate_ckpt``.

Seed tests replay captured logits through ``sample`` with ``make_generator`` as the oracle: the
engine's own draw is compared with a draw made from the logits it saw, not with another run of
the engine. A seeded stream is reproducible "given the same logits row"; nothing here claims it
survives a change of batch neighbours.
"""

from __future__ import annotations

import json
import logging
import math
import random

import pytest
import torch

from nanoserve.config import SamplingParams
from nanoserve.engine import llm_engine
from nanoserve.engine.llm_engine import LLMEngine
from nanoserve.engine.sampler import build_sampling_metadata, make_generator, sample
from nanoserve.scheduler import SequenceStatus
from tests.engine_helpers import (
    TABLE_CHARS,
    assert_drained,
    greedy,
    run_all,
    run_request,
    tiny_config,
    write_gate_checkpoint,
    write_tiny_engine_checkpoint,
)
from tests.tiny_model import random_token_ids

STEP_CAP = 400


@pytest.fixture(scope="module", params=["qwen3", "gemma3"])
def gate_ckpt(request, tmp_path_factory):
    """``(arch, path)`` of a tiny checkpoint with varied greedy output (Gemma untied)."""
    arch = request.param
    return arch, write_gate_checkpoint(tmp_path_factory.mktemp(f"pressure-{arch}"), arch)


def live_sequences(engine: LLMEngine):
    return [*engine.scheduler.running, *engine.scheduler.waiting]


def assert_blocks_match_tables(engine: LLMEngine) -> None:
    held = sum(s.block_table.num_blocks for s in live_sequences(engine) if s.block_table)
    assert engine.allocator.num_used_blocks == held


class Spy:
    """Records what ``scheduler.schedule`` returned and what ``compute_logits`` produced.

    ``fault(call, request_ids, logits)`` may return a replacement for the logits of a step that
    samples (``call`` counts those steps from 0; ``request_ids`` names each row, in row order).
    ``logits`` keeps a copy of every sampling step's rows as the model gave them.
    """

    def __init__(self, engine: LLMEngine, fault=None) -> None:
        self.engine = engine
        self.fault = fault
        self.logits: list[torch.Tensor] = []
        self.num_preempted = 0
        self._scheduled = []
        real_schedule = engine.scheduler.schedule
        real_logits = engine.model.compute_logits

        def schedule():
            out = real_schedule()
            self._scheduled = list(out.scheduled)
            self.num_preempted += out.num_preempted
            return out

        def compute_logits(hidden, index):
            logits = real_logits(hidden, index)
            if logits.shape[0] == 0:
                return logits
            call = len(self.logits)
            self.logits.append(logits.clone())
            if self.fault is not None:
                ids = [
                    it.seq.request_id for it in self._scheduled if it.seq.will_sample_this_step()
                ]
                assert len(ids) == logits.shape[0]
                replaced = self.fault(call, ids, logits.clone())
                return logits if replaced is None else replaced
            return logits

        engine.scheduler.schedule = schedule
        engine.model.compute_logits = compute_logits


def replay(rows: list[torch.Tensor], params: SamplingParams, seed: int) -> list[int]:
    """The independent oracle: ``sample`` over captured one-row logits with a fresh generator."""
    generator = make_generator(seed, "cpu")
    meta = build_sampling_metadata([params], "cpu")
    return [int(sample(row, meta, [generator])[0]) for row in rows]


# --- a tight pool ------------------------------------------------------------------------------


def three_requests(engine: LLMEngine, max_tokens: int = 8, *, seeded: str | None = None) -> None:
    """Three greedy ``ignore_eos`` requests ``r0..r2``; ``seeded`` names one to sample instead.

    The seeded request uses ``temperature=0.8`` and ``seed=7``, so it gets a generator of its own.
    """
    for i, length in enumerate((11, 17, 5)):
        request_id = f"r{i}"
        params = greedy(max_tokens, ignore_eos=True)
        if request_id == seeded:
            params = SamplingParams(temperature=0.8, seed=7, max_tokens=max_tokens, ignore_eos=True)
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=50 + i),
            sampling_params=params,
            request_id=request_id,
        )


def collect_ids(steps) -> dict[str, list[int]]:
    ids: dict[str, list[int]] = {}
    for step in steps:
        for out in step:
            ids.setdefault(out.request_id, []).append(out.token_id)
    return ids


def test_tight_pool_preempts_and_finishes_without_leaks(gate_ckpt):
    # Greedy ids equal the roomy-pool run exactly. Measured on this Mac (Apple M6, torch 2.15.0,
    # CPU FP32); not measured on Linux CI yet, where it is only expected to hold. The sampled
    # request r1 is not compared: after a preemption its logits rows need not be the roomy run's,
    # so it is checked for its length, its finish and its generator only.
    _, path = gate_ckpt
    roomy = LLMEngine(tiny_config(path))
    three_requests(roomy, seeded="r1")
    expected = collect_ids(run_all(roomy))
    assert_drained(roomy)

    engine = LLMEngine(tiny_config(path, num_kv_blocks=9))
    spy = Spy(engine)
    released: list[tuple[str, set[str]]] = []  # (request id, ids with a cached generator)
    real_release = engine.generators.release

    def release(request_id: str) -> None:
        released.append((request_id, set(engine.generators._per_request)))
        real_release(request_id)

    engine.generators.release = release
    three_requests(engine, seeded="r1")
    most_cached = 0
    steps = []
    while engine.has_unfinished():
        assert len(steps) < STEP_CAP, "engine still has unfinished requests"
        steps.append(engine.step())
        most_cached = max(most_cached, engine.generators.num_cached)
    assert spy.num_preempted >= 1  # the pool really was too small for all three

    ids = collect_ids(steps)
    for request_id in ("r0", "r2"):
        assert ids[request_id] == expected[request_id]
    assert all(len(request_ids) == 8 for request_ids in ids.values())
    finals = {out.request_id: out for step in steps for out in step if out.finished}
    assert {rid: out.finish_reason for rid, out in finals.items()} == dict.fromkeys(ids, "length")

    # The sampled request really had a generator, so the final zero is not trivial.
    assert most_cached == 1
    assert ("r1", {"r1"}) in released
    assert engine.generators.num_cached == 0
    assert_drained(engine, pool=9)


# --- random workloads --------------------------------------------------------------------------


def random_params(rng: random.Random, max_tokens: int) -> SamplingParams:
    kwargs: dict = {"max_tokens": max_tokens, "ignore_eos": rng.random() < 0.5}
    if rng.random() < 0.5:
        kwargs["temperature"] = 0.0
    else:
        kwargs["temperature"] = rng.choice([0.7, 1.0, 1.5])
        if rng.random() < 0.5:
            kwargs["top_k"] = rng.randint(1, 30)
        if rng.random() < 0.5:
            kwargs["top_p"] = rng.choice([0.5, 0.9])
        if rng.random() < 0.5:
            kwargs["seed"] = rng.randint(0, 5)
    if rng.random() < 0.5:
        kwargs["stop_token_ids"] = rng.sample(range(2, 97), rng.randint(1, 2))
    if rng.random() < 0.5:
        stop = [
            "".join(rng.choices(TABLE_CHARS, k=rng.randint(1, 3))) for _ in range(rng.randint(1, 2))
        ]
        kwargs["stop"] = stop
    return SamplingParams(**kwargs)


@pytest.mark.parametrize("case", range(30))
def test_step_protocol_no_hang_fuzz(gate_ckpt, case):
    """Seeded random workloads with aborts and a possible NaN row never hang or leak.

    The pool is drawn from 9 to 20 and raised to the largest worst-case block count of the
    drawn requests, so every request is admissible (rejection is the scheduler's test).
    """
    _, path = gate_ckpt
    rng = random.Random(case)
    num_requests = rng.randint(1, 5)
    workload = []
    for i in range(num_requests):
        length, max_tokens = rng.randint(1, 20), rng.randint(1, 9)
        workload.append(
            (
                f"q{i}",
                random_token_ids(length, seed=rng.randrange(10**6)),
                random_params(rng, max_tokens),
            )
        )
    worst = max(math.ceil((len(p) + sp.max_tokens - 1) / 3) for _, p, sp in workload)
    pool = max(rng.randint(9, 20), worst)
    engine = LLMEngine(
        tiny_config(
            path,
            num_kv_blocks=pool,
            max_num_batched_tokens=rng.randint(4, 9),
            max_num_seqs=rng.randint(1, 5),
        )
    )
    nan_call, nan_pick = rng.randint(0, 12), rng.random()
    fault_fired: list[str] = []

    def fault(call, ids, logits):
        if call == nan_call:
            victim = ids[int(nan_pick * len(ids))]
            logits[ids.index(victim), 3] = float("nan")
            fault_fired.append(victim)
            return logits
        return None

    Spy(engine, fault if rng.random() < 0.5 else None)
    for request_id, prompt, params in workload:
        engine.add_request(prompt_token_ids=prompt, sampling_params=params, request_id=request_id)
    abort_step = rng.randint(0, 6) if rng.random() < 0.7 else None
    abort_target = rng.choice(workload)[0]

    finished: dict[str, str] = {}
    aborted = False
    for step_no in range(STEP_CAP):
        if not engine.has_unfinished():
            break
        if step_no == abort_step:
            aborted = engine.abort_request(abort_target)
            if aborted:
                finished[abort_target] = "abort"
            assert_blocks_match_tables(engine)
            if not engine.has_unfinished():
                break
        for out in engine.step():
            assert out.request_id not in finished, (case, out)
            if out.finished:
                finished[out.request_id] = out.finish_reason
            else:
                assert out.token_id is not None
        assert_blocks_match_tables(engine)
    else:
        if engine.has_unfinished():  # the last allowed step may be the one that drained it
            pytest.fail(f"case {case}: still unfinished after {STEP_CAP} steps")
    assert set(finished) == {r for r, _, _ in workload}, (case, finished)
    for victim in fault_fired:
        assert finished[victim] == "error"  # the NaN row is failed, never silently aborted
    assert_drained(engine, pool=pool)


# --- a non-finite row (D8) ---------------------------------------------------------------------

FAULT_PROMPTS = (7, 3, 5)  # all three fit one step (budget 64): every row samples on step 1


def fault_engine(path):
    engine = LLMEngine(tiny_config(path, max_num_batched_tokens=64))
    for i, length in enumerate(FAULT_PROMPTS):
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=70 + i),
            sampling_params=greedy(6, ignore_eos=True, seed=5 + i),
            request_id=f"r{i}",
        )
    return engine


def test_nonfinite_row_fails_only_that_request(gate_ckpt):
    _, path = gate_ckpt
    base = fault_engine(path)
    expected = collect_ids(run_all(base))
    assert all(len(ids) == 6 for ids in expected.values())

    engine = fault_engine(path)
    FAULT_CALL = 2  # the third sampling step: r1 has produced two tokens already

    def fault(call, ids, logits):
        if call == FAULT_CALL:
            assert ids == ["r0", "r1", "r2"]
            logits[1, 4] = float("nan")
            return logits
        return None

    Spy(engine, fault)
    outputs: dict[str, list] = {"r0": [], "r1": [], "r2": []}
    for _ in range(FAULT_CALL):
        for out in engine.step():
            outputs[out.request_id].append(out)
    victim = engine._seqs["r1"]
    computed_before = victim.num_computed_tokens
    assert len(victim.output_token_ids) == 2

    step_outputs = engine.step()
    assert [o.request_id for o in step_outputs] == ["r0", "r1", "r2"]
    error = step_outputs[1]
    assert error.token_id is None and error.delta_text == ""
    assert error.finished and error.finish_reason == "error"
    assert error.num_output_tokens == 2
    assert victim.status is SequenceStatus.FINISHED_ABORTED
    assert victim.finish_reason == "error"
    assert victim.output_token_ids == expected["r1"][:2]  # no token was appended
    assert victim.num_computed_tokens == computed_before  # aborted sequences are not advanced
    assert victim.block_table is None  # its blocks are free
    assert "r1" not in engine._seqs
    assert engine.generators.num_cached == 2  # r1's seeded generator is released
    assert engine.output_processor.num_registered == 2
    assert_blocks_match_tables(engine)
    for out in (step_outputs[0], step_outputs[2]):  # the healthy rows still sampled
        assert out.token_id == expected[out.request_id][2]
        outputs[out.request_id].append(out)

    for step in run_all(engine, max_steps=STEP_CAP):
        for out in step:
            outputs[out.request_id].append(out)
    for request_id in ("r0", "r2"):
        assert [o.token_id for o in outputs[request_id]] == expected[request_id]
    assert_drained(engine)

    # The id is reusable and its stream starts fresh.
    again = run_request(
        engine, random_token_ids(3, seed=71), greedy(6, ignore_eos=True, seed=6), "r1"
    )
    assert [o.token_id for o in again] == expected["r1"]


SEEDED_FAULT_PROMPTS = (7, 3, 5)


def stochastic_fault_engine(path):
    """Three temperature-1.0 requests with seeds 5, 6, 7, all sampling on the first step."""
    engine = LLMEngine(tiny_config(path, max_num_batched_tokens=64))
    for i, length in enumerate(SEEDED_FAULT_PROMPTS):
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=70 + i),
            sampling_params=SamplingParams(
                temperature=1.0, max_tokens=6, ignore_eos=True, seed=5 + i
            ),
            request_id=f"r{i}",
        )
    return engine


@pytest.mark.parametrize("victim", ["r0", "r1", "r2"])
def test_healthy_rows_are_resampled_with_their_own_generators(gate_ckpt, victim):
    """On the fault step a healthy seeded row draws what it draws without the fault.

    The rows are the same logits as in the no-fault run and each seeded generator is used for
    its own row only (the rejected call touched none), so the fault-step tokens must be equal.
    Later steps are not compared: the batch shape changes after the fault. The rows are
    stochastic, so a re-sample with the shared generator or with a misaligned generator list
    changes ids (the greedy rows of ``fault_engine`` never draw from a generator).
    """
    _, path = gate_ckpt
    fault_call = 2
    base = stochastic_fault_engine(path)
    baseline = {}
    for call in range(fault_call + 1):
        baseline = {o.request_id: o.token_id for o in base.step()}

    engine = stochastic_fault_engine(path)

    def fault(call, ids, logits):
        if call == fault_call:
            logits[ids.index(victim), 4] = float("nan")
            return logits
        return None

    Spy(engine, fault)
    for _ in range(fault_call):
        engine.step()
    outputs = {o.request_id: o for o in engine.step()}
    assert outputs[victim].token_id is None and outputs[victim].finish_reason == "error"
    healthy = [r for r in baseline if r != victim]
    assert len(healthy) == 2
    for request_id in healthy:
        assert outputs[request_id].token_id == baseline[request_id], request_id
    run_all(engine, max_steps=STEP_CAP)
    assert_drained(engine)


def test_all_rows_nonfinite_returns_only_error_outputs(gate_ckpt, monkeypatch):
    _, path = gate_ckpt
    engine = fault_engine(path)
    calls: list[int] = []
    real = llm_engine.sample

    def spy(logits, meta, generators):
        calls.append(logits.shape[0])
        return real(logits, meta, generators)

    monkeypatch.setattr(llm_engine, "sample", spy)
    Spy(engine, lambda call, ids, logits: torch.full_like(logits, float("nan")))
    outputs = engine.step()
    assert [o.request_id for o in outputs] == ["r0", "r1", "r2"]
    assert all(o.token_id is None and o.finish_reason == "error" for o in outputs)
    assert calls == [3]  # the rejected call; nothing is sampled for zero healthy rows
    assert_drained(engine)


def test_row_with_neg_inf_and_finite_max_is_not_failed(gate_ckpt):
    _, path = gate_ckpt
    engine = fault_engine(path)

    def fault(call, ids, logits):
        if call == 0:
            logits[0, 5] = float("nan")  # r0 fails, which sends the step down the failure path
            logits[1] = float("-inf")
            logits[1, 17] = 2.0  # r1: legal, its maximum is finite
            return logits
        return None

    Spy(engine, fault)
    outputs = {o.request_id: o for o in engine.step()}
    assert outputs["r0"].finish_reason == "error"
    assert outputs["r1"].token_id == 17 and not outputs["r1"].finished
    assert outputs["r2"].token_id is not None and not outputs["r2"].finished


def test_value_error_with_finite_logits_propagates(gate_ckpt, monkeypatch):
    _, path = gate_ckpt
    engine = fault_engine(path)

    def broken(logits, meta, generators):
        raise ValueError("a bug in the sampler, not in the logits")

    monkeypatch.setattr(llm_engine, "sample", broken)
    with pytest.raises(ValueError, match="a bug in the sampler"):
        engine.step()
    assert set(engine._seqs) == {"r0", "r1", "r2"}  # nothing was failed


def test_fault_while_other_sequence_is_mid_prompt(gate_ckpt):
    # The non-sampling sequence of a faulted step advances normally (its KV was written).
    _, path = gate_ckpt
    prompts = {"short": random_token_ids(3, seed=80), "long": random_token_ids(17, seed=81)}

    def build():
        engine = LLMEngine(tiny_config(path))  # budget 7: step 1 is short(3) + 4 of long
        for request_id, prompt in prompts.items():
            engine.add_request(
                prompt_token_ids=prompt,
                sampling_params=greedy(4, ignore_eos=True),
                request_id=request_id,
            )
        return engine

    expected = collect_ids(run_all(build()))
    engine = build()
    Spy(
        engine,
        lambda call, ids, logits: (
            logits.index_fill_(1, torch.tensor([0]), float("nan")) if call == 0 else None
        ),
    )
    first = engine.step()
    assert [(o.request_id, o.finish_reason) for o in first] == [("short", "error")]
    assert engine._seqs["long"].num_computed_tokens == 4
    ids = collect_ids(run_all(engine, max_steps=STEP_CAP))
    assert ids == {"long": expected["long"]}
    assert_drained(engine)


# --- seeds -------------------------------------------------------------------------------------

SEED_PROMPT = random_token_ids(5, seed=90)


def stochastic(**kwargs) -> SamplingParams:
    return SamplingParams(temperature=1.0, max_tokens=12, ignore_eos=True, **kwargs)


def run_alone(path, engine_seed: int, params: SamplingParams):
    engine = LLMEngine(tiny_config(path, seed=engine_seed))
    spy = Spy(engine)
    ids = [o.token_id for o in run_request(engine, SEED_PROMPT, params)]
    assert len(spy.logits) == len(ids)  # one row per step: a lone request
    return ids, spy.logits


def test_unseeded_streams_follow_the_engine_seed(gate_ckpt):
    _, path = gate_ckpt
    a, rows = run_alone(path, 0, stochastic())
    b, _ = run_alone(path, 0, stochastic())
    assert a == b
    # The draws of make_generator(0, "cpu") over the logits the engine saw: an engine seed
    # handled as `if seed:` (a fallback generator instead of seed 0) does not reproduce them.
    assert a == replay(rows, stochastic(), seed=0)
    c, _ = run_alone(path, 1234, stochastic())
    d, _ = run_alone(path, 5678, stochastic())
    assert len({tuple(a), tuple(c), tuple(d)}) == 3


def test_seed_zero_request_has_its_own_stream(gate_ckpt):
    _, path = gate_ckpt
    params = stochastic(seed=0)
    on_1234, rows = run_alone(path, 1234, params)
    on_5678, _ = run_alone(path, 5678, params)
    assert on_1234 == on_5678  # a shared generator would follow the engine seed
    assert on_1234 == replay(rows, params, seed=0)
    assert on_1234 != replay(rows, params, seed=1234)  # and it is not the shared stream


def test_seeded_request_is_reproducible_given_the_same_logits_row(gate_ckpt):
    """Given the same logits row, a seeded request draws the same token.

    The request runs alone twice (the same id, so its generator was released and made again) and
    both runs equal a replay of the captured logits through ``sample``. Nothing is claimed about
    batch neighbours: they change the logits rows, not the draw made from a given row.
    """
    _, path = gate_ckpt
    engine = LLMEngine(tiny_config(path))
    spy = Spy(engine)
    params = stochastic(seed=7)
    first = [o.token_id for o in run_request(engine, SEED_PROMPT, params)]
    second = [o.token_id for o in run_request(engine, SEED_PROMPT, params)]
    assert first == second
    assert first == replay(spy.logits[: len(first)], params, seed=7)
    assert_drained(engine)


# --- aborts and logging ------------------------------------------------------------------------


def test_abort_between_steps(gate_ckpt):
    _, path = gate_ckpt
    engine = LLMEngine(tiny_config(path, max_num_batched_tokens=64))
    for i in range(3):
        engine.add_request(
            prompt_token_ids=random_token_ids(5 + i, seed=60 + i),
            sampling_params=greedy(6, ignore_eos=True, seed=i),
            request_id=f"r{i}",
        )
    engine.step()
    assert engine.generators.num_cached == 3
    victim = engine._seqs["r1"]
    assert engine.abort_request("r1") is True
    assert victim.status is SequenceStatus.FINISHED_ABORTED
    assert engine.abort_request("r1") is False
    assert engine.abort_request("nope") is False
    assert engine.generators.num_cached == 2
    assert engine.output_processor.num_registered == 2
    assert "r1" not in engine._seqs
    assert_blocks_match_tables(engine)
    engine.step()  # the next schedule() does not raise
    assert_blocks_match_tables(engine)
    engine.add_request(  # the id is reusable
        prompt_token_ids=random_token_ids(4, seed=63),
        sampling_params=greedy(3, ignore_eos=True, seed=1),
        request_id="r1",
    )
    run_all(engine, max_steps=STEP_CAP)
    assert_drained(engine)


def test_log_step_does_not_sync(gate_ckpt, caplog, monkeypatch):
    _, path = gate_ckpt
    engine = LLMEngine(tiny_config(path))
    monkeypatch.setattr(engine.logger, "propagate", True)
    calls: list[int] = []
    real_item = torch.Tensor.item

    def counting_item(self):
        calls.append(1)
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    engine.add_request(prompt_token_ids=SEED_PROMPT, sampling_params=greedy(4), request_id="a")
    with caplog.at_level(logging.INFO, logger=engine.logger.name):
        run_all(engine)
    assert calls == []  # DEBUG off: log_step adds no .item() call
    caplog.clear()
    engine.add_request(prompt_token_ids=SEED_PROMPT, sampling_params=greedy(4), request_id="b")
    with caplog.at_level(logging.DEBUG, logger=engine.logger.name):
        run_all(engine)
    assert calls == []  # DEBUG on: the record is built from Python ints
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("step ")]
    assert lines
    for line in lines:
        payload = json.loads(line.removeprefix("step "))
        assert all(type(v) in (int, float) for v in payload.values())


# --- MPS ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mps_ckpt(tmp_path_factory):
    return write_tiny_engine_checkpoint(tmp_path_factory.mktemp("mps"), arch="qwen3", seed=0)


@pytest.mark.mps
def test_engine_runs_on_mps(mps_ckpt):
    # No id equality across devices or batch shapes: BF16 on MPS is batch dependent.
    engine = LLMEngine(tiny_config(mps_ckpt, device="mps", dtype=None))
    for i, length in enumerate((11, 17, 5)):
        engine.add_request(
            prompt_token_ids=random_token_ids(length, seed=i),
            sampling_params=SamplingParams(temperature=0.8, max_tokens=6, seed=i),
            request_id=f"r{i}",
        )
    steps = run_all(engine)
    finals = [o for step in steps for o in step if o.finished]
    assert len(finals) == 3 and all(o.finish_reason for o in finals)
    assert_drained(engine)


@pytest.mark.mps
def test_tight_pool_mps_without_leaks(mps_ckpt):
    engine = LLMEngine(tiny_config(mps_ckpt, device="mps", dtype=None, num_kv_blocks=9))
    spy = Spy(engine)
    three_requests(engine)
    steps = run_all(engine, max_steps=STEP_CAP)
    assert spy.num_preempted >= 1
    finals = [o for step in steps for o in step if o.finished]
    assert len(finals) == 3 and all(o.finish_reason for o in finals)
    assert_drained(engine, pool=9)
