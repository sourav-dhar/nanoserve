"""The ``LLM`` offline front end on the tiny checkpoints (CPU, FP32, no real model).

Every ``LLM`` here is built with an explicit device, dtype, pool size and seed (mirroring
``tiny_config``), and the ``NANOSERVE_*`` variables are cleared, so neither the environment nor
the MPS auto-pick reaches it. Prompts use table characters only (space..z; the tiny tokenizer
maps ``{|}~`` to the unk id). Expected texts come from a separate ``LLMEngine`` driven by hand
through ``add_request`` and ``step``, never from another ``LLM`` call.
"""

from __future__ import annotations

import random

import pytest
import torch

from nanoserve.config import SamplingParams
from nanoserve.engine.llm_engine import LLM, EngineError, LLMEngine
from nanoserve.scheduler import RequestTooLargeError
from tests.engine_helpers import (
    CHECKPOINT_SEED,
    POOL_BLOCKS,
    PRINTABLE_ASCII,
    greedy,
    tiny_config,
    write_tiny_engine_checkpoint,
)

TABLE_CHARS = PRINTABLE_ASCII[: ord("z") - ord(" ") + 1]  # space..z
ENV_VARS = (
    "MODEL_ID",
    "MODEL_DIR",
    "NANOSERVE_DEVICE",
    "NANOSERVE_BLOCK_SIZE",
    "NANOSERVE_MAX_NUM_SEQS",
    "NANOSERVE_MAX_NUM_BATCHED_TOKENS",
    "NANOSERVE_GPU_MEMORY_UTILIZATION",
    "NANOSERVE_ATTENTION_BACKEND",
)
STEP_CAP = 400


def text_of(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(TABLE_CHARS) for _ in range(length))


PROMPTS = [text_of(11, 1), text_of(17, 2), text_of(5, 3)]


@pytest.fixture(scope="module", params=["qwen3", "gemma3"])
def ckpt(request, tmp_path_factory):
    arch = request.param
    return write_tiny_engine_checkpoint(
        tmp_path_factory.mktemp(f"llm-{arch}"),
        arch=arch,
        seed=CHECKPOINT_SEED,
        tie_word_embeddings=False if arch == "gemma3" else None,
    )


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def make_llm(path) -> LLM:
    return LLM(
        model=str(path),
        device="cpu",
        dtype=torch.float32,
        block_size=3,
        num_kv_blocks=POOL_BLOCKS,
        seed=1234,
        max_num_seqs=4,
        max_num_batched_tokens=7,
    )


def reference_run(path, requests):
    """Drive a fresh engine by hand: ``(texts in request order, request ids in finish order)``.

    ``requests`` is a list of ``(prompt_text_or_ids, SamplingParams)``.
    """
    engine = LLMEngine(tiny_config(path))
    ids = []
    for prompt, params in requests:
        key = "prompt" if isinstance(prompt, str) else "prompt_token_ids"
        ids.append(engine.add_request(sampling_params=params, **{key: prompt}).request_id)
    texts = {request_id: "" for request_id in ids}
    finish_order = []
    for _ in range(STEP_CAP):
        if not engine.has_unfinished():
            break
        for out in engine.step():
            texts[out.request_id] += out.delta_text
            if out.finished:
                finish_order.append(out.request_id)
    assert not engine.has_unfinished()
    return [texts[i] for i in ids], [ids.index(i) for i in finish_order]


def assert_clean(engine: LLMEngine) -> None:
    assert not engine.has_unfinished()
    assert engine.scheduler.num_waiting == 0 and engine.scheduler.num_running == 0
    assert engine.allocator.num_free_blocks == POOL_BLOCKS
    assert engine._seqs == {}
    assert engine.output_processor.num_registered == 0
    assert engine.generators.num_cached == 0


def test_llm_builds_the_engine_from_its_arguments(ckpt):
    llm = make_llm(ckpt)
    assert isinstance(llm.engine, LLMEngine)
    assert llm.engine.config.model == str(ckpt)
    assert llm.engine.config.block_size == 3 and llm.engine.config.num_kv_blocks == POOL_BLOCKS
    assert llm.engine.config.device == "cpu" and llm.engine.config.seed == 1234


def test_generate_returns_texts_in_prompt_order(ckpt):
    params = [
        greedy(8, ignore_eos=True),
        greedy(4, ignore_eos=True),
        greedy(2, ignore_eos=True),
    ]
    expected, finish_order = reference_run(ckpt, list(zip(PROMPTS, params)))
    assert finish_order[-1] == 0  # the first prompt finishes last
    assert finish_order != [0, 1, 2]
    assert len(set(expected)) == 3  # the three texts differ, so a swapped order shows

    llm = make_llm(ckpt)
    assert llm.generate(PROMPTS, params) == expected
    assert_clean(llm.engine)


def test_generate_text_is_the_concatenated_deltas(ckpt):
    n = 10
    (full,), _ = reference_run(ckpt, [(PROMPTS[0], greedy(n, ignore_eos=True))])
    assert len(full) >= 6  # a special token decodes to nothing, so this can be below n
    i = next(i for i in range(1, len(full) - 2) if full.find(full[i : i + 2]) == i)
    stop = full[i : i + 2]

    llm = make_llm(ckpt)
    (text,) = llm.generate([PROMPTS[0]], greedy(n, ignore_eos=True, stop=[stop]))
    assert text == full[:i]
    assert stop not in text
    assert_clean(llm.engine)


def test_generate_per_prompt_params_and_length_mismatch_raises(ckpt):
    params = [
        greedy(4, ignore_eos=True),
        SamplingParams(temperature=1.0, max_tokens=4, seed=31337, ignore_eos=True),
        SamplingParams(temperature=1.0, max_tokens=4, seed=0, ignore_eos=True),
    ]
    llm = make_llm(ckpt)
    got = llm.generate(PROMPTS, params)
    assert len(set(got)) == 3
    # Each request has its own params: greedy and the two seeded streams, one engine batch.
    # The seeded rows are compared with a run of the same batch on a fresh engine, since a
    # seeded row is only reproducible given the same logits (batch neighbours are the same).
    expected, _ = reference_run(ckpt, list(zip(PROMPTS, params)))
    assert got == expected

    # One object applies to every prompt.
    same = greedy(3, ignore_eos=True)
    expected, _ = reference_run(ckpt, [(prompt, same) for prompt in PROMPTS])
    assert llm.generate(PROMPTS, same) == expected

    with pytest.raises(ValueError, match="sampling_params"):
        llm.generate(PROMPTS, params[:2])
    with pytest.raises(ValueError, match="sampling_params"):
        llm.generate(PROMPTS[:2], params)
    assert_clean(llm.engine)  # nothing was queued by the rejected calls

    with pytest.raises(TypeError):
        llm.generate("one prompt, not a list", same)  # type: ignore[arg-type]
    assert llm.generate([], same) == []


def test_generate_is_atomic(ckpt):
    llm = make_llm(ckpt)
    params = [
        SamplingParams(temperature=1.0, max_tokens=4, seed=31337),
        SamplingParams(temperature=1.0, max_tokens=4, seed=0),
        SamplingParams(temperature=1.0, max_tokens=4, seed=7),
    ]
    prompts = [PROMPTS[0], PROMPTS[1], "a" * 200]  # 200 + 4 - 1 tokens do not fit 40 blocks of 3
    with pytest.raises(RequestTooLargeError):
        llm.generate(prompts, params)
    assert_clean(llm.engine)

    # The engine is usable afterwards.
    again = llm.generate(PROMPTS[:2], greedy(3, ignore_eos=True))
    expected, _ = reference_run(ckpt, [(p, greedy(3, ignore_eos=True)) for p in PROMPTS[:2]])
    assert again == expected
    assert_clean(llm.engine)


def test_generate_aborts_its_requests_when_a_step_raises(ckpt, monkeypatch):
    llm = make_llm(ckpt)

    def boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(llm.engine, "step", boom)
    with pytest.raises(RuntimeError, match="boom"):
        llm.generate(PROMPTS, greedy(4, ignore_eos=True))
    assert_clean(llm.engine)


def test_chat_uses_the_template_ids(ckpt):
    llm = make_llm(ckpt)
    chats = [
        [{"role": "user", "content": "hello there"}],
        [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "what is a cat"},
        ],
    ]
    params = greedy(4, ignore_eos=True)
    ids = [llm.engine.tokenizer.apply_chat_template(chat) for chat in chats]
    assert ids[0] != ids[1]

    seen = []
    real_add = llm.engine.add_request

    def spy(**kwargs):
        seen.append(kwargs)
        return real_add(**kwargs)

    llm.engine.add_request = spy
    got = llm.chat(chats, params)
    assert [kwargs["prompt_token_ids"] for kwargs in seen] == ids
    assert all(kwargs.get("prompt") is None for kwargs in seen)  # ids, never re-encoded text
    expected, _ = reference_run(ckpt, [(prompt_ids, params) for prompt_ids in ids])
    assert got == expected
    assert_clean(llm.engine)


def test_generate_raises_engine_error_after_draining(ckpt):
    llm = make_llm(ckpt)
    engine = llm.engine
    params = greedy(5, ignore_eos=True)
    healthy_expected, _ = reference_run(ckpt, [(PROMPTS[1], params)])

    real_execute = engine.runner.execute
    victims: list[str] = []

    def execute(scheduled):
        result = real_execute(scheduled)
        if not victims and len(result.sampling_seqs) >= 2:
            result.logits[0, 4] = float("nan")  # the first sampling row fails
            victims.append(result.sampling_seqs[0].request_id)
        return result

    real_step = engine.step
    finals: dict[str, str | None] = {}

    def step():
        outputs = real_step()
        finals.update({o.request_id: o.finish_reason for o in outputs if o.finished})
        return outputs

    engine.runner.execute = execute
    engine.step = step
    with pytest.raises(EngineError) as info:
        llm.generate(PROMPTS[:2], params)
    engine.runner.execute = real_execute
    engine.step = real_step

    assert len(victims) == 1
    assert victims[0] in str(info.value)
    # The failing request errored and the other one ran to its own end (drained, not aborted).
    assert finals.pop(victims[0]) == "error"
    assert list(finals.values()) == ["length"]
    assert not engine.has_unfinished()  # drained before raising
    assert_clean(engine)

    # The engine is reusable and the healthy request was not disturbed by the failure.
    (text,) = llm.generate([PROMPTS[1]], params)
    assert text == healthy_expected[0]
    assert_clean(engine)
