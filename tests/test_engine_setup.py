"""``LLMEngine`` construction, KV sizing, request intake and abort, on tiny CPU FP32 checkpoints.

Nothing here calls ``step()``. The tiny tokenizer only has ids for the characters space..z
(91 of them), so prompt text sticks to those; prompt id lists may use any id in [0, 97). Every
request passes an explicit ``max_tokens`` small enough for the 40-block pool of ``tiny_config``
(``ceil((P + M - 1) / 3) <= 40``), because the default of 128 would be rejected.
"""

from __future__ import annotations

import json
import logging

import pytest
import torch
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.processors import TemplateProcessing

from nanoserve.config import SamplingParams
from nanoserve.engine import llm_engine
from nanoserve.engine.llm_engine import EngineGenerators, LLMEngine, _free_kv_bytes
from nanoserve.engine.sampler import make_generator
from nanoserve.kv import compute_num_kv_blocks
from nanoserve.scheduler import RequestTooLargeError, Sequence
from nanoserve.utils.logging import get_logger
from tests.engine_helpers import tiny_config, write_tiny_engine_checkpoint
from tests.tiny_model import (
    CONFIG_EOS_TOKEN_ID,
    GEMMA_CONFIG_EOS_TOKEN_IDS,
    GEMMA_GENERATION_EOS_TOKEN_IDS,
    GENERATION_EOS_TOKEN_IDS,
)

ENGINE_SEED = 1234
REQUEST_SEED = 31337
VOCAB = 97
MAX_POSITIONS = 256  # TINY_DIMS["max_position_embeddings"]
SHORT = SamplingParams(max_tokens=4, temperature=0.0)


@pytest.fixture(scope="module")
def qwen_path(tmp_path_factory):
    return write_tiny_engine_checkpoint(tmp_path_factory.mktemp("qwen"), arch="qwen3")


@pytest.fixture(scope="module")
def gemma_path(tmp_path_factory):
    return write_tiny_engine_checkpoint(tmp_path_factory.mktemp("gemma"), arch="gemma3")


@pytest.fixture(params=["qwen3", "gemma3"])
def arch_path(request, qwen_path, gemma_path):
    return qwen_path if request.param == "qwen3" else gemma_path


def snapshot(engine: LLMEngine) -> dict:
    """Everything a rejected request must leave exactly as it was."""
    return {
        "waiting": [seq.request_id for seq in engine.scheduler.waiting],
        "running": [seq.request_id for seq in engine.scheduler.running],
        "free_blocks": engine.allocator.num_free_blocks,
        "registered": engine.output_processor.num_registered,
        "cached_generators": engine.generators.num_cached,
        "seqs": sorted(engine._seqs),
    }


# --- max_model_len -----------------------------------------------------------------------------


def test_max_model_len_resolution(arch_path):
    config = tiny_config(arch_path)
    engine = LLMEngine(config)
    assert engine.max_model_len == MAX_POSITIONS
    assert engine.config.max_model_len == MAX_POSITIONS
    assert engine.scheduler.policy.max_model_len == MAX_POSITIONS
    assert config.max_model_len is None  # the caller's config is never mutated
    assert engine.config is not config

    explicit = tiny_config(arch_path, max_model_len=64)
    assert LLMEngine(explicit).max_model_len == 64
    assert explicit.max_model_len == 64

    too_long = tiny_config(arch_path, max_model_len=MAX_POSITIONS + 1)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        LLMEngine(too_long)
    assert too_long.max_model_len == MAX_POSITIONS + 1


# --- KV pool sizing ----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_kv_pool_sizing(qwen_path, monkeypatch, dtype):
    budget = 1024**2
    monkeypatch.setattr(llm_engine, "NON_CUDA_KV_BUDGET_BYTES", budget)
    explicit = tiny_config(qwen_path, num_kv_blocks=40, dtype=dtype)
    assert LLMEngine(explicit).kv_cache.num_blocks == 40

    config = tiny_config(qwen_path, num_kv_blocks=None, gpu_memory_utilization=0.5, dtype=dtype)
    engine = LLMEngine(config)
    bytes_per_token = engine.kv_cache.bytes_per_token()
    expected = compute_num_kv_blocks(budget, 0.5, bytes_per_token, 3)
    item_size = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}[dtype]
    assert bytes_per_token == 2 * 5 * 2 * 16 * item_size  # layers, kv heads, head dim, dtype
    assert engine.kv_cache.num_blocks == expected
    assert engine.allocator.num_blocks == expected
    assert engine.config.num_kv_blocks == expected
    assert config.num_kv_blocks is None  # the caller's config is never mutated

    # The constant is read when the engine is built, not when the module is imported.
    monkeypatch.setattr(llm_engine, "NON_CUDA_KV_BUDGET_BYTES", 2 * budget)
    assert LLMEngine(config).kv_cache.num_blocks == compute_num_kv_blocks(
        2 * budget, 0.5, bytes_per_token, 3
    )


def test_free_kv_bytes(monkeypatch):
    assert llm_engine.NON_CUDA_KV_BUDGET_BYTES == 2 * 1024**3
    monkeypatch.setattr(llm_engine, "NON_CUDA_KV_BUDGET_BYTES", 12345)
    assert _free_kv_bytes("cpu") == 12345
    assert _free_kv_bytes("mps") == 12345
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args, **kwargs: (777, 9999))
    assert _free_kv_bytes("cuda") == 777


def test_engine_ready_line(qwen_path, monkeypatch):
    monkeypatch.setattr(llm_engine, "NON_CUDA_KV_BUDGET_BYTES", 1024**2)
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = get_logger()
    saved_level = logger.level  # NANOSERVE_LOG_LEVEL may have set it above INFO
    handler = Capture(level=logging.DEBUG)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        LLMEngine(tiny_config(qwen_path, num_kv_blocks=None, max_model_len=64))
        LLMEngine(tiny_config(qwen_path))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved_level)
    ready = [line for line in records if line.startswith("engine_ready ")]
    assert len(ready) == 2
    derived, pinned = (json.loads(line.removeprefix("engine_ready ")) for line in ready)
    assert derived["model"] == str(qwen_path)
    assert derived["block_size"] == 3
    assert derived["max_model_len"] == 64
    assert derived["device"] == "cpu"
    assert derived["dtype"] == "torch.float32"
    assert derived["kv_budget_bytes"] == 1024**2
    assert derived["num_kv_blocks"] > 0
    assert pinned["num_kv_blocks"] == 40
    assert pinned["kv_budget_bytes"] is None  # fixed field set: null when the pool size is explicit
    assert set(pinned) == set(derived)


# --- EOS ids -----------------------------------------------------------------------------------


def test_eos_ids_come_from_the_model_config(qwen_path, gemma_path, tmp_path):
    qwen = LLMEngine(tiny_config(qwen_path))
    assert qwen.eos_token_ids == (11, 13)
    assert qwen.eos_token_ids == tuple(GENERATION_EOS_TOKEN_IDS)  # config's 11 repeats
    assert CONFIG_EOS_TOKEN_ID in qwen.eos_token_ids
    assert qwen.tokenizer.eos_token_id == 1  # the tokenizer's own EOS is never consulted
    assert qwen.tokenizer.eos_token_id not in qwen.eos_token_ids

    gemma = LLMEngine(tiny_config(gemma_path))
    assert gemma.eos_token_ids == tuple(GEMMA_GENERATION_EOS_TOKEN_IDS)
    assert set(GEMMA_CONFIG_EOS_TOKEN_IDS) <= set(gemma.eos_token_ids)
    assert len(gemma.eos_token_ids) == 3

    empty = write_tiny_engine_checkpoint(tmp_path / "no-eos", eos_ids=[])
    with pytest.raises(ValueError, match="no-eos"):
        LLMEngine(tiny_config(empty))


# --- add_request -------------------------------------------------------------------------------


def test_add_request_accepts_text_and_ids(qwen_path):
    engine = LLMEngine(tiny_config(qwen_path, num_kv_blocks=100))
    seq = engine.add_request(prompt="hello world", request_id="text")
    assert isinstance(seq, Sequence)
    assert seq.prompt_token_ids == engine.tokenizer.encode("hello world")
    assert seq.sampling_params == SamplingParams()  # None means the defaults
    assert engine._seqs["text"] is seq
    assert list(engine.scheduler.waiting) == [seq]
    assert engine.output_processor.num_registered == 1
    assert engine.has_unfinished()

    by_ids = engine.add_request(prompt_token_ids=[5, 6, 7], sampling_params=SHORT)
    assert by_ids.prompt_token_ids == [5, 6, 7]
    assert by_ids.sampling_params is SHORT
    assert by_ids.request_id.startswith("req-")
    assert engine._seqs[by_ids.request_id] is by_ids
    assert engine.output_processor.num_registered == 2

    assert not LLMEngine(tiny_config(qwen_path)).has_unfinished()


REJECTED = {
    "oversize": (
        RequestTooLargeError,
        lambda: {"prompt_token_ids": [5] * 100, "sampling_params": SamplingParams(max_tokens=30)},
    ),
    "prompt id at vocab size": (
        ValueError,
        lambda: {"prompt_token_ids": [3, VOCAB], "sampling_params": SHORT},
    ),
    "stop id at vocab size": (
        ValueError,
        lambda: {
            "prompt_token_ids": [3, 4],
            "sampling_params": SamplingParams(max_tokens=4, stop_token_ids=[VOCAB]),
        },
    ),
    "empty text prompt": (ValueError, lambda: {"prompt": "", "sampling_params": SHORT}),
    "empty id prompt": (ValueError, lambda: {"prompt_token_ids": [], "sampling_params": SHORT}),
    "both prompts": (
        ValueError,
        lambda: {"prompt": "hi", "prompt_token_ids": [3], "sampling_params": SHORT},
    ),
    "neither prompt": (ValueError, lambda: {"sampling_params": SHORT}),
    "live duplicate id": (
        ValueError,
        lambda: {"prompt_token_ids": [3, 4], "sampling_params": SHORT, "request_id": "dup"},
    ),
}


@pytest.mark.parametrize("case", list(REJECTED))
def test_rejected_request_leaves_no_state(qwen_path, case):
    error, make_kwargs = REJECTED[case]
    engine = LLMEngine(tiny_config(qwen_path))
    engine.add_request(prompt_token_ids=[8, 9, 10], sampling_params=SHORT, request_id="dup")
    engine.scheduler.schedule()  # "dup" is running, holding blocks
    engine.generators.for_rows([("dup", SamplingParams(seed=REQUEST_SEED))])
    before = snapshot(engine)
    assert before["running"] == ["dup"] and before["cached_generators"] == 1

    with pytest.raises(error):
        engine.add_request(**make_kwargs())
    assert snapshot(engine) == before


def test_rejected_duplicate_of_a_waiting_request(qwen_path):
    engine = LLMEngine(tiny_config(qwen_path, max_num_seqs=1))
    engine.add_request(prompt_token_ids=[1, 2, 3], sampling_params=SHORT, request_id="a")
    engine.add_request(prompt_token_ids=[1, 2, 3], sampling_params=SHORT, request_id="b")
    engine.scheduler.schedule()
    before = snapshot(engine)
    assert before["waiting"] == ["b"]
    with pytest.raises(ValueError, match="duplicate"):
        engine.add_request(prompt_token_ids=[4, 5], sampling_params=SHORT, request_id="b")
    assert snapshot(engine) == before


def test_add_request_encodes_with_special_tokens_once(gemma_path, tmp_path):
    # A copy of the tiny Gemma checkpoint whose tokenizer adds one BOS (special id 13) to every
    # encode, the way Gemma's does.
    path = write_tiny_engine_checkpoint(tmp_path / "bos", arch="gemma3")
    raw = RawTokenizer.from_file(str(path / "tokenizer.json"))
    bos = "<|special_13|>"
    bos_id = raw.token_to_id(bos)
    assert bos_id == 13
    raw.post_processor = TemplateProcessing(single=f"{bos} $A", special_tokens=[(bos, bos_id)])
    raw.save(str(path / "tokenizer.json"))

    engine = LLMEngine(tiny_config(path))
    plain = [engine.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in "hi"]
    # What a doubled BOS looks like: text that already carries the BOS, encoded with specials.
    doubled = engine.tokenizer.encode(bos + "hi")
    assert doubled == [bos_id, bos_id, *plain]

    seq = engine.add_request(prompt="hi", sampling_params=SHORT)
    assert seq.prompt_token_ids == [bos_id, *plain]

    # Chat-template ids go through unchanged, with no BOS added on top.
    chat_ids = engine.tokenizer.apply_chat_template([{"role": "user", "content": "hi"}])
    assert len(chat_ids) > 3
    chat = engine.add_request(
        prompt_token_ids=chat_ids,
        sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
    )
    assert chat.prompt_token_ids == chat_ids

    # The checkpoint without a BOS in its tokenizer is untouched by any of this.
    plain_engine = LLMEngine(tiny_config(gemma_path))
    assert plain_engine.add_request(prompt="hi", sampling_params=SHORT).prompt_token_ids == plain


# --- generators --------------------------------------------------------------------------------


def draw(generator: torch.Generator) -> list[float]:
    return torch.rand(4, generator=generator).tolist()


def test_generators_contract():
    generators = EngineGenerators(ENGINE_SEED, "cpu")
    plain = SamplingParams(temperature=0.8)
    seeded = SamplingParams(temperature=0.8, seed=REQUEST_SEED)
    zero = SamplingParams(temperature=0.8, seed=0)
    rows = [("plain", plain), ("seeded", seeded), ("zero", zero), ("other", plain)]
    shared, own, own_zero, other = generators.for_rows(rows)
    assert generators.num_cached == 2  # only the seeded requests are cached

    # Unseeded rows share the engine's generator.
    assert shared is other
    assert draw(shared) == draw(make_generator(ENGINE_SEED, "cpu"))
    # A seeded request has its own generator, and seed 0 is a seed like any other: it is not
    # the shared stream and not seed 1's.
    assert own is not shared and own_zero is not shared and own is not own_zero
    assert draw(own) == draw(make_generator(REQUEST_SEED, "cpu"))
    assert draw(own_zero) == draw(make_generator(0, "cpu"))
    assert draw(make_generator(0, "cpu")) != draw(make_generator(1, "cpu"))

    # Created once: the same object comes back on every call, so its stream continues.
    again = generators.for_rows([("seeded", seeded), ("zero", zero), ("plain", plain)])
    assert again[0] is own and again[1] is own_zero and again[2] is shared
    assert generators.num_cached == 2

    # Released ids start afresh: a reused id with another seed gets that seed's stream.
    generators.release("seeded")
    assert generators.num_cached == 1
    (reused,) = generators.for_rows([("seeded", SamplingParams(temperature=0.8, seed=8))])
    assert reused is not own
    assert draw(reused) == draw(make_generator(8, "cpu"))
    generators.release("never-seen")  # harmless
    assert generators.num_cached == 2


def test_generators_stream_continues_between_calls():
    generators = EngineGenerators(ENGINE_SEED, "cpu")
    seeded = [("r", SamplingParams(temperature=0.8, seed=REQUEST_SEED))]
    first = draw(generators.for_rows(seeded)[0])
    second = draw(generators.for_rows(seeded)[0])
    reference = make_generator(REQUEST_SEED, "cpu")
    assert [first, second] == [draw(reference), draw(reference)]


def test_engine_owns_generators_seeded_by_the_engine_seed(qwen_path):
    engine = LLMEngine(tiny_config(qwen_path))
    (shared,) = engine.generators.for_rows([("x", SamplingParams())])
    assert draw(shared) == draw(make_generator(ENGINE_SEED, "cpu"))
    assert engine.generators.num_cached == 0


# --- abort -------------------------------------------------------------------------------------


def test_abort_request_releases_everything(qwen_path):
    engine = LLMEngine(tiny_config(qwen_path, max_num_seqs=1))
    seeded = SamplingParams(max_tokens=4, temperature=0.8, seed=REQUEST_SEED)
    running = engine.add_request(prompt_token_ids=[3] * 5, sampling_params=seeded, request_id="run")
    waiting = engine.add_request(
        prompt_token_ids=[4] * 5, sampling_params=seeded, request_id="wait"
    )
    engine.scheduler.schedule()
    assert running in engine.scheduler.running and waiting in engine.scheduler.waiting
    engine.generators.for_rows([("run", seeded), ("wait", seeded)])
    held = engine.allocator.num_blocks - engine.allocator.num_free_blocks
    assert held > 0 and engine.generators.num_cached == 2
    assert engine.output_processor.num_registered == 2

    # An unknown id changes nothing.
    before = snapshot(engine)
    assert engine.abort_request("nobody") is False
    assert snapshot(engine) == before

    # A waiting request: no blocks to free; its state is dropped.
    assert engine.abort_request("wait") is True
    assert waiting.finish_reason == "abort"
    assert snapshot(engine) == {
        **before,
        "waiting": [],
        "registered": 1,
        "cached_generators": 1,
        "seqs": ["run"],
    }

    # A running request: its blocks come back, its generator and processor state are dropped.
    assert engine.abort_request("run") is True
    assert running.finish_reason == "abort"
    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks
    assert engine.output_processor.num_registered == 0
    assert engine.generators.num_cached == 0
    assert engine._seqs == {}
    assert not engine.has_unfinished()
    assert engine.abort_request("run") is False  # already gone

    # The ids are reusable, with a fresh generator.
    again = engine.add_request(prompt_token_ids=[3] * 5, sampling_params=seeded, request_id="run")
    assert again is not running and engine._seqs["run"] is again
    engine.scheduler.schedule()
    (generator,) = engine.generators.for_rows([("run", seeded)])
    assert draw(generator) == draw(make_generator(REQUEST_SEED, "cpu"))
    assert engine.generators.num_cached == 1
