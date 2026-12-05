"""Fixtures for engine tests: tiny checkpoints with a matching tokenizer, an HF greedy oracle.

Kept out of ``conftest.py`` (which stays self-contained). Every tiny-engine request must pass an
explicit ``SamplingParams(max_tokens=M, ...)`` with ``ceil((P + M - 1) / block_size) <=
num_kv_blocks``: the default ``max_tokens=128`` would be rejected by the 40-block pool of
``tiny_config``. Greedy tests pass ``temperature=0.0``.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Collection
from typing import Literal

import torch
from tokenizers import Regex, decoders, models, pre_tokenizers
from tokenizers import Tokenizer as RawTokenizer
from transformers import PreTrainedTokenizerFast

from nanoserve.config import EngineConfig, SamplingParams
from nanoserve.engine.llm_engine import LLMEngine
from nanoserve.engine.sequence import RequestOutput
from tests.tiny_model import TINY_DIMS, write_tiny_checkpoint, write_tiny_gemma_checkpoint
from tests.tiny_tokenizer import CHAT_TEMPLATE

VOCAB_SIZE = int(TINY_DIMS["vocab_size"])
DEFAULT_SPECIAL_IDS = (9, 11, 12, 13)
"""Ids the tiny checkpoints use as EOS (Qwen 11 and 13, Gemma 1, 9 and 12), plus 0 and 1."""
PRINTABLE_ASCII = [chr(code) for code in range(32, 127)]
"""The 95 printable ASCII characters in order; the character table of the tokenizer."""
TABLE_CHARS = PRINTABLE_ASCII[: ord("z") - ord(" ") + 1]
"""The characters space..z: the ones a tiny-tokenizer id decodes to in the default checkpoints."""
PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|eos|>"
CHECKPOINT_SEED = 0
POOL_BLOCKS = 40
"""The pool of ``tiny_config``."""


def _check_ids(name: str, ids: Collection[int]) -> None:
    for token_id in ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"{name} must hold integers, got {token_id!r}")
        if not 0 <= token_id < VOCAB_SIZE:
            raise ValueError(f"{name} must lie in [0, {VOCAB_SIZE}), got {token_id}")


def build_engine_tokenizer(
    path: pathlib.Path, special_ids: Collection[int] = DEFAULT_SPECIAL_IDS
) -> pathlib.Path:
    """Write a 97-id tokenizer matching the tiny models to ``path`` and return ``path``.

    Ids 0 (``<|pad|>``) and 1 (``<|eos|>``, the tokenizer's own EOS) are always special, and so
    is every id in ``special_ids`` (skipped on decode). Each remaining id is one printable ASCII
    character, taken in order from ``PRINTABLE_ASCII``. Text encodes to one id per character;
    a character outside the table encodes to the unk id 0, so tests use table characters only
    (newlines are not in the table; a newline run encodes to one unk id).
    The tokenizer carries the chat template of ``tests/tiny_tokenizer.py``.
    """
    _check_ids("special_ids", special_ids)
    special = sorted({0, 1} | set(special_ids))
    characters = iter(PRINTABLE_ASCII)
    vocab: dict[str, int] = {}
    extra_special: list[str] = []
    for token_id in range(VOCAB_SIZE):
        if token_id == 0:
            token = PAD_TOKEN
        elif token_id == 1:
            token = EOS_TOKEN
        elif token_id in special:
            token = f"<|special_{token_id}|>"
            extra_special.append(token)
        else:
            token = next(characters)
        vocab[token] = token_id

    raw = RawTokenizer(models.WordLevel(vocab=vocab, unk_token=PAD_TOKEN))
    raw.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    raw.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        additional_special_tokens=extra_special,
        clean_up_tokenization_spaces=False,
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(path)
    return path


def write_tiny_engine_checkpoint(
    path: pathlib.Path,
    *,
    arch: Literal["qwen3", "gemma3"] = "qwen3",
    seed: int = 0,
    eos_ids: list[int] | None = None,
    tie_word_embeddings: bool | None = None,
    eos_special: bool = True,
) -> pathlib.Path:
    """Write a tiny model and its tokenizer to ``path`` and return ``path``.

    ``tie_word_embeddings=None`` keeps each architecture's writer default (tied). A tied tiny
    Gemma greedily repeats one token (its logits are dominated by the input embedding), so tests
    that need varied greedy output pass ``False`` for it.

    ``eos_ids`` rewrites ``eos_token_id`` in both ``generation_config.json`` and ``config.json``
    (the loader merges the two, so rewriting one would leave the other's ids in the list), and
    those ids become special tokens of the tokenizer on top of the default set. With
    ``eos_special=False`` they stay ordinary characters of the table (visible when decoded, and
    the table is the default one), except ids that are in ``DEFAULT_SPECIAL_IDS`` anyway: a test
    that needs the text of a finishing EOS token to be visible passes it.
    """
    if eos_ids is not None:
        _check_ids("eos_ids", eos_ids)
    tie = {} if tie_word_embeddings is None else {"tie_word_embeddings": tie_word_embeddings}
    if arch == "qwen3":
        write_tiny_checkpoint(path, seed=seed, **tie)
    elif arch == "gemma3":
        write_tiny_gemma_checkpoint(path, seed=seed, **tie)
    else:
        raise ValueError(f"arch must be 'qwen3' or 'gemma3', got {arch!r}")
    if eos_ids is not None:
        for name in ("generation_config.json", "config.json"):
            file = path / name
            raw = json.loads(file.read_text())
            raw["eos_token_id"] = list(eos_ids)
            file.write_text(json.dumps(raw, indent=2))
    extra = list(eos_ids or []) if eos_special else []
    build_engine_tokenizer(path, special_ids=[*DEFAULT_SPECIAL_IDS, *extra])
    return path


def write_gate_checkpoint(
    path: pathlib.Path, arch: Literal["qwen3", "gemma3"], **kwargs
) -> pathlib.Path:
    """Like ``write_tiny_engine_checkpoint`` with ``CHECKPOINT_SEED`` and Gemma untied.

    The untied tiny Gemma has varied greedy output; the tied one repeats a single token, which
    would turn the gate, oracle and pressure tests into vacuous passes. ``kwargs`` (for example
    ``eos_ids``) pass through.
    """
    return write_tiny_engine_checkpoint(
        path,
        arch=arch,
        seed=CHECKPOINT_SEED,
        tie_word_embeddings=False if arch == "gemma3" else None,
        **kwargs,
    )


def assert_drained(engine: LLMEngine, pool: int = POOL_BLOCKS) -> None:
    """Nothing is left behind: no request, no blocks, no processor or generator state."""
    assert not engine.has_unfinished()
    assert engine._seqs == {}
    assert engine.output_processor.num_registered == 0
    assert engine.generators.num_cached == 0
    assert engine.allocator.num_free_blocks == pool


def hf_greedy_ids(hf_model, prompt_ids: list[int], n: int) -> list[int]:
    """``n`` greedy ids by full-recompute argmax in FP32 on CPU, with no KV cache.

    For tiny models only: each step reruns the whole sequence. ``hf_model`` comes from
    ``load_hf_reference`` or ``load_hf_gemma_reference`` (FP32, eager attention, CPU).
    """
    ids = list(prompt_ids)
    generated: list[int] = []
    for _ in range(n):
        with torch.inference_mode():
            logits = hf_model(input_ids=torch.tensor([ids]), logits_to_keep=1).logits
        next_id = int(logits[0, -1].float().argmax())
        generated.append(next_id)
        ids.append(next_id)
    return generated


def tiny_config(path: pathlib.Path, **overrides) -> EngineConfig:
    """An ``EngineConfig`` for the tiny checkpoint at ``path``; keyword arguments override."""
    fields = {
        "model": str(path),
        "device": "cpu",
        "dtype": torch.float32,
        "block_size": 3,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 7,
        "seed": 1234,
        "num_kv_blocks": 40,
    }
    return EngineConfig(**{**fields, **overrides})


def greedy(max_tokens: int, **kwargs) -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=max_tokens, **kwargs)


def run_all(engine: LLMEngine, *, max_steps: int = 200) -> list[list[RequestOutput]]:
    """Step until nothing is unfinished, returning each step's outputs; fail on the bound."""
    steps: list[list[RequestOutput]] = []
    while engine.has_unfinished():
        assert len(steps) < max_steps, "engine still has unfinished requests"
        steps.append(engine.step())
    return steps


def run_request(
    engine: LLMEngine, prompt_ids: list[int], params: SamplingParams, request_id: str = "r"
) -> list[RequestOutput]:
    """Run one request alone and return its outputs in order."""
    engine.add_request(prompt_token_ids=prompt_ids, sampling_params=params, request_id=request_id)
    return [out for step in run_all(engine) for out in step]


def greedy_run(engine: LLMEngine, prompt_ids: list[int], n: int) -> tuple[list[int], list[str]]:
    """One ``ignore_eos`` greedy run of ``n`` tokens: the ids and the text of each token."""
    outputs = run_request(engine, prompt_ids, greedy(n, ignore_eos=True), request_id="probe")
    assert len(outputs) == n
    return [o.token_id for o in outputs], [o.delta_text for o in outputs]
