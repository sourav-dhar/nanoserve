"""Tiny random-weight Qwen3 and Gemma 3 checkpoints, built locally, so model tests need no network.

``write_tiny_checkpoint`` and ``write_tiny_gemma_checkpoint`` let HF write the checkpoint
(``save_pretrained``) from a seeded random init, then re-draw every parameter, because HF's
default init (std 0.02) makes the logits nearly flat and a wrong layer would hide behind the
noise.
"""

from __future__ import annotations

import json
import pathlib
import random
from typing import Any, Literal

import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, Qwen3Config, Qwen3ForCausalLM

TINY_DIMS: dict[str, int | float] = {
    "vocab_size": 97,
    "hidden_size": 48,
    "intermediate_size": 80,
    "num_hidden_layers": 5,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-5,
    "rope_theta": 54321.0,
}
"""Every dimension differs from every other, so a layer that reads the wrong one fails.

The rope theta is neither HF's default (10000.0), nor the reference's (1_000_000.0), nor the
real model's. The ``rms_norm_eps`` (1e-5) is not the 1e-6 that the loader, HF and the real
model all default to, so a forward that hard-codes the default fails.
"""

_GROUP_SIZE = TINY_DIMS["num_attention_heads"] // TINY_DIMS["num_key_value_heads"]
_DISTINCT = {
    "hidden_size": TINY_DIMS["hidden_size"],
    "intermediate_size": TINY_DIMS["intermediate_size"],
    "head_dim": TINY_DIMS["head_dim"],
    "num_attention_heads": TINY_DIMS["num_attention_heads"],
    "num_key_value_heads": TINY_DIMS["num_key_value_heads"],
    "group_size": _GROUP_SIZE,
    "q_width": TINY_DIMS["num_attention_heads"] * TINY_DIMS["head_dim"],
    "kv_width": TINY_DIMS["num_key_value_heads"] * TINY_DIMS["head_dim"],
    "vocab_size": TINY_DIMS["vocab_size"],
    "num_hidden_layers": TINY_DIMS["num_hidden_layers"],
}
assert len(set(_DISTINCT.values())) == len(_DISTINCT), _DISTINCT
assert TINY_DIMS["head_dim"] != TINY_DIMS["hidden_size"] // TINY_DIMS["num_attention_heads"]

MATRIX_STD = 0.2
"""Std of the re-drawn matrices (embedding, projections, MLP, head)."""
NORM_JITTER = 0.25
"""Spread of the norm weights. Qwen3 norms multiply by ``w``, so they are drawn as
``1 + NORM_JITTER * N(0, 1)``. Gemma norms multiply by ``1 + w``, so they are drawn as
``NORM_JITTER * N(0, 1)``, centred on 0."""

CONFIG_EOS_TOKEN_ID = 11
GENERATION_EOS_TOKEN_IDS = [11, 13]


def write_tiny_checkpoint(
    path: pathlib.Path,
    *,
    seed: int = 0,
    tie_word_embeddings: bool = True,
    rope_style: Literal["theta", "parameters"] = "theta",
) -> pathlib.Path:
    """Write ``config.json``, ``generation_config.json`` and ``model.safetensors`` to ``path``.

    ``rope_style="theta"`` writes the published format: a top-level ``rope_theta`` with
    ``rope_scaling: null`` and no ``rope_parameters``. ``"parameters"`` keeps what
    transformers 5 writes: ``rope_theta`` inside ``rope_parameters`` and no top-level key.
    The weights depend only on ``seed`` and ``tie_word_embeddings``. Returns ``path``.
    """
    dims = {k: v for k, v in TINY_DIMS.items() if k != "rope_theta"}
    config = Qwen3Config(
        **dims,
        rope_parameters={"rope_type": "default", "rope_theta": TINY_DIMS["rope_theta"]},
        tie_word_embeddings=tie_word_embeddings,
    )
    with torch.random.fork_rng(devices=[]):  # HF's init draws from the global RNG; leave it alone
        model = Qwen3ForCausalLM(config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():  # a tied head appears once
            noise = torch.randn(param.shape, generator=generator)
            if param.ndim == 1:
                assert name.endswith("norm.weight"), name
                param.copy_(1 + NORM_JITTER * noise)
            else:
                param.copy_(MATRIX_STD * noise)
    model.save_pretrained(path)

    config_path = path / "config.json"
    raw = json.loads(config_path.read_text())
    raw["eos_token_id"] = CONFIG_EOS_TOKEN_ID
    if rope_style == "theta":
        raw["rope_theta"] = raw.pop("rope_parameters")["rope_theta"]
        raw["rope_scaling"] = None
    config_path.write_text(json.dumps(raw, indent=2))

    generation = {"eos_token_id": GENERATION_EOS_TOKEN_IDS}
    (path / "generation_config.json").write_text(json.dumps(generation, indent=2))
    return path


def load_hf_reference(path: pathlib.Path, device: str = "cpu") -> Qwen3ForCausalLM:
    """Load the checkpoint in HF as a float32, eager-attention, eval-mode model on ``device``."""
    model = Qwen3ForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager")
    return model.eval().to(device)


TINY_GEMMA_DIMS: dict[str, Any] = {
    **TINY_DIMS,
    "sliding_window": 7,
    "query_pre_attn_scalar": 24,
    "rope_local_theta": 1234.0,
    "layer_types": [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ],
}
"""The Qwen3 dimensions plus Gemma's. ``rope_theta`` is the global (full attention) theta.

The window (7) is shorter than most test sequences and not a multiple of the pool block size
(4). ``query_pre_attn_scalar`` (24) is neither ``head_dim`` nor ``hidden_size // heads``, so a
forward that scales by ``head_dim ** -0.5`` fails. The layer pattern differs from what
``sliding_window_pattern`` 6, 3 or 2 would derive, so a loader that derives instead of reading
fails.
"""

_GEMMA_DISTINCT = [
    TINY_GEMMA_DIMS[k]
    for k in (
        "hidden_size",
        "intermediate_size",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "num_hidden_layers",
        "sliding_window",
        "query_pre_attn_scalar",
    )
] + [
    TINY_GEMMA_DIMS["hidden_size"] // TINY_GEMMA_DIMS["num_attention_heads"],
    _GROUP_SIZE,
    TINY_GEMMA_DIMS["num_attention_heads"] * TINY_GEMMA_DIMS["head_dim"],
    TINY_GEMMA_DIMS["num_key_value_heads"] * TINY_GEMMA_DIMS["head_dim"],
]
assert len(set(_GEMMA_DISTINCT)) == len(_GEMMA_DISTINCT), _GEMMA_DISTINCT
assert TINY_GEMMA_DIMS["sliding_window"] % 4 != 0, "the pool block size in tests is 4"
assert TINY_GEMMA_DIMS["rope_theta"] != TINY_GEMMA_DIMS["rope_local_theta"]
assert len(TINY_GEMMA_DIMS["layer_types"]) == TINY_GEMMA_DIMS["num_hidden_layers"]

GEMMA_CONFIG_EOS_TOKEN_IDS = [1, 9]
GEMMA_GENERATION_EOS_TOKEN_IDS = [1, 9, 12]
"""A union of the config's list, to test; the real checkpoint's two lists are equal."""


def write_tiny_gemma_checkpoint(
    path: pathlib.Path,
    *,
    seed: int = 0,
    tie_word_embeddings: bool = True,
    config_style: Literal["parameters", "published"] = "parameters",
) -> pathlib.Path:
    """Write ``config.json``, ``generation_config.json`` and ``model.safetensors`` to ``path``.

    ``config_style="parameters"`` keeps what transformers 5 writes: ``layer_types`` and a
    ``rope_parameters`` with one object per layer type. ``"published"`` rewrites it into the
    format of ``google/gemma-3-1b-it``: flat ``rope_theta`` (global) and ``rope_local_base_freq``
    (local), ``rope_scaling: null``, ``sliding_window_pattern: 2``, no ``layer_types``, and no
    ``tie_word_embeddings`` key when tied (the key's absence means tied). The weights depend
    only on ``seed`` and ``tie_word_embeddings``, so the tensors of the two styles are
    identical. HF, however, derives different ``layer_types`` from the pattern (sliding, full,
    sliding, full, sliding) than the ``parameters`` style lists (sliding, sliding, full,
    sliding, full), so do not compare logits across the two styles. Returns ``path``.
    """
    dims = TINY_GEMMA_DIMS
    config = Gemma3TextConfig(
        **{k: v for k, v in dims.items() if k not in ("rope_theta", "rope_local_theta")},
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": dims["rope_theta"]},
            "sliding_attention": {"rope_type": "default", "rope_theta": dims["rope_local_theta"]},
        },
        tie_word_embeddings=tie_word_embeddings,
    )
    with torch.random.fork_rng(devices=[]):  # HF's init draws from the global RNG; leave it alone
        model = Gemma3ForCausalLM(config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():  # a tied head appears once
            noise = torch.randn(param.shape, generator=generator)
            if param.ndim == 1:
                assert name.endswith("norm.weight"), name
                param.copy_(NORM_JITTER * noise)  # Gemma norms scale by 1 + weight
            else:
                param.copy_(MATRIX_STD * noise)
    model.save_pretrained(path)

    config_path = path / "config.json"
    raw = json.loads(config_path.read_text())
    raw["eos_token_id"] = GEMMA_CONFIG_EOS_TOKEN_IDS
    if config_style == "published":
        rope = raw.pop("rope_parameters")
        raw["rope_theta"] = rope["full_attention"]["rope_theta"]
        raw["rope_local_base_freq"] = rope["sliding_attention"]["rope_theta"]
        raw["rope_scaling"] = None
        raw["sliding_window_pattern"] = 2
        del raw["layer_types"], raw["_sliding_window_pattern"]
        if tie_word_embeddings:
            del raw["tie_word_embeddings"]
    config_path.write_text(json.dumps(raw, indent=2))

    generation = {"eos_token_id": GEMMA_GENERATION_EOS_TOKEN_IDS}
    (path / "generation_config.json").write_text(json.dumps(generation, indent=2))
    return path


def load_hf_gemma_reference(path: pathlib.Path, device: str = "cpu") -> Gemma3ForCausalLM:
    """Load the checkpoint in HF as a float32, eager-attention, eval-mode model on ``device``."""
    model = Gemma3ForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    )
    return model.eval().to(device)


def random_token_ids(n: int, seed: int = 0) -> list[int]:
    """Return ``n`` token ids in ``[0, vocab_size)`` drawn from a ``seed``-ed generator."""
    rng = random.Random(seed)
    return [rng.randrange(int(TINY_DIMS["vocab_size"])) for _ in range(n)]
