"""A tiny random-weight Qwen3 checkpoint, built locally, so model tests need no network or weights.

``write_tiny_checkpoint`` lets HF write the checkpoint (``save_pretrained``) from a seeded
random init, then re-draws every parameter, because HF's default init (std 0.02) makes the
logits nearly flat and a wrong layer would hide behind the noise.
"""

from __future__ import annotations

import json
import pathlib
import random
from typing import Literal

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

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
"""Norm weights are drawn as ``1 + NORM_JITTER * N(0, 1)``."""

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


def random_token_ids(n: int, seed: int = 0) -> list[int]:
    """Return ``n`` token ids in ``[0, vocab_size)`` drawn from a ``seed``-ed generator."""
    rng = random.Random(seed)
    return [rng.randrange(int(TINY_DIMS["vocab_size"])) for _ in range(n)]
