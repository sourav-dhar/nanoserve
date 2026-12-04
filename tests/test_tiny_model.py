"""Tests for the tiny random-weight Qwen3 checkpoint builder."""

import json
import pathlib
from typing import Literal

import pytest
import torch
from safetensors.torch import load_file

from tests.tiny_model import (
    GEMMA_CONFIG_EOS_TOKEN_IDS,
    GEMMA_GENERATION_EOS_TOKEN_IDS,
    TINY_DIMS,
    TINY_GEMMA_DIMS,
    load_hf_gemma_reference,
    load_hf_reference,
    random_token_ids,
    write_tiny_checkpoint,
    write_tiny_gemma_checkpoint,
)


def test_same_seed_same_weights_different_seed_differs(tmp_path: pathlib.Path) -> None:
    a = load_file(write_tiny_checkpoint(tmp_path / "a", seed=0) / "model.safetensors")
    b = load_file(write_tiny_checkpoint(tmp_path / "b", seed=0) / "model.safetensors")
    c = load_file(write_tiny_checkpoint(tmp_path / "c", seed=1) / "model.safetensors")
    assert a.keys() == b.keys() == c.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert all(not torch.equal(a[k], c[k]) for k in a)


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
def test_checkpoint_loads_in_hf_with_the_written_weights(tmp_path: pathlib.Path, tie: bool) -> None:
    path = write_tiny_checkpoint(tmp_path, tie_word_embeddings=tie)
    saved = load_file(path / "model.safetensors")
    model = load_hf_reference(path)
    params = dict(model.named_parameters())
    assert params.keys() == {k for k in saved if tie is False or k != "lm_head.weight"}
    for name, tensor in params.items():
        assert torch.equal(tensor.detach(), saved[name]), name
    if tie:
        assert "lm_head.weight" not in saved
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    else:
        assert "lm_head.weight" in saved
        assert not torch.equal(saved["lm_head.weight"], saved["model.embed_tokens.weight"])


@pytest.mark.parametrize("style", ["theta", "parameters"])
def test_rope_styles(tmp_path: pathlib.Path, style: Literal["theta", "parameters"]) -> None:
    path = write_tiny_checkpoint(tmp_path, rope_style=style)
    raw = json.loads((path / "config.json").read_text())
    if style == "theta":
        assert raw["rope_theta"] == 54321.0
        assert raw["rope_scaling"] is None
        assert "rope_parameters" not in raw
    else:
        assert raw["rope_parameters"]["rope_theta"] == 54321.0
        assert "rope_theta" not in raw
    assert load_hf_reference(path).config.rope_parameters["rope_theta"] == 54321.0


def test_builder_leaves_the_global_rng_untouched(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    write_tiny_checkpoint(tmp_path)
    assert torch.equal(torch.rand(3), expected)


def test_config_files_mimic_qwen3(tmp_path: pathlib.Path) -> None:
    path = write_tiny_checkpoint(tmp_path)
    raw = json.loads((path / "config.json").read_text())
    assert raw["eos_token_id"] == 11
    assert json.loads((path / "generation_config.json").read_text())["eos_token_id"] == [11, 13]
    for key in ("vocab_size", "hidden_size", "head_dim", "num_key_value_heads"):
        assert raw[key] == TINY_DIMS[key]


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
def test_tiny_logits_are_informative(tmp_path: pathlib.Path, tie: bool) -> None:
    model = load_hf_reference(write_tiny_checkpoint(tmp_path, tie_word_embeddings=tie))
    ids = torch.tensor([random_token_ids(10)])
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    assert logits.shape == (TINY_DIMS["vocab_size"],)
    assert logits.std().item() >= 0.5


def test_random_token_ids_are_seeded_and_in_range() -> None:
    ids = random_token_ids(50, seed=3)
    assert ids == random_token_ids(50, seed=3)
    assert ids != random_token_ids(50, seed=4)
    assert len(ids) == 50
    assert all(0 <= i < TINY_DIMS["vocab_size"] for i in ids)


_GEMMA_LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "full_attention",
]


def test_gemma_dims_are_distinct_and_extend_the_qwen_dims() -> None:
    dims = TINY_GEMMA_DIMS
    for key, value in TINY_DIMS.items():
        if key != "rope_theta":
            assert dims[key] == value, key
    assert dims["rope_theta"] == 54321.0
    assert dims["rope_local_theta"] == 1234.0
    assert dims["sliding_window"] == 7
    assert dims["query_pre_attn_scalar"] == 24
    assert dims["layer_types"] == _GEMMA_LAYER_TYPES
    scalars = [
        dims[k]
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
    ]
    scalars += [
        dims["hidden_size"] // dims["num_attention_heads"],
        dims["num_attention_heads"] // dims["num_key_value_heads"],
        dims["num_attention_heads"] * dims["head_dim"],
        dims["num_key_value_heads"] * dims["head_dim"],
    ]
    assert len(set(scalars)) == len(scalars), scalars
    assert dims["sliding_window"] % 4 != 0  # not a multiple of the pool block size used in tests
    assert dims["rope_theta"] != dims["rope_local_theta"]


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
def test_gemma_parameters_style_config_and_weights(tmp_path: pathlib.Path, tie: bool) -> None:
    path = write_tiny_gemma_checkpoint(tmp_path, tie_word_embeddings=tie)
    raw = json.loads((path / "config.json").read_text())
    assert raw["model_type"] == "gemma3_text"
    assert raw["layer_types"] == _GEMMA_LAYER_TYPES
    rope = raw["rope_parameters"]
    assert rope["full_attention"]["rope_theta"] == 54321.0
    assert rope["sliding_attention"]["rope_theta"] == 1234.0
    assert raw["tie_word_embeddings"] is tie
    assert raw["sliding_window"] == 7
    assert raw["query_pre_attn_scalar"] == 24
    assert raw["eos_token_id"] == GEMMA_CONFIG_EOS_TOKEN_IDS == [1, 9]
    assert "rope_theta" not in raw
    assert "rope_local_base_freq" not in raw
    saved = load_file(path / "model.safetensors")
    assert ("lm_head.weight" in saved) is (not tie)
    assert json.loads((path / "generation_config.json").read_text()) == {
        "eos_token_id": GEMMA_GENERATION_EOS_TOKEN_IDS
    }
    assert GEMMA_GENERATION_EOS_TOKEN_IDS == [1, 9, 12]


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
def test_gemma_published_style_config(tmp_path: pathlib.Path, tie: bool) -> None:
    path = write_tiny_gemma_checkpoint(tmp_path, tie_word_embeddings=tie, config_style="published")
    raw = json.loads((path / "config.json").read_text())
    assert raw["rope_theta"] == 54321.0
    assert raw["rope_local_base_freq"] == 1234.0
    assert raw["rope_scaling"] is None
    assert raw["sliding_window_pattern"] == 2
    for key in ("layer_types", "rope_parameters", "_sliding_window_pattern"):
        assert key not in raw, key
    if tie:
        assert "tie_word_embeddings" not in raw
    else:
        assert raw["tie_word_embeddings"] is False
    assert raw["eos_token_id"] == [1, 9]
    assert ("lm_head.weight" in load_file(path / "model.safetensors")) is (not tie)
    model = load_hf_gemma_reference(path)
    assert model.config.layer_types == [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ]
    assert model.config.rope_parameters["full_attention"]["rope_theta"] == 54321.0
    assert model.config.rope_parameters["sliding_attention"]["rope_theta"] == 1234.0
    assert model.config.tie_word_embeddings is tie


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
def test_gemma_checkpoints_load_in_hf_and_styles_share_weights(
    tmp_path: pathlib.Path, tie: bool
) -> None:
    a = write_tiny_gemma_checkpoint(tmp_path / "a", tie_word_embeddings=tie)
    b = write_tiny_gemma_checkpoint(
        tmp_path / "b", tie_word_embeddings=tie, config_style="published"
    )
    saved_a = load_file(a / "model.safetensors")
    saved_b = load_file(b / "model.safetensors")
    assert saved_a.keys() == saved_b.keys()
    assert all(torch.equal(saved_a[k], saved_b[k]) for k in saved_a)
    model = load_hf_gemma_reference(a)
    assert model.config.layer_types == _GEMMA_LAYER_TYPES
    assert model.config.rope_parameters["full_attention"]["rope_theta"] == 54321.0
    assert model.config.rope_parameters["sliding_attention"]["rope_theta"] == 1234.0
    params = dict(model.named_parameters())
    for name, tensor in params.items():
        assert torch.equal(tensor.detach(), saved_a[name]), name
    assert all(p.dtype == torch.float32 for p in params.values())
    assert not model.training
    assert model.config._attn_implementation == "eager"
    if tie:
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    else:
        assert not torch.equal(saved_a["lm_head.weight"], saved_a["model.embed_tokens.weight"])


def test_gemma_seed_controls_weights_and_global_rng_is_untouched(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    a = load_file(write_tiny_gemma_checkpoint(tmp_path / "a", seed=0) / "model.safetensors")
    assert torch.equal(torch.rand(3), expected)
    b = load_file(write_tiny_gemma_checkpoint(tmp_path / "b", seed=0) / "model.safetensors")
    c = load_file(write_tiny_gemma_checkpoint(tmp_path / "c", seed=1) / "model.safetensors")
    assert a.keys() == b.keys() == c.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert all(not torch.equal(a[k], c[k]) for k in a)


def test_gemma_norm_weights_are_centered_on_zero(tmp_path: pathlib.Path) -> None:
    saved = load_file(write_tiny_gemma_checkpoint(tmp_path) / "model.safetensors")
    norms = [v for k, v in saved.items() if k.endswith("norm.weight")]
    assert len(norms) == 4 * 5 + 2 * 5 + 1
    assert all(v.ndim == 1 for v in norms)
    flat = torch.cat(norms)
    # Measured (seed 0, 1168 norm values): norm mean 0.0042, norm std 0.2515 (NORM_JITTER is
    # 0.25); q_proj std 0.2025 (MATRIX_STD is 0.2). A Qwen-style draw would centre on 1.
    assert abs(flat.mean().item()) < 0.1
    assert flat.std().item() > 0.1
    matrix = saved["model.layers.0.self_attn.q_proj.weight"]
    assert 0.15 < matrix.std().item() < 0.25


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
def test_gemma_tiny_logits_are_informative(tmp_path: pathlib.Path, tie: bool) -> None:
    model = load_hf_gemma_reference(write_tiny_gemma_checkpoint(tmp_path, tie_word_embeddings=tie))
    ids = torch.tensor([random_token_ids(10)])
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    assert logits.shape == (TINY_GEMMA_DIMS["vocab_size"],)
    assert logits.std().item() >= 0.5
