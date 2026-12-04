"""Tests for the tiny random-weight Qwen3 checkpoint builder."""

import json
import pathlib
from typing import Literal

import pytest
import torch
from safetensors.torch import load_file

from tests.tiny_model import (
    TINY_DIMS,
    load_hf_reference,
    random_token_ids,
    write_tiny_checkpoint,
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
