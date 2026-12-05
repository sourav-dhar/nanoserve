"""The tiny engine fixtures: a 97-id tokenizer, checkpoints that carry it, an HF greedy oracle."""

import json
import string

import pytest
import torch

from nanoserve.config import EngineConfig
from nanoserve.model import build_model
from nanoserve.model.loader import load_config
from nanoserve.tokenizer import Tokenizer
from tests.engine_helpers import (
    PRINTABLE_ASCII,
    build_engine_tokenizer,
    hf_greedy_ids,
    tiny_config,
    write_tiny_engine_checkpoint,
)
from tests.model_helpers import PagedRunner, blocks_for
from tests.tiny_model import (
    GEMMA_GENERATION_EOS_TOKEN_IDS,
    GENERATION_EOS_TOKEN_IDS,
    TINY_DIMS,
    load_hf_reference,
    random_token_ids,
)

VOCAB = int(TINY_DIMS["vocab_size"])
DEFAULT_SPECIALS = {0, 1, 9, 11, 12, 13}


def test_printable_table_is_95_characters():
    assert PRINTABLE_ASCII == sorted(string.printable[:-5]) and len(PRINTABLE_ASCII) == 95


def test_tokenizer_has_97_ids_and_every_id_decodes(tmp_path):
    tokenizer = Tokenizer(str(build_engine_tokenizer(tmp_path)))
    assert len(tokenizer.hf) == VOCAB
    for token_id in range(VOCAB):
        text = tokenizer.decode([token_id])
        assert isinstance(text, str)
        assert (text == "") == (token_id in DEFAULT_SPECIALS), token_id
        if token_id not in DEFAULT_SPECIALS:
            assert len(text) == 1


def test_characters_past_the_table_encode_to_unk(tmp_path):
    tokenizer = Tokenizer(str(build_engine_tokenizer(tmp_path)))
    assert tokenizer.encode("{|}~", add_special_tokens=False) == [0, 0, 0, 0]


def test_tokenizer_ids_follow_the_sorted_printable_table(tmp_path):
    tokenizer = Tokenizer(str(build_engine_tokenizer(tmp_path)))
    remaining = [i for i in range(VOCAB) if i not in DEFAULT_SPECIALS]
    assert len(remaining) == 91
    for token_id, char in zip(remaining, PRINTABLE_ASCII):
        assert tokenizer.encode(char, add_special_tokens=False) == [token_id]


def test_tokenizer_round_trips_one_id_per_character(tmp_path):
    tokenizer = Tokenizer(str(build_engine_tokenizer(tmp_path)))
    text = "Hello, world! 123 ^_` [x] (a+b) \\ z"  # the default table ends at "z"; "{|}~" are unk
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert len(ids) == len(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.encode("a", add_special_tokens=False) != tokenizer.encode(
        "b", add_special_tokens=False
    )


def test_ids_in_special_ids_decode_to_empty_text(tmp_path):
    tokenizer = Tokenizer(str(build_engine_tokenizer(tmp_path, special_ids=(5, 40, 96))))
    for token_id in (0, 1, 5, 40, 96):
        assert tokenizer.decode([token_id]) == ""
    assert tokenizer.decode([5, 7, 40]) == tokenizer.decode([7])
    # ids 9..13 are ordinary characters when they are not special
    assert all(tokenizer.decode([i]) != "" for i in (9, 11, 12, 13))
    assert len(tokenizer.hf) == VOCAB


def test_tokenizer_has_its_own_eos_and_pad_and_a_chat_template(tmp_path):
    tokenizer = Tokenizer(str(build_engine_tokenizer(tmp_path)))
    assert tokenizer.pad_token_id == 0 and tokenizer.eos_token_id == 1
    ids = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}])
    assert isinstance(ids, list) and all(isinstance(i, int) and 0 <= i < VOCAB for i in ids)


def test_tokenizer_rejects_ids_it_cannot_hold(tmp_path):
    with pytest.raises(ValueError, match="special_ids"):
        build_engine_tokenizer(tmp_path, special_ids=(VOCAB,))
    with pytest.raises(ValueError, match="special_ids"):
        build_engine_tokenizer(tmp_path, special_ids=(-1,))


def test_tokenizer_rejects_non_integer_ids(tmp_path):
    for bad in (True, 9.0, "9"):
        with pytest.raises(TypeError, match="special_ids"):
            build_engine_tokenizer(tmp_path, special_ids=(bad,))


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_checkpoint_loads_through_build_model_and_tokenizer(arch, tmp_path):
    path = write_tiny_engine_checkpoint(tmp_path / arch, arch=arch)
    model, config, _ = build_model(str(path), device="cpu", dtype=torch.float32)
    tokenizer = Tokenizer(str(path))
    assert config.vocab_size == len(tokenizer.hf) == VOCAB
    assert model.device == "cpu"
    assert config.model_type == ("qwen3" if arch == "qwen3" else "gemma3_text")


def test_both_architectures_load_side_by_side(tmp_path):
    qwen = write_tiny_engine_checkpoint(tmp_path / "q", arch="qwen3")
    gemma = write_tiny_engine_checkpoint(tmp_path / "g", arch="gemma3")
    models = [build_model(str(p), device="cpu", dtype=torch.float32)[0] for p in (qwen, gemma)]
    tokenizers = [Tokenizer(str(p)) for p in (qwen, gemma)]
    assert type(models[0]) is not type(models[1])
    assert tokenizers[0].encode("abc", add_special_tokens=False) == tokenizers[1].encode(
        "abc", add_special_tokens=False
    )


def test_default_eos_lists_are_the_tiny_models_own(tmp_path):
    qwen = write_tiny_engine_checkpoint(tmp_path / "q", arch="qwen3")
    gemma = write_tiny_engine_checkpoint(tmp_path / "g", arch="gemma3")
    assert load_config(qwen).eos_token_ids == GENERATION_EOS_TOKEN_IDS
    assert load_config(gemma).eos_token_ids == GEMMA_GENERATION_EOS_TOKEN_IDS


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
@pytest.mark.parametrize("eos_ids", [[4], [20, 3], [1, 9, 77]])
def test_eos_override_gives_exactly_that_list(arch, eos_ids, tmp_path):
    path = write_tiny_engine_checkpoint(tmp_path, arch=arch, eos_ids=eos_ids)
    assert load_config(path).eos_token_ids == eos_ids
    assert json.loads((path / "generation_config.json").read_text())["eos_token_id"] == eos_ids
    assert json.loads((path / "config.json").read_text())["eos_token_id"] == eos_ids
    tokenizer = Tokenizer(str(path))
    for eos_id in eos_ids:  # an EOS id is special, so its text is never shown
        assert tokenizer.decode([eos_id]) == ""
    assert len(tokenizer.hf) == VOCAB


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_eos_ids_can_stay_visible_characters(arch, tmp_path):
    plain = Tokenizer(str(write_tiny_engine_checkpoint(tmp_path / "plain", arch=arch)))
    path = write_tiny_engine_checkpoint(
        tmp_path / "visible", arch=arch, eos_ids=[20, 40], eos_special=False
    )
    assert load_config(path).eos_token_ids == [20, 40]
    tokenizer = Tokenizer(str(path))
    for eos_id in (20, 40):  # an EOS id that is not special keeps its table character
        assert tokenizer.decode([eos_id]) == plain.decode([eos_id]) != ""
    # the table is the default one: every id decodes as it does without an override
    for token_id in range(VOCAB):
        assert tokenizer.decode([token_id]) == plain.decode([token_id])
    # the default set stays special, even when it is also an EOS id
    both = write_tiny_engine_checkpoint(
        tmp_path / "both", arch=arch, eos_ids=[9, 20], eos_special=False
    )
    assert Tokenizer(str(both)).decode([9]) == ""
    assert Tokenizer(str(both)).decode([20]) != ""


def test_eos_override_rejects_ids_outside_the_vocab(tmp_path):
    with pytest.raises(ValueError, match="eos_ids"):
        write_tiny_engine_checkpoint(tmp_path, eos_ids=[VOCAB])


def test_hf_greedy_ids_equals_iterated_paged_runner_argmax(tmp_path):
    path = write_tiny_engine_checkpoint(tmp_path, seed=3)
    prompt = random_token_ids(11, seed=5)
    expected = hf_greedy_ids(load_hf_reference(path), prompt, 6)
    assert len(expected) == 6 and all(isinstance(i, int) for i in expected)

    model, _, _ = build_model(str(path), device="cpu", dtype=torch.float32)
    runner = PagedRunner(model, num_blocks=blocks_for(3, 11 + 6), block_size=3)
    actual: list[int] = []
    feed = prompt
    for _ in range(6):
        actual.append(int(runner.step({0: feed})[0].argmax()))
        feed = [actual[-1]]
    assert actual == expected


def test_hf_greedy_ids_does_not_mutate_the_prompt_and_zero_is_empty(tmp_path):
    hf = load_hf_reference(write_tiny_engine_checkpoint(tmp_path))
    prompt = [3, 4, 5]
    assert hf_greedy_ids(hf, prompt, 0) == []
    hf_greedy_ids(hf, prompt, 2)
    assert prompt == [3, 4, 5]


def test_tiny_config_defaults_and_overrides(tmp_path):
    config = tiny_config(tmp_path)
    assert isinstance(config, EngineConfig)
    assert config.model == str(tmp_path)
    assert (config.device, config.dtype) == ("cpu", torch.float32)
    assert (config.block_size, config.max_num_seqs, config.max_num_batched_tokens) == (3, 4, 7)
    assert (config.seed, config.num_kv_blocks) == (1234, 40)
    override = tiny_config(tmp_path, block_size=5, num_kv_blocks=9, seed=1)
    assert (override.block_size, override.num_kv_blocks, override.seed) == (5, 9, 1)


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_tie_word_embeddings_override(arch, tmp_path):
    from safetensors import safe_open

    def keys(path):
        with safe_open(path / "model.safetensors", "pt") as f:
            return set(f.keys())

    default = write_tiny_engine_checkpoint(tmp_path / "default", arch=arch)
    untied = write_tiny_engine_checkpoint(tmp_path / "untied", arch=arch, tie_word_embeddings=False)
    tied = write_tiny_engine_checkpoint(tmp_path / "tied", arch=arch, tie_word_embeddings=True)
    assert "lm_head.weight" not in keys(default)  # None keeps the writer default: tied
    assert "lm_head.weight" not in keys(tied)
    assert "lm_head.weight" in keys(untied)
