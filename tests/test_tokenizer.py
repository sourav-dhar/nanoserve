import pytest
from transformers import AutoTokenizer

from nanoserve.tokenizer import Tokenizer
from tests.tiny_tokenizer import (
    build_metaspace_tokenizer,
    build_tiny_tokenizer,
    use_kwarg_chat_template,
)


@pytest.fixture
def tok(tmp_path) -> Tokenizer:
    return Tokenizer(str(build_tiny_tokenizer(tmp_path)))


def test_special_token_ids(tok):
    assert tok.eos_token_id == 1
    assert tok.pad_token_id == 0  # the reference's `pad or eos` returned 1 here


def test_encode_decode_roundtrip(tok):
    text = "A€B café, naïve"
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text
    assert tok.encode("café", add_special_tokens=False) == [260, 104]


def test_decode_skips_special_tokens(tok):
    assert tok.decode([*tok.encode("hi", add_special_tokens=False), tok.eos_token_id]) == "hi"


def test_apply_chat_template_returns_token_ids(tok):
    ids = tok.apply_chat_template([{"role": "user", "content": "hi"}])
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert ids == tok.encode("<|user|>hi\n<|assistant|>", add_special_tokens=False)


def test_metaspace_fixture_drops_the_leading_space_of_a_lone_token():
    hf = build_metaspace_tokenizer()
    assert hf.decode([3]) == "world"
    assert hf.decode([2, 3]) == "hello world"


def test_pad_token_id_falls_back_to_eos_when_the_tokenizer_has_no_pad(tmp_path):
    full, bare = tmp_path / "full", tmp_path / "bare"
    hf = AutoTokenizer.from_pretrained(str(build_tiny_tokenizer(full)))
    hf.pad_token = None
    hf.save_pretrained(bare)
    no_pad = Tokenizer(str(bare))
    assert no_pad.hf.pad_token_id is None
    assert no_pad.eos_token_id == 1
    assert no_pad.pad_token_id == no_pad.eos_token_id == 1


def test_apply_chat_template_without_generation_prompt(tok):
    messages = [{"role": "user", "content": "hi"}]
    ids = tok.apply_chat_template(messages, add_generation_prompt=False)
    assert ids == tok.encode("<|user|>hi\n", add_special_tokens=False)
    assert "<|assistant|>" not in tok.decode(ids, skip_special_tokens=False)
    with_prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
    assert with_prompt[: len(ids)] == ids and len(with_prompt) > len(ids)


def test_template_kwargs_reach_the_template(tmp_path):
    tok = Tokenizer(str(use_kwarg_chat_template(build_tiny_tokenizer(tmp_path))))
    messages = [{"role": "user", "content": "hi"}]
    plain = tok.apply_chat_template(messages)
    z = tok.encode("z", add_special_tokens=False)
    assert len(z) == 1

    assert tok.apply_chat_template(messages, chat_template_kwargs={"enable_thinking": False}) == [
        *plain,
        *z,
    ]
    # the same variable set to True, an unrelated variable, None and {} leave the ids as they were
    assert (
        tok.apply_chat_template(messages, chat_template_kwargs={"enable_thinking": True}) == plain
    )
    assert tok.apply_chat_template(messages, chat_template_kwargs={"unused": 1}) == plain
    assert tok.apply_chat_template(messages, chat_template_kwargs=None) == plain
    assert tok.apply_chat_template(messages, chat_template_kwargs={}) == plain
    # the kwarg is not remembered between calls, and the caller's dict is not changed
    kwargs = {"enable_thinking": False}
    tok.apply_chat_template(messages, chat_template_kwargs=kwargs)
    assert kwargs == {"enable_thinking": False}
    assert tok.apply_chat_template(messages) == plain


@pytest.mark.parametrize("key", ["tokenize", "return_dict", "add_generation_prompt", "messages"])
def test_reserved_template_kwargs_raise(tmp_path, key):
    tok = Tokenizer(str(use_kwarg_chat_template(build_tiny_tokenizer(tmp_path))))
    calls = []
    real = tok.hf.apply_chat_template
    tok.hf.apply_chat_template = lambda *a, **k: calls.append(1) or real(*a, **k)
    with pytest.raises(ValueError, match=key):
        tok.apply_chat_template(
            [{"role": "user", "content": "hi"}], chat_template_kwargs={key: False}
        )
    assert calls == []  # rejected before the template ran


@pytest.mark.parametrize("bad", [[("enable_thinking", False)], "enable_thinking", 3])
def test_template_kwargs_must_be_a_dict(tmp_path, bad):
    tok = Tokenizer(str(use_kwarg_chat_template(build_tiny_tokenizer(tmp_path))))
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        tok.apply_chat_template([{"role": "user", "content": "hi"}], chat_template_kwargs=bad)


def test_apply_chat_template_without_a_template_raises_value_error(tmp_path):
    with_template, bare = tmp_path / "with", tmp_path / "bare"
    hf = AutoTokenizer.from_pretrained(str(build_tiny_tokenizer(with_template)))
    hf.chat_template = None
    hf.save_pretrained(bare)
    no_template = Tokenizer(str(bare))
    with pytest.raises(ValueError, match="chat_template"):
        no_template.apply_chat_template([{"role": "user", "content": "hi"}])
