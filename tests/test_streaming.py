"""Incremental detokenization must equal a single full decode of the whole output.

Streaming decodes token by token; the concatenation of those deltas must be byte-for-byte
the same string a single decode of all the tokens would produce, even when a multi-byte
glyph spans several tokens. We use a fake byte-level tokenizer, plus the tiny HF byte-level
and Metaspace tokenizers built offline in tests/tiny_tokenizer.py (no download), so the
expected answer is unambiguous. The review-focus tests check that a stream
which finishes while text is held back still delivers that text.
"""

import pytest

from nanoserve.tokenizer import IncrementalDetokenizer, Tokenizer
from tests.tiny_tokenizer import build_metaspace_tokenizer, build_tiny_tokenizer


class _FakeByteTokenizer:
    """Each token id maps to one UTF-8 byte; decode joins and utf-8-decodes them."""

    def __init__(self, id_to_byte: dict[int, int]) -> None:
        self.id_to_byte = id_to_byte

    def decode(self, ids, skip_special_tokens=True, **kwargs) -> str:
        return bytes(self.id_to_byte[i] for i in ids).decode("utf-8", errors="replace")


def _fake(byte_seq: list[int]) -> "_FakeByteTokenizer":  # token id i -> byte_seq[i]
    return _FakeByteTokenizer(dict(enumerate(byte_seq)))


def _stream(detok: IncrementalDetokenizer, ids: list[int]) -> str:
    """Feed ids in order; the last one finishes the stream."""
    return "".join(detok.add_token(t, finished=(n == len(ids) - 1)) for n, t in enumerate(ids))


@pytest.fixture
def tiny(tmp_path) -> Tokenizer:
    return Tokenizer(str(build_tiny_tokenizer(tmp_path)))


def _roundtrip(byte_seq: list[int]) -> tuple[str, str]:
    detok = IncrementalDetokenizer(_fake(byte_seq), prompt_token_ids=[])
    streamed = _stream(detok, list(range(len(byte_seq))))
    full = bytes(byte_seq).decode("utf-8", errors="replace")
    return streamed, full


def test_ascii_stream_equals_full_decode():
    text = "hello world, fast inference"
    streamed, full = _roundtrip([ord(c) for c in text])
    assert streamed == full == text


def test_multibyte_glyph_is_held_until_complete():
    # 'A' + '€' (0xE2 0x82 0xAC across three tokens) + 'B'.
    streamed, full = _roundtrip([ord("A"), 0xE2, 0x82, 0xAC, ord("B")])
    assert streamed == full == "A€B"


def test_long_output_beyond_any_window():
    # A long ASCII run: the offset scheme must stay correct past any fixed window size.
    text = "the quick brown fox " * 20
    streamed, full = _roundtrip([ord(c) for c in text])
    assert streamed == full


def test_multibyte_deltas_hold_then_release():
    detok = IncrementalDetokenizer(_fake([0x41, 0xE2, 0x82, 0xAC, 0x42]), prompt_token_ids=[])
    assert [detok.add_token(i) for i in range(5)] == ["A", "", "", "€", "B"]


def test_flush_on_finish_returns_held_back_text():
    # 'A', then two of the three bytes of '€': the stream ends mid-glyph (a max_tokens cut).
    detok = IncrementalDetokenizer(_fake([0x41, 0xE2, 0x82]), prompt_token_ids=[])
    assert [detok.add_token(i) for i in range(3)] == ["A", "", ""]
    assert detok.flush() == "�"
    assert detok.flush() == ""
    assert detok.finished is True


def test_finished_flag_flushes_in_the_same_call(tiny):
    caf_partial, _ = tiny.encode("café", add_special_tokens=False)  # 'caf' + half of 'é'
    assert tiny.new_detokenizer([]).add_token(caf_partial) == ""
    done = tiny.new_detokenizer([])
    assert done.add_token(caf_partial, finished=True) == "caf�" == tiny.decode([caf_partial])


def test_add_token_after_finish_raises():
    detok = IncrementalDetokenizer(_fake([0x41, 0x42]), prompt_token_ids=[])
    detok.add_token(0, finished=True)
    with pytest.raises(RuntimeError, match="already finished"):
        detok.add_token(1)


def test_hf_stream_equals_one_shot_decode(tiny):
    prompt = tiny.apply_chat_template([{"role": "user", "content": "hi"}])
    out = tiny.encode("A€B café, naïve", add_special_tokens=False) + [tiny.eos_token_id]
    assert _stream(tiny.new_detokenizer(prompt), out) == tiny.decode(out) == "A€B café, naïve"


def test_first_output_token_keeps_its_leading_space():
    hf = build_metaspace_tokenizer()
    detok = IncrementalDetokenizer(hf, prompt_token_ids=[2])  # prompt "hello"
    assert _stream(detok, [3]) == " world"  # the reference emitted "world"
    assert hf.decode([2, 3])[len(hf.decode([2])) :] == " world"


def test_four_byte_glyph_cut_off_inside_it_flushes_a_replacement_char(tiny):
    # 'a' + U+1F600 is five byte-level tokens; stop after three bytes of the emoji.
    ids = tiny.encode("a\N{GRINNING FACE}", add_special_tokens=False)
    assert len(ids) == 5
    cut = ids[:4]
    detok = tiny.new_detokenizer([])
    deltas = [detok.add_token(t, finished=(n == len(cut) - 1)) for n, t in enumerate(cut)]
    assert deltas == ["a", "", "", "\N{REPLACEMENT CHARACTER}"]
    assert detok.finished is True
    assert "".join(deltas) == tiny.decode(cut) == "a\N{REPLACEMENT CHARACTER}"


def test_four_byte_glyph_streamed_one_byte_per_token_completes(tiny):
    ids = tiny.encode("a\N{GRINNING FACE}", add_special_tokens=False)
    detok = tiny.new_detokenizer([])
    deltas = [detok.add_token(t) for t in ids]
    assert deltas == ["a", "", "", "", "\N{GRINNING FACE}"]


def test_add_token_after_explicit_flush_raises():
    detok = IncrementalDetokenizer(_fake([0x41, 0x42]), prompt_token_ids=[])
    detok.add_token(0)
    assert detok.flush() == ""
    assert detok.finished is True
    with pytest.raises(RuntimeError, match="already finished"):
        detok.add_token(1)
