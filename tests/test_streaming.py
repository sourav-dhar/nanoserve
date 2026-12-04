"""Incremental detokenization must equal a single full decode of the whole output.

Streaming decodes token by token. For a byte-level BPE decoder the concatenation of those
deltas must be byte-for-byte the same string a single decode of all the tokens would produce,
even when a multi-byte glyph spans several tokens. The ByteFallback tests pin the documented
exceptions, where a re-rendered byte run makes the two strings differ. We use a fake byte-level tokenizer, plus the tiny HF byte-level,
Metaspace, and ByteFallback tokenizers built offline in tests/tiny_tokenizer.py (no
download), so the expected answer is unambiguous. Further tests check that a stream which
finishes while text is held back (EOS, an explicit flush, an empty stream, an invalid byte
sequence) still delivers that text, that a seeded random fuzz matches the one-shot decode,
and that a decoder which re-renders a byte run (ByteFallback) loses no valid text.
"""

import random

import pytest

from nanoserve.tokenizer import IncrementalDetokenizer, Tokenizer
from tests.tiny_tokenizer import (
    BYTEFALLBACK_ID_OFFSET,
    BYTEFALLBACK_WORLD_ID,
    build_bytefallback_tokenizer,
    build_cleanup_tokenizer,
    build_metaspace_tokenizer,
    build_tiny_tokenizer,
)

REPLACEMENT = "\N{REPLACEMENT CHARACTER}"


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


def _without_replacement(text: str) -> str:
    return text.replace(REPLACEMENT, "")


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


def test_empty_stream_flushes_to_nothing(tiny):
    detok = tiny.new_detokenizer([])
    assert detok.flush() == ""
    assert detok.finished is True


def test_eos_after_held_text_flushes_the_held_text(tiny):
    caf_partial, _ = tiny.encode("café", add_special_tokens=False)
    detok = tiny.new_detokenizer([])
    deltas = [detok.add_token(caf_partial), detok.add_token(tiny.eos_token_id, finished=True)]
    assert deltas == ["", "caf" + REPLACEMENT]
    assert "".join(deltas) == tiny.decode([caf_partial, tiny.eos_token_id])


@pytest.mark.parametrize(
    "byte_seq",
    [
        [0xFF, 0x41],  # a byte that never starts a glyph, then ASCII
        [0x80, 0x80, 0x41],  # lone continuation bytes
        [0x41, 0xE2, 0x82, 0x41],  # a 3-byte glyph cut by ASCII
        [0xC3, 0xC3, 0xA9],  # a lead byte followed by a complete glyph
        [0xF0, 0x9F, 0x98],  # a truncated 4-byte glyph at the end
    ],
)
def test_invalid_byte_sequences_match_the_one_shot_decode(byte_seq):
    streamed, full = _roundtrip(byte_seq)
    assert streamed == full
    assert REPLACEMENT in streamed


def test_random_streams_match_the_one_shot_decode(tiny):
    # Ids 0 and 1 are special tokens (skipped); 2 to 260 are bytes and merges, so random
    # streams hold back text, cut glyphs, and finish mid-glyph.
    rng = random.Random(1234)
    for n in range(300):
        out = [rng.randrange(0, 261) for _ in range(rng.randrange(1, 13))]
        detok = tiny.new_detokenizer([])
        if n % 2:
            streamed = _stream(detok, out)  # finished=True on the last token
        else:
            streamed = "".join(detok.add_token(t) for t in out) + detok.flush()
        assert detok.finished is True
        assert streamed == tiny.decode(out), out


def test_bytefallback_run_that_turns_invalid_can_add_replacement_chars():
    # A ByteFallback decoder re-renders a byte run when a later byte makes it invalid, so the
    # stream repeats the already-emitted emoji bytes as U+FFFD and the whole string differs
    # from the one-shot decode (5 U+FFFD plus the emoji against 6 U+FFFD). Nothing is repeated
    # as text or lost.
    hf = build_bytefallback_tokenizer()
    offset = BYTEFALLBACK_ID_OFFSET
    # U+1F600 (F0 9F 98 80), then the first two bytes of another 4-byte glyph, cut by the end.
    ids = [b + offset for b in (0xF0, 0x9F, 0x98, 0x80, 0xF0, 0x9F)]
    detok = IncrementalDetokenizer(hf, prompt_token_ids=[])
    deltas = [detok.add_token(t, finished=(n == len(ids) - 1)) for n, t in enumerate(ids)]
    assert deltas == ["", "", "", "\N{GRINNING FACE}", "", REPLACEMENT * 5]
    assert hf.decode(ids) == REPLACEMENT * 6  # the one-shot decode renders the whole run as invalid


def test_bytefallback_one_shot_decode_can_lose_text_the_stream_keeps():
    # Every ASCII byte here is itself a byte token, so it joins the byte run. One invalid
    # sequence turns the whole run, 'A' included, into U+FFFD in the one-shot decode, while
    # the stream has already emitted 'A' and U+1F600 and so keeps them.
    hf = build_bytefallback_tokenizer()
    ids = [b + BYTEFALLBACK_ID_OFFSET for b in b"A\xf0\x9f\x98\x80\xf0\x9fBC"]
    detok = IncrementalDetokenizer(hf, prompt_token_ids=[])
    deltas = [detok.add_token(t, finished=(n == len(ids) - 1)) for n, t in enumerate(ids)]
    assert deltas == ["A", "", "", "", "\N{GRINNING FACE}", "", "", "", REPLACEMENT * 7]
    assert hf.decode(ids) == REPLACEMENT * 9


def test_bytefallback_stream_keeps_the_text_after_an_invalid_run():
    # U+1F600, a lead byte, then a word token: the one-shot decode turns the byte run into
    # U+FFFD but keeps " world", and every non-U+FFFD character of it is in the stream, in order.
    hf = build_bytefallback_tokenizer()
    ids = [b + BYTEFALLBACK_ID_OFFSET for b in (0xF0, 0x9F, 0x98, 0x80, 0xF0)]
    ids.append(BYTEFALLBACK_WORLD_ID)
    detok = IncrementalDetokenizer(hf, prompt_token_ids=[])
    deltas = [detok.add_token(t, finished=(n == len(ids) - 1)) for n, t in enumerate(ids)]
    assert deltas == ["", "", "", "\N{GRINNING FACE}", "", REPLACEMENT * 4 + " world"]
    assert hf.decode(ids) == REPLACEMENT * 5 + " world"
    kept = iter(_without_replacement("".join(deltas)))
    assert all(ch in kept for ch in _without_replacement(hf.decode(ids)))  # in-order subsequence


def test_bytefallback_valid_byte_runs_match_the_one_shot_decode():
    hf = build_bytefallback_tokenizer()
    ids = [b + BYTEFALLBACK_ID_OFFSET for b in "A€B\N{GRINNING FACE}".encode()]
    detok = IncrementalDetokenizer(hf, prompt_token_ids=[])
    assert _stream(detok, ids) == hf.decode(ids) == "A€B\N{GRINNING FACE}"


def test_streaming_does_not_clean_up_spaces_before_punctuation(tmp_path):
    # With cleanup forced on in the saved config, a decode that does not pass
    # clean_up_tokenization_spaces=False drops the space in "it ." and the length-based slice
    # then shifts and loses the next character.
    cleanup = Tokenizer(str(build_cleanup_tokenizer(tmp_path)))
    text = "say it . ok"
    ids = cleanup.encode(text, add_special_tokens=False)
    assert cleanup.hf.decode(ids) == "say it. ok"  # premise: cleanup is on by default here
    assert cleanup.decode(ids) == text
    assert _stream(cleanup.new_detokenizer([]), ids) == text


def test_zero_prompt_context_seeds_nothing(monkeypatch):
    # ids[-0:] is the whole list, so a constant of 0 must be guarded to seed no prompt ids.
    monkeypatch.setattr("nanoserve.tokenizer.PROMPT_CONTEXT_TOKENS", 0)
    hf = build_metaspace_tokenizer()
    assert _stream(IncrementalDetokenizer(hf, prompt_token_ids=[2]), [3]) == "world"
