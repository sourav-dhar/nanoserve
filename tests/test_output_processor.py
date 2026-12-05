"""OutputProcessor: detokenizing, stop-string hold-back, and every finish path.

The property under test is that no part of a stop string is ever emitted and nothing is ever
taken back. Scripted tests use a ``FakeTokenizer`` that maps ids to fixed strings, so the
hold-back is tested apart from real decoding; the glyph tests use the real byte-level
tokenizer from ``tests/tiny_tokenizer.py`` (``"café"`` is ``[260, 104]``, and 260 ends in the
middle of ``é``).
"""

import random

import pytest

from nanoserve.config import SamplingParams
from nanoserve.engine.sequence import OutputProcessor, RequestOutput
from nanoserve.scheduler import Sequence
from nanoserve.tokenizer import Tokenizer
from tests.tiny_tokenizer import build_tiny_tokenizer

EOS = 900
"""The EOS id the fake tokenizer tests pass to the processor; its text is ``"X"``."""
STOP_ID = 901
"""A ``stop_token_ids`` entry in the fake tokenizer tests; its text is ``"X"``."""
REAL_EOS = 1
"""The id of ``<|eos|>`` in the tiny byte-level tokenizer."""
HALF_GLYPH = 260
"""``caf\\xc3``: ends in the middle of ``é``, so the real detokenizer holds all of it."""


class FakeDetokenizer:
    """The duck-typed ``IncrementalDetokenizer``: each id is a fixed string.

    ``hold_ids`` is the held-back mode: the text of those ids is withheld until the next
    token (or the flush), like the real detokenizer holding an incomplete glyph.
    """

    def __init__(self, table: dict[int, str], hold_ids: frozenset[int]) -> None:
        self._table = table
        self._hold_ids = hold_ids
        self._held = ""
        self.finished = False
        self.added: list[int] = []

    def add_token(self, token_id: int, finished: bool = False) -> str:
        if self.finished:
            raise RuntimeError("detokenizer already finished")
        self.added.append(token_id)
        self._held += self._table[token_id]
        if token_id in self._hold_ids and not finished:
            return ""
        out, self._held = self._held, ""
        if finished:
            self.finished = True
        return out

    def flush(self) -> str:
        if self.finished:
            return ""
        out, self._held = self._held, ""
        self.finished = True
        return out


class FakeTokenizer:
    def __init__(self, table: dict[int, str], hold_ids: frozenset[int] = frozenset()) -> None:
        self.table = {EOS: "X", STOP_ID: "X", **table}
        self.hold_ids = hold_ids
        self.detokenizers: list[FakeDetokenizer] = []

    def new_detokenizer(self, prompt_token_ids: list[int]) -> FakeDetokenizer:
        detok = FakeDetokenizer(self.table, self.hold_ids)
        self.detokenizers.append(detok)
        return detok


LETTERS = {ord(c): c for c in "abcdSTOPUXxy"}
"""One-character tokens: the id of a letter is its code point."""


def letters_tokenizer() -> FakeTokenizer:
    return FakeTokenizer(dict(LETTERS))


def ids(text: str) -> list[int]:
    return [ord(c) for c in text]


def make_seq(*, stop=(), stop_token_ids=(), max_tokens=50, ignore_eos=False) -> Sequence:
    params = SamplingParams(
        stop=list(stop),
        stop_token_ids=list(stop_token_ids),
        max_tokens=max_tokens,
        ignore_eos=ignore_eos,
    )
    return Sequence([5, 6, 7], params)


def run(
    tokenizer, seq: Sequence, tokens: list[int], eos=(EOS,), stop_after_finish=True
) -> tuple[OutputProcessor, list[RequestOutput]]:
    processor = OutputProcessor(tokenizer, eos)
    processor.register(seq)
    outputs: list[RequestOutput] = []
    for token in tokens:
        outputs.append(processor.process(seq, token))
        if outputs[-1].finished and stop_after_finish:
            break
    return processor, outputs


def emitted(outputs: list[RequestOutput]) -> str:
    return "".join(o.delta_text for o in outputs)


# --- stop strings ---


def test_stop_string_split_across_tokens():
    seq = make_seq(stop=["STOP"])
    _, outputs = run(letters_tokenizer(), seq, ids("aSTOP"))
    assert emitted(outputs) == "a"
    # After the S step the S is held back: the client never sees "aS".
    assert "".join(o.delta_text for o in outputs[:2]) == "a"
    assert [o.finished for o in outputs] == [False, False, False, False, True]
    assert outputs[-1].finish_reason == "stop"
    assert seq.finish_reason == "stop"


def test_stop_string_inside_one_multichar_token():
    tokenizer = FakeTokenizer({1: "a", 2: "xSTOPy"})
    _, outputs = run(tokenizer, make_seq(stop=["STOP"]), [1, 2])
    assert emitted(outputs) == "ax"
    assert outputs[-1].finished
    assert outputs[-1].finish_reason == "stop"


def test_stop_string_at_start_of_output():
    tokenizer = FakeTokenizer({1: "STOP", 2: "a"})
    _, outputs = run(tokenizer, make_seq(stop=["STOP"]), [1, 2])
    assert emitted(outputs) == ""
    assert len(outputs) == 1
    assert outputs[0].finished
    assert outputs[0].finish_reason == "stop"


def test_stop_cuts_before_the_match_not_after():
    tokenizer = FakeTokenizer({1: "hello ", 2: "wor", 3: "ld.END trailing"})
    _, outputs = run(tokenizer, make_seq(stop=["END"]), [1, 2, 3])
    assert emitted(outputs) == "hello world."


def test_near_miss_is_released():
    seq = make_seq(stop=["STOP"])
    _, outputs = run(letters_tokenizer(), seq, ids("STX"))
    assert [o.delta_text for o in outputs] == ["", "", "STX"]
    assert not any(o.finished for o in outputs)


@pytest.mark.parametrize("finish", ["eos", "stop_token_id", "length"])
def test_held_text_released_on_every_finish_path(finish):
    # "ST" is a prefix of the stop string, so it is held until the sequence ends.
    seq = make_seq(
        stop=["STOP"],
        stop_token_ids=[STOP_ID] if finish == "stop_token_id" else [],
        max_tokens=4 if finish == "length" else 50,
    )
    last = {"eos": EOS, "stop_token_id": STOP_ID, "length": ord("U")}[finish]
    _, outputs = run(letters_tokenizer(), seq, ids("aST") + [last])
    assert [o.delta_text for o in outputs[:3]] == ["a", "", ""]
    # A finishing EOS or stop id is not decoded, so its "X" never appears; U is a normal token.
    assert emitted(outputs) == ("aSTU" if finish == "length" else "aST")
    assert outputs[-1].finished
    assert outputs[-1].finish_reason == ("length" if finish == "length" else "stop")


def test_stop_token_text_is_not_emitted():
    tokenizer = letters_tokenizer()
    seq = make_seq(stop_token_ids=[STOP_ID])
    _, outputs = run(tokenizer, seq, ids("ab") + [STOP_ID])
    assert emitted(outputs) == "ab"
    # The finishing token is never decoded, only flushed.
    assert tokenizer.detokenizers[0].added == ids("ab")
    assert outputs[-1].token_id == STOP_ID


def test_ignore_eos_decodes_the_eos_token():
    tokenizer = letters_tokenizer()
    seq = make_seq(ignore_eos=True, max_tokens=3)
    _, outputs = run(tokenizer, seq, [ord("a"), EOS, ord("b")])
    assert emitted(outputs) == "aXb"
    assert outputs[-1].finish_reason == "length"


def test_flush_releases_text_the_detokenizer_held_on_a_token_level_stop():
    # The fake holds "b" like a half glyph; the EOS step must still emit it.
    tokenizer = FakeTokenizer({1: "a", 2: "b"}, hold_ids=frozenset({2}))
    _, outputs = run(tokenizer, make_seq(), [1, 2, EOS])
    assert [o.delta_text for o in outputs] == ["a", "", "b"]


def test_detokenizer_hold_is_searched_after_flush(tmp_path):
    # Real detokenizer: 260 gives '' and the flush after EOS gives 'caf�'. The stop
    # string "ca" sits inside text the detokenizer was still holding.
    tokenizer = Tokenizer(str(build_tiny_tokenizer(tmp_path)))
    seq = make_seq(stop=["ca"])
    _, outputs = run(tokenizer, seq, [HALF_GLYPH, REAL_EOS], eos=(REAL_EOS,))
    assert outputs[0].delta_text == ""
    assert emitted(outputs) == ""
    assert outputs[-1].finished
    assert outputs[-1].finish_reason == "stop"


def test_stop_string_completing_on_the_last_token_beats_length():
    seq = make_seq(stop=["ST"], max_tokens=3)
    _, outputs = run(letters_tokenizer(), seq, ids("aST"))
    assert emitted(outputs) == "a"
    assert outputs[-1].finished
    assert outputs[-1].finish_reason == "stop"
    assert seq.finish_reason == "stop"


@pytest.mark.parametrize("stops", [["abcd", "bc"], ["bc", "abcd"]])
def test_leftmost_start_wins_within_one_token(stops):
    # "abcd" starts at 0 and "bc" at 1: the leftmost start wins whatever the listing order.
    tokenizer = FakeTokenizer({1: "a", 2: "bcd"})
    _, outputs = run(tokenizer, make_seq(stop=stops), [1, 2])
    assert outputs[0].delta_text == ""  # the "a" is held: it starts "abcd"
    assert emitted(outputs) == ""
    assert outputs[-1].finish_reason == "stop"


@pytest.mark.parametrize("stops", [["abcd", "bc"], ["bc", "abcd"]])
def test_one_char_at_a_time_stream_stops_at_the_first_completed_match(stops):
    # Here "bc" completes first (at the c), before "abcd" can: the output is "a".
    _, outputs = run(letters_tokenizer(), make_seq(stop=stops), ids("abcd"))
    assert emitted(outputs) == "a"
    assert len(outputs) == 3


def test_overlapping_stops_longest_prefix_held():
    stops = ["abc", "bcx"]
    _, outputs = run(letters_tokenizer(), make_seq(stop=stops), ids("ab"))
    assert emitted(outputs) == ""  # "ab" is held: it starts "abc" (longer than "b" for "bcx")
    _, outputs = run(letters_tokenizer(), make_seq(stop=stops), ids("abd"))
    assert [o.delta_text for o in outputs] == ["", "", "abd"]
    _, outputs = run(letters_tokenizer(), make_seq(stop=stops), ids("abc"))
    assert emitted(outputs) == ""
    assert outputs[-1].finish_reason == "stop"


def test_hold_back_only_the_matching_tail():
    # "aS" ends with a prefix "S" of STOP: only that tail is held, "a" goes out at once.
    _, outputs = run(letters_tokenizer(), make_seq(stop=["STOP"]), ids("aS"))
    assert [o.delta_text for o in outputs] == ["a", ""]


def test_stop_string_across_a_glyph_boundary(tmp_path):
    tokenizer = Tokenizer(str(build_tiny_tokenizer(tmp_path)))
    assert tokenizer.encode("café") == [HALF_GLYPH, 104]
    _, outputs = run(tokenizer, make_seq(stop=["é"]), [HALF_GLYPH, 104], eos=(REAL_EOS,))
    assert outputs[0].delta_text == ""  # the glyph is incomplete
    assert emitted(outputs) == "caf"
    assert outputs[-1].finish_reason == "stop"
    # Without the stop string the same tokens decode to the whole word.
    _, outputs = run(tokenizer, make_seq(), [HALF_GLYPH, 104], eos=(REAL_EOS,))
    assert emitted(outputs) == "café"


# --- the detokenizer is flushed on every finish path ---


class RecordingTokenizer:
    """Wraps the real tokenizer and keeps the detokenizers it hands out."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self.detokenizers: list = []

    def new_detokenizer(self, prompt_token_ids: list[int]):
        detok = self._tokenizer.new_detokenizer(prompt_token_ids)
        self.detokenizers.append(detok)
        return detok


@pytest.mark.parametrize("finish", ["eos", "stop_token_id", "length", "stop_string"])
def test_detokenizer_flushed_on_every_finish_path(tmp_path, finish):
    real = Tokenizer(str(build_tiny_tokenizer(tmp_path)))
    x = real.encode("x")[0]
    tokenizer = RecordingTokenizer(real)
    seq = make_seq(
        stop=["x"] if finish == "stop_string" else [],
        stop_token_ids=[x] if finish == "stop_token_id" else [],
        max_tokens=2 if finish == "length" else 50,
    )
    finishing = {"eos": REAL_EOS, "stop_token_id": x, "length": 104, "stop_string": x}[finish]
    _, outputs = run(tokenizer, seq, [104, finishing], eos=(REAL_EOS,))
    assert outputs[-1].finished
    assert tokenizer.detokenizers[0].finished


def test_half_glyph_held_by_the_detokenizer_is_emitted_not_lost(tmp_path):
    tokenizer = Tokenizer(str(build_tiny_tokenizer(tmp_path)))
    _, outputs = run(tokenizer, make_seq(), [HALF_GLYPH, REAL_EOS], eos=(REAL_EOS,))
    assert outputs[0].delta_text == ""
    assert emitted(outputs) == "caf�"
    assert outputs[-1].finish_reason == "stop"
    # And on the length path.
    _, outputs = run(tokenizer, make_seq(max_tokens=1), [HALF_GLYPH], eos=(REAL_EOS,))
    assert emitted(outputs) == "caf�"
    assert outputs[-1].finish_reason == "length"


# --- RequestOutput fields and timing ---


def test_request_output_fields_and_timing():
    seq = make_seq(stop=["ST"], max_tokens=10)
    _, outputs = run(letters_tokenizer(), seq, ids("aST"))
    first, held, last = outputs
    assert (first.request_id, first.seq_id) == (seq.request_id, seq.seq_id)
    assert [o.token_id for o in outputs] == ids("aST")
    assert [o.num_output_tokens for o in outputs] == [1, 2, 3]
    assert [o.finished for o in outputs] == [False, False, True]
    assert (first.finish_reason, held.finish_reason, last.finish_reason) == (None, None, "stop")
    assert seq.output_token_ids == ids("aST")
    # Timing is recorded per token, and the finish only on the last.
    assert seq.timing.num_output_tokens == 3
    assert seq.timing.finish is not None
    seq2 = make_seq(stop=["ST"])
    run(letters_tokenizer(), seq2, ids("a"))
    assert seq2.timing.num_output_tokens == 1
    assert seq2.timing.finish is None


# --- registration and cleanup ---


def test_process_requires_register():
    processor = OutputProcessor(letters_tokenizer(), (EOS,))
    seq = make_seq()
    with pytest.raises(KeyError, match=seq.request_id):
        processor.process(seq, ord("a"))
    assert seq.output_token_ids == []  # nothing was changed


def test_register_twice_raises():
    processor = OutputProcessor(letters_tokenizer(), (EOS,))
    seq = make_seq()
    processor.register(seq)
    with pytest.raises(ValueError, match="already registered"):
        processor.register(seq)
    assert processor.num_registered == 1


@pytest.mark.parametrize("bad", [[], (), set()])
def test_empty_eos_raises(bad):
    with pytest.raises(ValueError, match="eos"):
        OutputProcessor(letters_tokenizer(), bad)


@pytest.mark.parametrize("bad", ["13", b"13", [True], [1.5], None, 13])
def test_bad_eos_raises(bad):
    with pytest.raises(ValueError, match="eos"):
        OutputProcessor(letters_tokenizer(), bad)


def test_cleanup_idempotent_and_fail_output():
    tokenizer = letters_tokenizer()
    processor = OutputProcessor(tokenizer, (EOS,))
    seq = make_seq(stop=["STOP"])
    processor.register(seq)
    assert processor.num_registered == 1
    processor.process(seq, ord("a"))
    processor.process(seq, ord("S"))  # "S" is held back
    out = processor.fail(seq)
    assert out == RequestOutput(
        request_id=seq.request_id,
        seq_id=seq.seq_id,
        token_id=None,
        delta_text="",
        finished=True,
        finish_reason="error",
        num_output_tokens=2,
    )
    assert seq.timing.finish is not None
    assert processor.num_registered == 0
    processor.cleanup(seq)
    processor.cleanup(seq)
    assert processor.num_registered == 0
    with pytest.raises(KeyError):
        processor.process(seq, ord("a"))

    other = make_seq()
    processor.register(other)
    processor.cleanup(other)
    processor.cleanup(other)
    assert processor.num_registered == 0
    processor.register(other)  # a cleaned-up sequence can register again
    assert processor.num_registered == 1


def test_state_is_per_sequence():
    tokenizer = letters_tokenizer()
    processor = OutputProcessor(tokenizer, (EOS,))
    first, second = make_seq(stop=["STOP"]), make_seq(stop=["STOP"])
    processor.register(first)
    processor.register(second)
    processor.process(first, ord("S"))  # held for first only
    out = processor.process(second, ord("a"))
    assert out.delta_text == "a"
    out = processor.process(first, ord("a"))
    assert out.delta_text == "Sa"


# --- fuzz against a separate quadratic oracle ---


def oracle(table: dict[int, str], stops: list[str], tokens: list[int]) -> str:
    """The text a client should see: cut at the leftmost match of the first completing token.

    After each token, look over the whole accumulated text for matches that end after the
    previous accumulated length; the leftmost start cuts the text. No hold-back, no state.
    """
    text = ""
    for token in tokens:
        previous = len(text)
        text += table[token]
        starts = [
            start
            for stop in stops
            for start in range(len(text))
            if text.startswith(stop, start) and start + len(stop) > previous
        ]
        if starts:
            return text[: min(starts)]
    return text


@pytest.mark.parametrize("case", range(60))
def test_stop_string_fuzz(case):
    rng = random.Random(case)
    num_ids = rng.randint(2, 6)
    table = {
        token: "".join(rng.choice("abc") for _ in range(rng.randint(0, 3)))
        for token in range(num_ids)
    }
    stops = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 4))) for _ in range(3)]
    stops = stops[: rng.randint(1, 3)]
    tokens = [rng.randrange(num_ids) for _ in range(30)]

    seq = make_seq(stop=stops, max_tokens=30)
    tokenizer = FakeTokenizer(table)
    _, outputs = run(tokenizer, seq, tokens)
    final = emitted(outputs)
    assert final == oracle(table, stops, tokens)
    assert outputs[-1].finished
    # Nothing is ever taken back: every cumulative emission is a prefix of the final one.
    cumulative = ""
    for output in outputs:
        cumulative += output.delta_text
        assert final.startswith(cumulative)
    # And no stop string is ever visible in what was emitted.
    assert not any(stop in final for stop in stops)


def chunk_oracle(
    table: dict[int, str],
    hold_ids: frozenset[int],
    stops: list[str],
    tokens: list[int],
    max_tokens: int,
    stop_ids: frozenset[int],
) -> tuple[str, str]:
    """``(text, finish_reason)`` by re-simulating what the detokenizer releases, token by token.

    A token that is an EOS or ``stop_token_ids`` id is never decoded and only flushes. A held-back
    id releases nothing until the next token, the end of the request, or a stop id. After every
    release, the stop strings are searched over the whole text so far for matches that end inside
    the new chunk; the leftmost start cuts the text.
    """
    text = ""
    buffer = ""
    for i, token in enumerate(tokens):
        is_stop_id = token in stop_ids
        last = i + 1 == max_tokens
        if not is_stop_id:
            buffer += table[token]
        if is_stop_id or token not in hold_ids or last:
            chunk, buffer = buffer, ""
        else:
            chunk = ""
        previous = len(text)
        text += chunk
        starts = [
            start
            for stop in stops
            for start in range(len(text))
            if text.startswith(stop, start) and start + len(stop) > previous
        ]
        if starts:
            return text[: min(starts)], "stop"
        if is_stop_id:
            return text, "stop"
        if last:
            return text, "length"
    raise AssertionError("every case ends at max_tokens at the latest")


@pytest.mark.parametrize("case", range(150))
def test_stop_string_fuzz_with_stop_ids_and_held_chunks(case):
    rng = random.Random(10_000 + case)
    num_ids = rng.randint(2, 6)
    table = {
        token: "".join(rng.choice("ab") for _ in range(rng.randint(0, 3)))
        for token in range(num_ids)
    }
    stops = list(
        {
            "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
            for _ in range(rng.randint(1, 3))
        }
    )
    length = rng.randint(1, 20)
    tokens = [rng.randrange(num_ids) for _ in range(length)]
    # EOS and stop_token_ids ids land at sampled positions, in about half of the cases each.
    if rng.random() < 0.5:
        tokens[rng.randrange(length)] = EOS
    if rng.random() < 0.5:
        tokens[rng.randrange(length)] = STOP_ID
    hold_ids = frozenset(token for token in range(num_ids) if rng.random() < 0.4)
    max_tokens = rng.randint(1, length)

    tokenizer = FakeTokenizer(table, hold_ids=hold_ids)
    seq = make_seq(stop=stops, stop_token_ids=[STOP_ID], max_tokens=max_tokens)
    _, outputs = run(tokenizer, seq, tokens)
    final = emitted(outputs)
    expected, reason = chunk_oracle(
        tokenizer.table, hold_ids, stops, tokens, max_tokens, frozenset({EOS, STOP_ID})
    )
    assert final == expected
    assert outputs[-1].finished and outputs[-1].finish_reason == reason
    assert tokenizer.detokenizers[0].finished  # always flushed at the end
    cumulative = ""
    for output in outputs:
        cumulative += output.delta_text
        assert final.startswith(cumulative)
    assert not any(stop in final for stop in stops)
