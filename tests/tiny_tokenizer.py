"""Tiny tokenizers built locally, so tokenizer tests need no network, weights, or HF token."""

import json
import pathlib

from tokenizers import Tokenizer as RawTokenizer
from tokenizers import decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)

KWARG_CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>"
    "{% if enable_thinking is defined and not enable_thinking %}z{% endif %}{% endif %}"
)
"""``CHAT_TEMPLATE`` plus a variable: with ``enable_thinking=False`` the generation prompt gets a
trailing ``z``, so the ids differ by exactly one id and only when the kwarg reaches the template."""


def use_kwarg_chat_template(path: pathlib.Path) -> pathlib.Path:
    """Replace the chat template of the tokenizer saved at ``path`` with ``KWARG_CHAT_TEMPLATE``."""
    (path / "chat_template.jinja").write_text(KWARG_CHAT_TEMPLATE)
    return path


BYTEFALLBACK_ID_OFFSET = 2
"""The id of byte ``b`` in the ByteFallback fixture is ``b + BYTEFALLBACK_ID_OFFSET``."""
BYTEFALLBACK_WORLD_ID = 258
"""The id of the word token ``▁world`` in the ByteFallback fixture."""


def build_tiny_tokenizer(path: pathlib.Path) -> pathlib.Path:
    """Write a byte-level BPE tokenizer to ``path`` and return ``path``.

    The vocabulary is ``<|pad|>`` (0), ``<|eos|>`` (1), the 256 byte-level symbols (2 to 257),
    and three merges: ``ca`` (258), ``caf`` (259), and ``cafÃ`` (260). Token 260 is the bytes
    ``caf\\xc3``, which ends in the middle of ``é``, so ``"café"`` encodes to ``[260, 104]``.
    """
    vocab = {"<|pad|>": 0, "<|eos|>": 1}
    for symbol in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[symbol] = len(vocab)
    for merged in ("ca", "caf", "cafÃ"):
        vocab[merged] = len(vocab)
    merges = [("c", "a"), ("ca", "f"), ("caf", "Ã")]

    raw = RawTokenizer(models.BPE(vocab=vocab, merges=merges))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        clean_up_tokenization_spaces=False,
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(path)
    return path


def build_metaspace_tokenizer() -> PreTrainedTokenizerBase:
    """Build an in-memory SentencePiece-style tokenizer over a four-word ``WordLevel`` vocabulary.

    Its Metaspace decoder drops the leading space of the first token, so ``decode([3])`` is
    ``"world"`` and ``decode([2, 3])`` is ``"hello world"``.
    """
    vocab = {"<pad>": 0, "<eos>": 1, "▁hello": 2, "▁world": 3}
    raw = RawTokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    raw.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    raw.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    return PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<pad>")


def build_cleanup_tokenizer(path: pathlib.Path) -> pathlib.Path:
    """Write the byte-level BPE tokenizer with cleanup of tokenization spaces forced on.

    transformers 4.x applied ``clean_up_tokenization_spaces`` to BPE tokenizers, and 5.x does
    so again only through ``clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output``.
    With both set in the saved config, ``decode`` turns ``"it ."`` into ``"it."`` unless the
    caller passes ``clean_up_tokenization_spaces=False``.
    """
    build_tiny_tokenizer(path)
    config_path = path / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["clean_up_tokenization_spaces"] = True
    config["clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"] = True
    config_path.write_text(json.dumps(config))
    return path


def build_bytefallback_tokenizer() -> PreTrainedTokenizerBase:
    """Build an in-memory SentencePiece-style tokenizer with ``<0xNN>`` byte-fallback tokens.

    The vocabulary is ``<pad>`` (0), ``<eos>`` (1), the 256 tokens ``<0x00>`` to ``<0xFF>``
    (2 to 257), so byte ``b`` has id ``b + 2`` (``BYTEFALLBACK_ID_OFFSET``), and the word
    ``▁world`` (258, ``BYTEFALLBACK_WORLD_ID``). The decoder is
    Replace + ByteFallback + Fuse, as in Gemma 3. ByteFallback renders a contiguous run of byte
    tokens all at once: a run that contains an invalid sequence turns every byte in it into
    U+FFFD, including bytes that decoded fine before the last one arrived.
    """
    vocab = {"<pad>": 0, "<eos>": 1}
    for byte in range(256):
        vocab[f"<0x{byte:02X}>"] = len(vocab)
    vocab["▁world"] = len(vocab)
    raw = RawTokenizer(models.BPE(vocab=vocab, merges=[], byte_fallback=True))
    raw.decoder = decoders.Sequence(
        [decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<eos>",
        pad_token="<pad>",
        clean_up_tokenization_spaces=False,
    )
