"""Tiny tokenizers built locally, so tokenizer tests need no network, weights, or HF token."""

import pathlib

from tokenizers import Tokenizer as RawTokenizer
from tokenizers import decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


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
