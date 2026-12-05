"""The tokenizer surface: text to token ids, the chat template, and token ids back to text.

We wrap Hugging Face's fast tokenizer rather than reimplement byte-pair encoding. A streaming
engine needs one more piece on top of it, an incremental detokenizer, because a BPE token
boundary is not a character boundary. Decoding a single token id in isolation can produce a
replacement character in the middle of a multi-byte glyph, so the engine must hold back text
until the glyph is complete.

This module imports ``transformers`` only and does no device work.
"""

from __future__ import annotations

from transformers import AutoTokenizer, PreTrainedTokenizerBase

PROMPT_CONTEXT_TOKENS = 5
"""How many trailing prompt token ids seed the detokenizer's decode window."""

RESERVED_TEMPLATE_KWARGS = frozenset(
    {
        "self",
        "messages",
        "conversation",
        "tools",
        "documents",
        "chat_template",
        "add_generation_prompt",
        "continue_final_message",
        "tokenize",
        "sanitize_control_tokens",
        "padding",
        "truncation",
        "max_length",
        "return_tensors",
        "return_dict",
        "return_assistant_tokens_mask",
        "tokenizer_kwargs",
    }
)
"""Keys ``chat_template_kwargs`` may not carry: ``messages`` plus every named parameter of
``PreTrainedTokenizerBase.apply_chat_template``, ``self`` included (a test compares this set with its signature).
They either change the shape of the result (tensors, padding, truncation), replace the model's
template, or are set by this wrapper; only template variables such as ``enable_thinking`` pass."""


class Tokenizer:
    """A thin wrapper over a Hugging Face fast tokenizer.

    ``encode`` and ``apply_chat_template`` cover input and ``decode`` covers output. The chat
    template is the model's own (Qwen3 and Gemma 3 ship different ones), read from the
    model's tokenizer files.

    Attributes:
        hf: The underlying Hugging Face tokenizer.
        eos_token_id: The single EOS id the tokenizer reports, or None. Stopping on the full
            set of EOS ids is the model config's job, not this class's.
        pad_token_id: The tokenizer's pad id, or the EOS id only when the tokenizer has no pad
            id. A pad id of 0 is a real id and is kept.
    """

    def __init__(self, model_id_or_path: str, trust_remote_code: bool = False) -> None:
        # transformers 5 returns a TokenizersBackend here, so we type it by its base class.
        self.hf: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_id_or_path, trust_remote_code=trust_remote_code
        )
        self.eos_token_id: int | None = self.hf.eos_token_id
        pad_token_id = self.hf.pad_token_id
        self.pad_token_id: int | None = self.eos_token_id if pad_token_id is None else pad_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Encode ``text`` to token ids."""
        return self.hf.encode(text, add_special_tokens=add_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        chat_template_kwargs: dict[str, object] | None = None,
    ) -> list[int]:
        """Render a chat message list to token ids using the model's own template.

        Args:
            messages: The chat, as role/content dicts.
            add_generation_prompt: Whether to end with the assistant's turn opener.
            chat_template_kwargs: Extra variables for the template, for example
                ``{"enable_thinking": False}`` on Qwen3. ``None`` and ``{}`` add nothing.

        Raises:
            ValueError: If ``chat_template_kwargs`` is not a dict or None, has a non-string key, or
                names a reserved key (``RESERVED_TEMPLATE_KWARGS``); all are checked before the
                template runs. Also if the tokenizer has no chat template (transformers' error),
                and if the template call raises ``TypeError`` while client kwargs were passed
                (the template did not accept them; without client kwargs the ``TypeError`` is a
                bug and propagates). A server should turn each into a client error, not a 500.
        """
        extra = self.check_template_kwargs(chat_template_kwargs)
        # return_dict=False keeps the plain list of ids; transformers 5 otherwise returns a
        # BatchEncoding.
        try:
            ids = self.hf.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                return_dict=False,
                **extra,
            )
        except TypeError as error:
            if not extra:
                raise  # nothing from the client was passed, so this is a bug, not bad input
            raise ValueError(
                f"the chat template call did not accept chat_template_kwargs: {error}"
            ) from error
        # Defence in depth: whatever the template call returned must be a plain list of ids,
        # since the engine takes it as prompt_token_ids.
        if not isinstance(ids, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in ids
        ):
            raise ValueError(
                f"the chat template did not produce a list of token ids (got {type(ids).__name__})"
            )
        return ids

    @staticmethod
    def check_template_kwargs(chat_template_kwargs: object) -> dict[str, object]:
        """Validate ``chat_template_kwargs`` and return it as a dict (empty for None).

        Raises:
            ValueError: If it is neither None nor a dict, has a non-string key, or
            holds a reserved key.
        """
        if chat_template_kwargs is None:
            return {}
        if not isinstance(chat_template_kwargs, dict):
            # One error type for every bad value, so a server maps all of them to one client error.
            raise ValueError(  # noqa: TRY004
                f"chat_template_kwargs must be a dict or None, got "
                f"{type(chat_template_kwargs).__name__}"
            )
        bad_keys = [key for key in chat_template_kwargs if not isinstance(key, str)]
        if bad_keys:
            raise ValueError(
                f"chat_template_kwargs keys must be strings, got {type(bad_keys[0]).__name__}"
            )
        reserved = sorted(RESERVED_TEMPLATE_KWARGS.intersection(chat_template_kwargs))
        if reserved:
            raise ValueError(
                f"chat_template_kwargs may not set {', '.join(reserved)}; "
                "those are fixed by the server or change the shape of the result"
            )
        return chat_template_kwargs

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token ids to text, leaving the text's spacing exactly as the tokens give it."""
        return self.hf.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def new_detokenizer(self, prompt_token_ids: list[int]) -> IncrementalDetokenizer:
        """Start a streaming detokenizer for one sequence whose prompt is ``prompt_token_ids``."""
        return IncrementalDetokenizer(self.hf, prompt_token_ids)


class IncrementalDetokenizer:
    """Turn generated token ids into text one token at a time, without splitting a glyph.

    A BPE token boundary is not a character boundary, so decoding the newest token alone can
    yield a replacement character (U+FFFD) in the middle of a multi-byte glyph. We keep the
    ids in one list and two offsets into it that only move forward. ``read`` marks the end of
    the text already emitted, and ``prefix`` sits behind it. On each new token we decode
    ``ids[prefix:read]`` and ``ids[prefix:]``; the extra characters in the second string are the
    newly stable text. Decoding from a little further back lets a merge or a glyph that spans a
    token boundary resolve correctly. If the longer decode still ends in U+FFFD, a glyph is
    incomplete, so we emit nothing and hold the text back until a later token completes it.

    The list starts with the last ``PROMPT_CONTEXT_TOKENS`` prompt ids. Some decoders drop the
    leading space of the first token they see (SentencePiece-style tokenizers do this), so
    without the prompt tail the first output word would lose its space. With the tail in the
    window, the space is part of the prefix and the delta keeps it.

    Text held back mid-stream is released by the next ``add_token`` that completes the glyph.
    Text still held back when the sequence ends reaches the client through the finishing call:
    ``add_token`` with ``finished=True``, or ``flush``. A sequence that ends by EOS, a stop
    token id, or ``max_tokens`` may end with text held back, for example after the first byte
    of a multi-byte glyph. Without the flush, that text would be lost. Every decode passes
    ``clean_up_tokenization_spaces=False``. The concatenated deltas equal ``decode(prompt_tail
    + out)`` minus ``decode(prompt_tail)``, where ``prompt_tail`` is the seeded prompt ids and
    ``out`` is the generated ids. That equals ``decode(out)`` only for decoders that keep a
    leading space, such as a byte-level BPE decoder; a Metaspace-style decoder drops it from
    ``decode(out)``.

    The equality also needs a decoder whose text, once it no longer ends in U+FFFD, does not
    change as tokens are appended, which byte-level BPE satisfies. A ByteFallback decoder
    (Gemma 3) renders a run of ``<0xNN>`` byte tokens all at once, so a later byte that makes
    the run invalid turns bytes that had decoded fine into U+FFFD. The stream can then repeat
    already-emitted bytes as U+FFFD, and can keep valid text that a one-shot decode turns into
    U+FFFD. Every non-U+FFFD character of the one-shot decode appears in the stream, in order,
    so no valid text is lost or duplicated, but the two strings can differ. The engine should
    build the non-streaming response text from the concatenated deltas, so both API paths
    agree by construction.

    The first output token keeps its leading space only if the prompt tail decodes to
    non-empty text; a tail of only special tokens is skipped on decode, so the first delta
    still loses a leading space there. A prompt given as token ids can also end in the middle of a glyph. Its bytes
    then merge with the first output bytes, so the deltas can differ from ``decode(out)`` at
    that point.

    Streamed text always skips special tokens (``skip_special_tokens=True``), so a one-shot
    ``decode(out, skip_special_tokens=False)`` can contain markers such as ``<|eos|>`` that the
    stream never emits. There is no parameter to change this.

    Attributes:
        finished: Whether the stream has been flushed. Adding a token afterwards is an error.
    """

    def __init__(self, hf_tokenizer: PreTrainedTokenizerBase, prompt_token_ids: list[int]) -> None:
        """Seed the window with the prompt tail.

        Args:
            hf_tokenizer: The Hugging Face tokenizer used to decode.
            prompt_token_ids: The sequence's prompt ids; only the last
                ``PROMPT_CONTEXT_TOKENS`` are used.
        """
        self._hf = hf_tokenizer
        self._ids: list[int] = list(
            prompt_token_ids[-PROMPT_CONTEXT_TOKENS:] if PROMPT_CONTEXT_TOKENS > 0 else []
        )
        self._prefix = 0
        self._read = len(self._ids)
        self._finished = False

    @property
    def finished(self) -> bool:
        """True once ``flush`` has run, directly or through ``add_token(finished=True)``."""
        return self._finished

    def add_token(self, token_id: int, finished: bool = False) -> str:
        """Append one generated token id and return the newly stable text.

        Args:
            token_id: The generated token id.
            finished: Pass True when this token ends the sequence. The call then also returns
                every character still held back, so it is the flush.

        Returns:
            The text that became stable with this token, or an empty string while a glyph is
            incomplete. When ``finished`` is True, the held-back text is appended.

        Raises:
            RuntimeError: If the detokenizer has already finished.
        """
        if self._finished:
            raise RuntimeError("detokenizer already finished")
        self._ids.append(token_id)
        prefix_text, new_text = self._decode_window()
        delta = ""
        if len(new_text) > len(prefix_text) and not new_text.endswith("\N{REPLACEMENT CHARACTER}"):
            delta = new_text[len(prefix_text) :]
            self._prefix, self._read = self._read, len(self._ids)
        return delta + (self.flush() if finished else "")

    def flush(self) -> str:
        """Return the text still held back and mark the stream finished.

        The returned text can end in U+FFFD when a glyph never completed. A second call
        returns an empty string.
        """
        if self._finished:
            return ""
        prefix_text, new_text = self._decode_window()
        held = new_text[len(prefix_text) :] if len(new_text) > len(prefix_text) else ""
        self._read = len(self._ids)
        self._finished = True
        return held

    def _decode_window(self) -> tuple[str, str]:
        """Decode the emitted part of the window and the whole window."""
        prefix_text = self._decode(self._ids[self._prefix : self._read])
        new_text = self._decode(self._ids[self._prefix :])
        return prefix_text, new_text

    def _decode(self, ids: list[int]) -> str:
        return self._hf.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
