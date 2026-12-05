"""OpenAI wire models for ``/v1/completions`` and ``/v1/chat/completions``.

We speak the OpenAI format so one client drives nanoserve and vLLM alike. Three rules shape
the request models:

* A field that would change the output if it were honoured is rejected when it differs from
  its default (``UNSUPPORTED_FIELDS``), never silently ignored. SDKs send the defaults
  (``n: 1``, ``logprobs: false``, ``tools: []``, zero penalties), so those pass. Any other
  unknown field is ignored, because OpenAI clients send many.
* The sampling fields are optional on the wire and carry no defaults here. ``sampling_params()``
  holds them (``max_tokens`` 128, ``temperature`` 1.0, ``top_k`` 0 meaning disabled), so a
  client that sends ``null`` gets the same as one that omits the field.
* A client mistake in a value ``SamplingParams`` refuses (a NaN temperature, a negative
  ``max_tokens``) raises ``InvalidRequestError``, which the server maps to HTTP 400.

A streaming chunk's ``usage`` is ``None`` unless it is the usage chunk. OpenAI sends
``"usage": null`` on every chunk of a stream that asked for usage, and no ``usage`` key on
other streams; ``to_json(include_usage=...)`` picks which of the two a chunk is serialised as.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_serializer,
    model_validator,
)

from nanoserve.config import SamplingParams
from nanoserve.engine.errors import InvalidRequestError

DEFAULT_MAX_TOKENS = 128
DEFAULT_TEMPERATURE = 1.0


def new_id(prefix: str) -> str:
    """A response id such as ``cmpl-<32 hex digits>``."""
    return f"{prefix}-{uuid.uuid4().hex}"


# --- the rejected-field table -------------------------------------------------------------


def _number(default: float) -> Callable[[object], bool]:
    """Accepts ``None`` and a real number equal to ``default`` (``True`` does not count as 1)."""

    def check(value: object) -> bool:
        if value is None:
            return True
        return isinstance(value, int | float) and not isinstance(value, bool) and value == default

    return check


def _flag(value: object) -> bool:
    """Accepts ``None`` and ``False``."""
    return value is None or value is False


def _absent_or_none_string(value: object) -> bool:
    """Accepts ``None`` and ``"none"``, which OpenAI documents as the default without tools."""
    return value is None or value == "none"


def _absent(value: object) -> bool:
    """Accepts only ``None``."""
    return value is None


def _empty(value: object) -> bool:
    return value is None or (isinstance(value, list | dict) and not value)


def _true_or_absent(value: object) -> bool:
    """Accepts ``None`` and ``True`` (a flag whose default is on)."""
    return value is None or value is True


def _text_modalities(value: object) -> bool:
    return value is None or value == [] or value == ["text"]


def _text_format(value: object) -> bool:
    return value is None or (isinstance(value, dict) and value.get("type") == "text")


# name -> "this value is the default, so it is accepted". A value for which it is False is
# rejected with a message naming the field. ``None`` passes too (a JSON null is "absent"); each
# check accepts it itself.
UNSUPPORTED_FIELDS: dict[str, Callable[[object], bool]] = {
    "n": _number(1),
    "best_of": _number(1),
    "logprobs": _flag,
    "top_logprobs": _number(0),
    "prompt_logprobs": _absent,
    "echo": _flag,
    "suffix": _absent,
    "tools": _empty,
    "tool_choice": _absent_or_none_string,
    "functions": _empty,
    "function_call": _absent_or_none_string,
    "frequency_penalty": _number(0),
    "presence_penalty": _number(0),
    "logit_bias": _empty,
    "response_format": _text_format,
    "min_tokens": _number(0),
    "min_p": _number(0),
    "repetition_penalty": _number(1),
    "include_stop_str_in_output": _flag,
    "structured_outputs": _absent,
    "use_beam_search": _flag,
    "allowed_token_ids": _absent,
    "bad_words": _empty,
    "skip_special_tokens": _true_or_absent,
    "truncate_prompt_tokens": _absent,
    "logits_processors": _empty,
    "reasoning_effort": _absent,
    "prediction": _absent,
    "modalities": _text_modalities,
}
# The same, for the fields only a chat request has; a completions request ignores them.
CHAT_ONLY_UNSUPPORTED_FIELDS: dict[str, Callable[[object], bool]] = {
    "chat_template": _absent,
    "add_generation_prompt": _true_or_absent,
    "continue_final_message": _flag,
    "documents": _empty,
}
# Every field starting with one of these is rejected unless it is null (guided and structured
# decoding).
UNSUPPORTED_PREFIXES: tuple[str, ...] = ("guided_", "structured_")
# ``stream_options`` keys that would change the stream and are not implemented.
CONTINUOUS_USAGE_STATS = "stream_options.continuous_usage_stats"


def unsupported_fields_in(data: dict[str, Any], *, chat: bool = False) -> list[str]:
    """The names in ``data`` that are in the rejected tables with a non-default value.

    ``chat`` adds the fields only a chat request has. A nested one is named by its dotted path.
    """
    table = {**UNSUPPORTED_FIELDS, **(CHAT_ONLY_UNSUPPORTED_FIELDS if chat else {})}
    found = [
        name for name, is_default in table.items() if name in data and not is_default(data[name])
    ]
    found += [
        name for name in data if name.startswith(UNSUPPORTED_PREFIXES) and data[name] is not None
    ]
    options = data.get("stream_options")
    if isinstance(options, dict) and not _flag(options.get("continuous_usage_stats")):
        found.append(CONTINUOUS_USAGE_STATS)
    return found


# --- requests -----------------------------------------------------------------------------


class StreamOptions(BaseModel):
    """``stream_options``: only ``include_usage`` is honoured."""

    model_config = ConfigDict(extra="ignore")

    include_usage: StrictBool = False


class _SamplingRequest(BaseModel):
    """Fields shared by the completions and chat requests."""

    # "ignore" drops unknown fields from the model; the rejected ones are caught earlier, in
    # the "before" validator, which sees the raw input.
    model_config = ConfigDict(extra="ignore")

    # True where the chat-only rejected fields apply (the chat request).
    _is_chat: ClassVar[bool] = False

    model: str | None = None
    max_tokens: StrictInt | None = None
    temperature: StrictFloat | None = None
    top_p: StrictFloat | None = None
    top_k: StrictInt | None = None
    stop: str | list[str] | None = None
    stop_token_ids: list[StrictInt] | None = None
    seed: StrictInt | None = None
    ignore_eos: StrictBool = False
    stream: StrictBool = False
    stream_options: StreamOptions | None = None

    @field_validator("ignore_eos", "stream", mode="before")
    @classmethod
    def _null_means_false(cls, value: Any) -> Any:
        return False if value is None else value

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            bad = unsupported_fields_in(data, chat=cls._is_chat)
            if bad:
                names = ", ".join(repr(name) for name in bad)
                raise ValueError(
                    f"unsupported field {names}: nanoserve does not implement it and accepts "
                    "only its default value"
                )
        return data

    @model_validator(mode="after")
    def _stream_options_need_stream(self) -> _SamplingRequest:
        if self.stream_options is not None and not self.stream:
            raise ValueError("'stream_options' is only allowed when 'stream' is true")
        return self

    def _max_tokens(self) -> int | None:
        return self.max_tokens

    def sampling_params(self) -> SamplingParams:
        """The engine's ``SamplingParams`` for this request, with the server defaults applied.

        Raises ``InvalidRequestError`` (with the message of the underlying ``ValueError``) for a
        value ``SamplingParams`` refuses.
        """
        max_tokens = self._max_tokens()
        stop = [self.stop] if isinstance(self.stop, str) else list(self.stop or [])
        try:
            return SamplingParams(
                max_tokens=DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
                temperature=DEFAULT_TEMPERATURE if self.temperature is None else self.temperature,
                top_p=1.0 if self.top_p is None else self.top_p,
                top_k=-1 if self.top_k is None or self.top_k == 0 else self.top_k,
                stop=stop,
                stop_token_ids=list(self.stop_token_ids or []),
                ignore_eos=self.ignore_eos,
                seed=self.seed,
            )
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc


class CompletionRequest(_SamplingRequest):
    """``POST /v1/completions``. ``prompt`` is a string or a non-empty list of strings."""

    prompt: str | list[str]

    @model_validator(mode="after")
    def _prompt_list_not_empty(self) -> CompletionRequest:
        if isinstance(self.prompt, list) and not self.prompt:
            raise ValueError("'prompt' must be a string or a non-empty list of strings")
        return self


class ChatMessage(BaseModel):
    """One chat message; ``content`` is a string (empty is allowed), not a list of parts."""

    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(_SamplingRequest):
    """``POST /v1/chat/completions``. ``max_completion_tokens`` wins over ``max_tokens``."""

    _is_chat: ClassVar[bool] = True

    messages: list[ChatMessage] = Field(min_length=1)
    chat_template_kwargs: dict[str, object] | None = None
    max_completion_tokens: StrictInt | None = None

    def _max_tokens(self) -> int | None:
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.max_tokens


# --- responses ----------------------------------------------------------------------------


def _now() -> int:
    return int(time.time())


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionChoice(BaseModel):
    index: int
    text: str
    finish_reason: str | None = None


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: new_id("cmpl"))
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=_now)
    model: str
    choices: list[CompletionChoice]
    usage: UsageInfo


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: new_id("chatcmpl"))
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=_now)
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class _Chunk(BaseModel):
    """Base of the streaming chunks: ``usage`` is set only on the usage chunk."""

    usage: UsageInfo | None = None

    def to_json(self, *, include_usage: bool | None = None) -> str:
        """The chunk as JSON; ``include_usage`` decides whether the ``usage`` key is written.

        ``True`` writes it (``null`` unless the chunk carries usage): pass it for every chunk of
        a stream with ``stream_options.include_usage``, as OpenAI does. ``False`` leaves it out.
        ``None`` (the default) writes it only when the chunk carries usage.
        ``finish_reason`` is always written.
        """
        if include_usage is None:
            include_usage = self.usage is not None
        return self.model_dump_json(exclude=None if include_usage else {"usage"})


class CompletionChunk(_Chunk):
    """One ``/v1/completions`` stream event; ``choices`` is ``[]`` on the usage chunk."""

    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=_now)
    model: str
    choices: list[CompletionChoice]


class DeltaMessage(BaseModel):
    """A chat delta: unset keys are left out (``{}`` on the last chunk), as OpenAI does."""

    role: Literal["assistant"] | None = None
    content: str | None = None

    @model_serializer(mode="wrap")
    def _drop_none(self, handler: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}


class ChatCompletionChunkChoice(BaseModel):
    index: int
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionChunk(_Chunk):
    """One ``/v1/chat/completions`` stream event; ``choices`` is ``[]`` on the usage chunk."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=_now)
    model: str
    choices: list[ChatCompletionChunkChoice]


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=_now)
    owned_by: str = "nanoserve"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ErrorDetail(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorBody(BaseModel):
    error: ErrorDetail


def error_body(
    message: str,
    *,
    type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """The OpenAI error body ``{"error": {"message", "type", "param", "code"}}`` as a dict."""
    return ErrorBody(
        error=ErrorDetail(message=message, type=type, param=param, code=code)
    ).model_dump()
