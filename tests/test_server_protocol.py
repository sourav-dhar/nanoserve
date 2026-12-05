"""The wire models: request validation, the request-to-SamplingParams mapping, response shapes.

Everything here is pure Pydantic, so it runs on the CPU in the fast gate. Test values differ
from the defaults on purpose (``max_tokens`` 7, ``seed`` 31337, ``top_k`` 5) so a mapping that
dropped a field would show.
"""

import json

import pytest
from pydantic import ValidationError

from nanoserve.config import SamplingParams
from nanoserve.engine import InvalidRequestError
from nanoserve.server.protocol import (
    CHAT_ONLY_UNSUPPORTED_FIELDS,
    UNSUPPORTED_FIELDS,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionChunk,
    CompletionRequest,
    CompletionResponse,
    DeltaMessage,
    ModelCard,
    ModelList,
    StreamOptions,
    UsageInfo,
    error_body,
    new_id,
)

COMPLETION = {"model": "m", "prompt": "hi"}
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
REQUESTS = [
    pytest.param(CompletionRequest, COMPLETION, id="completion"),
    pytest.param(ChatCompletionRequest, CHAT, id="chat"),
]

# One value per table entry that differs from the default, and one that equals it.
REJECTED = {
    "n": 2,
    "best_of": 2,
    "logprobs": True,
    "top_logprobs": 3,
    "prompt_logprobs": 1,
    "echo": True,
    "suffix": "x",
    "tools": [{"type": "function"}],
    "tool_choice": "auto",
    "functions": [{"name": "f"}],
    "function_call": "auto",
    "frequency_penalty": 0.5,
    "presence_penalty": -0.5,
    "logit_bias": {"5": 1.0},
    "response_format": {"type": "json_object"},
    "min_tokens": 3,
    "min_p": 0.05,
    "repetition_penalty": 1.2,
    "include_stop_str_in_output": True,
    "structured_outputs": {"json": {}},
    "use_beam_search": True,
    "allowed_token_ids": [1, 2],
    "bad_words": ["bad"],
    "skip_special_tokens": False,
    "truncate_prompt_tokens": 4,
    "logits_processors": ["p"],
    "reasoning_effort": "high",
    "prediction": {"type": "content", "content": "x"},
    "modalities": ["audio"],
}
# The same, for the fields only the chat request knows (a completions request ignores them).
CHAT_ONLY_REJECTED = {
    "chat_template": "{{ x }}",
    "add_generation_prompt": False,
    "continue_final_message": True,
    "documents": [{"text": "d"}],
}
ACCEPTED = {
    "n": 1,
    "best_of": 1,
    "logprobs": False,
    "top_logprobs": 0,
    "prompt_logprobs": None,
    "echo": False,
    "suffix": None,
    "tools": [],
    "tool_choice": "none",
    "functions": [],
    "function_call": "none",
    "frequency_penalty": 0,
    "presence_penalty": 0.0,
    "logit_bias": {},
    "response_format": {"type": "text"},
    "min_tokens": 0,
    "min_p": 0.0,
    "repetition_penalty": 1,
    "include_stop_str_in_output": False,
    "structured_outputs": None,
    "use_beam_search": False,
    "allowed_token_ids": None,
    "bad_words": [],
    "skip_special_tokens": True,
    "truncate_prompt_tokens": None,
    "logits_processors": None,
    "reasoning_effort": None,
    "prediction": None,
    "modalities": ["text"],
}
CHAT_ONLY_ACCEPTED = {
    "chat_template": None,
    "add_generation_prompt": True,
    "continue_final_message": False,
    "documents": [],
}


def test_the_probe_tables_cover_the_whole_rejected_table():
    # A table entry without a test value would be an entry nothing exercises.
    assert set(REJECTED) == set(UNSUPPORTED_FIELDS)
    assert set(ACCEPTED) == set(UNSUPPORTED_FIELDS)
    assert set(CHAT_ONLY_REJECTED) == set(CHAT_ONLY_UNSUPPORTED_FIELDS)
    assert set(CHAT_ONLY_ACCEPTED) == set(CHAT_ONLY_UNSUPPORTED_FIELDS)


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
@pytest.mark.parametrize("name", sorted(REJECTED))
def test_unsupported_fields_are_rejected(cls, base, name):
    with pytest.raises(ValidationError) as info:
        cls.model_validate({**base, name: REJECTED[name]})
    assert repr(name) in info.value.errors()[0]["msg"]


@pytest.mark.parametrize("name", sorted(CHAT_ONLY_REJECTED))
def test_chat_only_fields_are_rejected_on_chat_and_ignored_on_completions(name):
    with pytest.raises(ValidationError) as info:
        ChatCompletionRequest.model_validate({**CHAT, name: CHAT_ONLY_REJECTED[name]})
    assert repr(name) in info.value.errors()[0]["msg"]
    CompletionRequest.model_validate({**COMPLETION, name: CHAT_ONLY_REJECTED[name]})
    ChatCompletionRequest.model_validate({**CHAT, name: CHAT_ONLY_ACCEPTED[name]})
    ChatCompletionRequest.model_validate({**CHAT, name: None})


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_n_two_is_rejected_and_n_one_accepted(cls, base):
    with pytest.raises(ValidationError) as info:
        cls.model_validate({**base, "n": 2})
    assert "'n'" in info.value.errors()[0]["msg"]
    assert cls.model_validate({**base, "n": 1}).sampling_params() == SamplingParams()


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_defaults_pass_the_rejected_table(cls, base):
    # SDKs send these defaults, so they must not trip the table.
    cls.model_validate({**base, **ACCEPTED})
    cls.model_validate({**base, **dict.fromkeys(ACCEPTED)})
    if cls is ChatCompletionRequest:
        cls.model_validate({**base, **CHAT_ONLY_ACCEPTED})
        cls.model_validate({**base, **dict.fromkeys(CHAT_ONLY_ACCEPTED)})


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
@pytest.mark.parametrize("name", ["tool_choice", "function_call"])
def test_none_string_is_the_default_but_other_values_are_not(cls, base, name):
    cls.model_validate({**base, name: "none"})
    for bad in ("auto", "required", "None", {"type": "function"}):
        with pytest.raises(ValidationError) as info:
            cls.model_validate({**base, name: bad})
        assert repr(name) in info.value.errors()[0]["msg"]


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_null_stream_and_ignore_eos_mean_false(cls, base):
    request = cls.model_validate({**base, "stream": None, "ignore_eos": None})
    assert request.stream is False and request.ignore_eos is False
    assert request.sampling_params().ignore_eos is False
    # A null stream is a false stream, so stream_options still needs a true one.
    with pytest.raises(ValidationError) as info:
        cls.model_validate({**base, "stream": None, "stream_options": {"include_usage": True}})
    assert "'stream_options' is only allowed" in info.value.errors()[0]["msg"]


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_a_bool_is_not_a_numeric_default(cls, base):
    # True == 1, so a bare equality check would let n=True and repetition_penalty=True through.
    for name in ("n", "best_of", "repetition_penalty"):
        with pytest.raises(ValidationError) as info:
            cls.model_validate({**base, name: True})
        assert repr(name) in info.value.errors()[0]["msg"]


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_guided_fields_are_rejected_and_other_unknown_fields_ignored(cls, base):
    for name in ("guided_json", "guided_regex", "guided_decoding_backend", "structured_regex"):
        with pytest.raises(ValidationError) as info:
            cls.model_validate({**base, name: "x"})
        assert repr(name) in info.value.errors()[0]["msg"]
    request = cls.model_validate({**base, "user": "u", "metadata": {"a": 1}, "made_up": [1]})
    assert not hasattr(request, "made_up")
    assert request.sampling_params() == SamplingParams()


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_a_null_prefixed_field_is_absent_not_rejected(cls, base):
    for name in ("guided_json", "structured_choice"):
        cls.model_validate({**base, name: None})
        with pytest.raises(ValidationError) as info:
            cls.model_validate({**base, name: {"type": "object"}})
        assert repr(name) in info.value.errors()[0]["msg"]


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_continuous_usage_stats_is_rejected_unless_false(cls, base):
    name = "stream_options.continuous_usage_stats"
    options = {"include_usage": True, "continuous_usage_stats": True}
    with pytest.raises(ValidationError) as info:
        cls.model_validate({**base, "stream": True, "stream_options": options})
    assert repr(name) in info.value.errors()[0]["msg"]
    for ok in (False, None):
        request = cls.model_validate(
            {**base, "stream": True, "stream_options": {"continuous_usage_stats": ok}}
        )
        assert request.stream_options is not None


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_all_offending_fields_are_named(cls, base):
    with pytest.raises(ValidationError) as info:
        cls.model_validate({**base, "n": 2, "echo": True})
    msg = info.value.errors()[0]["msg"]
    assert "'n'" in msg and "'echo'" in msg


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_defaults_are_the_documented_ones(cls, base):
    request = cls.model_validate(base)
    assert request.sampling_params() == SamplingParams(
        max_tokens=128, temperature=1.0, top_k=-1, top_p=1.0, stop=[], stop_token_ids=[], seed=None
    )
    assert request.stream is False and request.stream_options is None
    nulls = cls.model_validate(
        {**base, "max_tokens": None, "temperature": None, "top_p": None, "top_k": None}
    )
    assert nulls.sampling_params() == request.sampling_params()
    assert request.model == "m"
    assert cls.model_validate({k: v for k, v in base.items() if k != "model"}).model is None


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_every_field_reaches_sampling_params(cls, base):
    request = cls.model_validate(
        {
            **base,
            "max_tokens": 7,
            "temperature": 0.25,
            "top_p": 0.5,
            "top_k": 5,
            "stop": ["a", "b"],
            "stop_token_ids": [3, 4],
            "seed": 31337,
            "ignore_eos": True,
        }
    )
    assert request.sampling_params() == SamplingParams(
        max_tokens=7,
        temperature=0.25,
        top_p=0.5,
        top_k=5,
        stop=["a", "b"],
        stop_token_ids=[3, 4],
        seed=31337,
        ignore_eos=True,
    )
    assert cls.model_validate({**base, "temperature": 0}).sampling_params().is_greedy


def test_max_completion_tokens_wins():
    both = ChatCompletionRequest.model_validate(
        {**CHAT, "max_tokens": 9, "max_completion_tokens": 7}
    )
    assert both.sampling_params().max_tokens == 7
    only_old = ChatCompletionRequest.model_validate({**CHAT, "max_tokens": 9})
    assert only_old.sampling_params().max_tokens == 9
    only_new = ChatCompletionRequest.model_validate({**CHAT, "max_completion_tokens": 7})
    assert only_new.sampling_params().max_tokens == 7
    # Completions have no max_completion_tokens: it is an unknown field there.
    plain = CompletionRequest.model_validate(
        {**COMPLETION, "max_tokens": 9, "max_completion_tokens": 7}
    )
    assert plain.sampling_params().max_tokens == 9


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_top_k_zero_means_disabled(cls, base):
    assert cls.model_validate({**base, "top_k": 0}).sampling_params().top_k == -1
    assert cls.model_validate({**base, "top_k": -1}).sampling_params().top_k == -1
    assert cls.model_validate({**base, "top_k": 5}).sampling_params().top_k == 5
    with pytest.raises(InvalidRequestError, match="top_k"):
        cls.model_validate({**base, "top_k": -2}).sampling_params()


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_stop_str_or_list(cls, base):
    assert cls.model_validate({**base, "stop": "ab"}).sampling_params().stop == ["ab"]
    assert cls.model_validate({**base, "stop": ["a", "b"]}).sampling_params().stop == ["a", "b"]
    assert cls.model_validate({**base, "stop": None}).sampling_params().stop == []
    assert cls.model_validate({**base, "stop": []}).sampling_params().stop == []
    with pytest.raises(ValidationError):
        cls.model_validate({**base, "stop": 5})
    with pytest.raises(ValidationError):
        cls.model_validate({**base, "stop": [1]})
    with pytest.raises(InvalidRequestError, match="stop"):
        cls.model_validate({**base, "stop": ""}).sampling_params()


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_sampling_value_errors_become_invalid_request_errors(cls, base):
    for field, value, text in [
        ("max_tokens", 0, "max_tokens"),
        ("temperature", -1.0, "temperature"),
        ("top_p", 0.0, "top_p"),
        ("seed", 2**64, "seed"),
        ("stop_token_ids", [-1], "stop_token_ids"),
    ]:
        request = cls.model_validate({**base, field: value})
        with pytest.raises(InvalidRequestError, match=text) as info:
            request.sampling_params()
        assert isinstance(info.value, ValueError)
        assert isinstance(info.value.__cause__, ValueError)
        assert not isinstance(info.value.__cause__, InvalidRequestError)


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nan_in_json_is_400(cls, base, literal):
    # Python's json accepts these literals, as FastAPI's body parser does; the model lets the
    # float through and SamplingParams refuses it, which is the 400 path of Task 4.
    body = json.dumps(base)[:-1] + f', "temperature": {literal}' + "}"
    request = cls.model_validate(json.loads(body))
    with pytest.raises(InvalidRequestError, match="temperature"):
        request.sampling_params()
    top_p = cls.model_validate(json.loads(body.replace("temperature", "top_p")))
    with pytest.raises(InvalidRequestError, match="top_p"):
        top_p.sampling_params()
    with pytest.raises(InvalidRequestError, match="temperature"):
        cls.model_validate({**base, "temperature": float("nan")}).sampling_params()


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_bool_is_not_a_number(cls, base):
    for field in ("max_tokens", "top_k", "seed", "temperature", "top_p"):
        with pytest.raises(ValidationError):
            cls.model_validate({**base, field: True})
    for field in ("stream", "ignore_eos"):
        assert getattr(cls.model_validate({**base, field: True}), field) is True


@pytest.mark.parametrize(("cls", "base"), REQUESTS)
def test_stream_options_without_stream_is_rejected(cls, base):
    # Assert on the error's own message: str(error) also echoes the input, which names the field.
    for extra in (
        {"stream_options": {"include_usage": True}},
        {"stream": False, "stream_options": {"include_usage": False}},
    ):
        with pytest.raises(ValidationError) as info:
            cls.model_validate({**base, **extra})
        assert "'stream_options' is only allowed" in info.value.errors()[0]["msg"]
    on = cls.model_validate({**base, "stream": True, "stream_options": {"include_usage": True}})
    assert on.stream_options == StreamOptions(include_usage=True)
    off = cls.model_validate({**base, "stream": True, "stream_options": {}})
    assert off.stream_options == StreamOptions(include_usage=False)
    assert cls.model_validate({**base, "stream": True}).stream_options is None
    assert cls.model_validate({**base, "stream_options": None}).stream_options is None


def test_prompt_must_be_str_or_list_of_str():
    assert CompletionRequest.model_validate(COMPLETION).prompt == "hi"
    assert CompletionRequest.model_validate({**COMPLETION, "prompt": ["a", "b"]}).prompt == [
        "a",
        "b",
    ]
    for bad in ([1, 2, 3], [[1, 2], [3]], [], 5, None, ["a", 1]):
        with pytest.raises(ValidationError):
            CompletionRequest.model_validate({**COMPLETION, "prompt": bad})
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({"model": "m"})


def test_chat_messages_must_be_non_empty_strings():
    request = ChatCompletionRequest.model_validate(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "a", "name": "ignored"},
                {"role": "tool", "content": "t"},
            ],
        }
    )
    assert [m.role for m in request.messages] == ["system", "user", "assistant", "tool"]
    assert request.messages[1].content == ""
    assert request.messages[0] == ChatMessage(role="system", content="s")
    for bad in (
        [],
        [{"role": "user", "content": None}],
        [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
        [{"role": "user"}],
        [{"role": "robot", "content": "x"}],
        [{"content": "x"}],
        "hi",
    ):
        with pytest.raises(ValidationError):
            ChatCompletionRequest.model_validate({"model": "m", "messages": bad})
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"model": "m"})


def test_chat_template_kwargs():
    assert ChatCompletionRequest.model_validate(CHAT).chat_template_kwargs is None
    request = ChatCompletionRequest.model_validate(
        {**CHAT, "chat_template_kwargs": {"enable_thinking": False}}
    )
    assert request.chat_template_kwargs == {"enable_thinking": False}
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({**CHAT, "chat_template_kwargs": [1]})


def test_error_body_shape():
    assert error_body("bad") == {
        "error": {"message": "bad", "type": "invalid_request_error", "param": None, "code": None}
    }
    assert error_body("gone", type="not_found_error", param="model", code="model_not_found") == {
        "error": {
            "message": "gone",
            "type": "not_found_error",
            "param": "model",
            "code": "model_not_found",
        }
    }


def test_new_id_has_prefix_and_is_unique():
    first, second = new_id("cmpl"), new_id("cmpl")
    assert first.startswith("cmpl-") and len(first) == len("cmpl-") + 32
    assert first != second
    assert new_id("chatcmpl").startswith("chatcmpl-")


def test_chunk_serialises_choices_empty_with_usage():
    usage = UsageInfo(prompt_tokens=11, completion_tokens=7, total_tokens=18)
    for chunk, kind in (
        (CompletionChunk(id="cmpl-x", model="m", created=5, choices=[], usage=usage), "text"),
        (
            ChatCompletionChunk(id="chatcmpl-x", model="m", created=5, choices=[], usage=usage),
            "chat",
        ),
    ):
        body = json.loads(chunk.to_json())
        assert body["choices"] == []
        assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        assert body["created"] == 5 and body["model"] == "m"
        assert body["object"] == ("text_completion" if kind == "text" else "chat.completion.chunk")


def test_chunk_usage_null_or_absent_on_request():
    text = CompletionChunk(
        id="cmpl-x",
        model="m",
        created=5,
        choices=[{"index": 1, "text": "ab", "finish_reason": None}],
    )
    with_key = json.loads(text.to_json(include_usage=True))
    assert "usage" in with_key and with_key["usage"] is None
    assert with_key["choices"] == [{"index": 1, "text": "ab", "finish_reason": None}]
    assert "usage" not in json.loads(text.to_json(include_usage=False))
    assert "usage" not in json.loads(text.to_json())

    chat = ChatCompletionChunk(
        id="chatcmpl-x",
        model="m",
        created=5,
        choices=[
            {"index": 0, "delta": {"role": "assistant", "content": "a"}, "finish_reason": None}
        ],
    )
    body = json.loads(chat.to_json(include_usage=True))
    assert body["usage"] is None
    assert body["choices"][0] == {
        "index": 0,
        "delta": {"role": "assistant", "content": "a"},
        "finish_reason": None,
    }
    assert "usage" not in json.loads(chat.to_json())


def test_chat_delta_omits_unset_keys_but_choice_keeps_finish_reason():
    chunk = ChatCompletionChunk(
        id="x",
        model="m",
        created=1,
        choices=[
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None},
            {"index": 1, "delta": {"content": "z"}, "finish_reason": None},
            {"index": 2, "delta": {}, "finish_reason": "stop"},
        ],
    )
    choices = json.loads(chunk.to_json())["choices"]
    assert choices[0]["delta"] == {"role": "assistant"}
    assert choices[1]["delta"] == {"content": "z"}
    assert choices[2] == {"index": 2, "delta": {}, "finish_reason": "stop"}
    assert DeltaMessage(content="").model_dump_json() == '{"content":""}'


def test_responses_serialise_in_openai_shape():
    usage = UsageInfo(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    completion = CompletionResponse(
        model="m",
        choices=[CompletionChoice(index=0, text="ab", finish_reason="length")],
        usage=usage,
    )
    body = completion.model_dump()
    assert body["object"] == "text_completion" and body["id"].startswith("cmpl-")
    assert isinstance(body["created"], int)
    assert body["choices"] == [{"index": 0, "text": "ab", "finish_reason": "length"}]
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    chat = ChatCompletionResponse(
        model="m",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )
    body = chat.model_dump()
    assert body["object"] == "chat.completion" and body["id"].startswith("chatcmpl-")
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "hi"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert completion.id != CompletionResponse(model="m", choices=[], usage=usage).id


def test_model_list_shape():
    body = ModelList(data=[ModelCard(id="m")]).model_dump()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "m" and body["data"][0]["object"] == "model"
    assert body["data"][0]["owned_by"] == "nanoserve"
