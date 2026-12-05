"""Validate the responses the smoke script gets from the server.

    python scripts/smoke_check.py models FILE --served MODEL_ID
    python scripts/smoke_check.py completion FILE
    python scripts/smoke_check.py chat FILE
    python scripts/smoke_check.py stream FILE [--chat]
    python scripts/smoke_check.py oversize STATUS FILE

``FILE`` holds a response body (JSON, or the raw event stream for ``stream``), ``STATUS`` is the
HTTP status ``curl`` reported. Each check raises :class:`SmokeCheckError` (an ``AssertionError``)
with a message that says what was wrong; the command line prints ``FAILED: <check>: <message>``
on stderr and exits 1, and exits 0 when the response is good. ``scripts/smoke.sh`` calls this so
that it needs no shell JSON parsing.

The checks are strict on purpose: the stream check wants ``data:`` lines only, a last
``[DONE]``, one usage chunk (``choices == []``) after every choice chunk whose counts add up,
a finish reason, one id on every chunk, and some text. With ``--chat`` it reads a chat stream: the
first chunk carries ``delta.role == "assistant"``, every chunk's ``object`` is
``chat.completion.chunk``, and the text is the ``delta.content`` pieces. A reply that is empty or
only white space fails ``chat``, ``completion`` and both stream checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


class SmokeCheckError(AssertionError):
    """A response did not look the way the server promises."""


def _fail(check: str, message: str) -> SmokeCheckError:
    return SmokeCheckError(f"{check}: {message}")


def _object(check: str, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise _fail(check, f"expected a JSON object, got {type(body).__name__}")
    return body


def _count(check: str, usage: dict[str, Any], key: str) -> int:
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail(check, f"usage.{key} must be a non-negative integer, got {value!r}")
    return value


def _check_usage(check: str, usage: Any) -> None:
    """``usage`` has integer counts, at least one completion token, and total = prompt + completion."""
    if not isinstance(usage, dict):
        raise _fail(check, f"usage must be an object, got {usage!r}")
    prompt = _count(check, usage, "prompt_tokens")
    completion = _count(check, usage, "completion_tokens")
    total = _count(check, usage, "total_tokens")
    if completion < 1:
        raise _fail(check, f"usage.completion_tokens is {completion}, expected at least 1")
    if total != prompt + completion:
        raise _fail(
            check,
            f"usage.total_tokens is {total}, expected prompt_tokens + completion_tokens "
            f"= {prompt} + {completion}",
        )


def _first_choice(check: str, body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _fail(check, f"expected exactly one choice, got {choices!r}")
    return choices[0]


def check_models(body: Any, served: str) -> None:
    """``GET /v1/models`` lists the served model id."""
    body = _object("models", body)
    data = body.get("data")
    if not isinstance(data, list) or not data:
        raise _fail("models", f"'data' must be a non-empty list, got {data!r}")
    ids = [m.get("id") if isinstance(m, dict) else None for m in data]
    if served not in ids:
        raise _fail("models", f"expected the served model {served!r} in the list, got {ids!r}")


def check_completion(body: Any) -> None:
    """A non-stream ``/v1/completions`` body: text, a finish reason, and consistent usage."""
    body = _object("completion", body)
    choice = _first_choice("completion", body)
    text = choice.get("text")
    if not isinstance(text, str) or not text.strip():
        raise _fail("completion", f"choices[0].text must be non-empty, got {text!r}")
    if not choice.get("finish_reason"):
        raise _fail("completion", "choices[0].finish_reason is not set")
    _check_usage("completion", body.get("usage"))


def check_chat(body: Any) -> None:
    """A non-stream chat body: an assistant message, a finish reason, and consistent usage."""
    body = _object("chat", body)
    choice = _first_choice("chat", body)
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise _fail("chat", f"choices[0].message must be an assistant message, got {message!r}")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise _fail("chat", f"the assistant message has no content: {message!r}")
    if not choice.get("finish_reason"):
        raise _fail("chat", "choices[0].finish_reason is not set")
    _check_usage("chat", body.get("usage"))


def _events(sse_text: str) -> list[Any]:
    """The JSON payloads of a finished event stream; ``[DONE]`` must be the last event."""
    payloads: list[str] = []
    for line in sse_text.splitlines():
        if not line.strip():
            continue
        if not line.startswith("data:"):
            raise _fail("stream", f"a line that is not a 'data:' event: {line[:80]!r}")
        payloads.append(line[len("data:") :].strip())
    if not payloads:
        raise _fail("stream", "the stream holds no events")
    if payloads[-1] != "[DONE]":
        raise _fail(
            "stream", f"the stream does not end with [DONE]; last event: {payloads[-1][:80]!r}"
        )
    events: list[Any] = []
    for payload in payloads[:-1]:
        if payload == "[DONE]":
            raise _fail("stream", "[DONE] appears before the end of the stream")
        try:
            events.append(json.loads(payload))
        except ValueError:
            raise _fail("stream", f"an event is not JSON: {payload[:80]!r}") from None
    return events


def _chunk_text(chunk: dict[str, Any], chat: bool) -> str:
    """The text one choice chunk carries (``text``, or a chat ``delta.content``), else ``""``."""
    texts: list[str] = []
    for choice in chunk["choices"]:
        if not isinstance(choice, dict):
            raise _fail("stream", f"a choice is not an object: {choice!r}")
        if chat:
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                raise _fail("stream", f"a chat chunk's choice has no delta object: {choice!r}")
            value = delta.get("content")
        else:
            value = choice.get("text")
        if value is not None and not isinstance(value, str):
            raise _fail("stream", f"a chunk's text is not a string: {value!r}")
        texts.append(value or "")
    return "".join(texts)


def check_stream(sse_text: str, *, chat: bool = False) -> None:
    """A stream requested with ``include_usage``: choice chunks, one usage chunk, then ``[DONE]``.

    ``chat=True`` reads a chat stream (``delta`` chunks, the role first, ``chat.completion.chunk``
    objects); otherwise the chunks are completion chunks with ``text``. Either way the chunks
    must carry some text.
    """
    events = _events(sse_text)
    if not events:
        raise _fail("stream", "the stream holds nothing but [DONE]")
    for event in events:
        if not isinstance(event, dict):
            raise _fail("stream", f"an event is not a JSON object: {event!r}")
        if event.get("error") is not None:
            raise _fail("stream", f"the server sent an error event: {event['error']!r}")
    *chunks, usage_chunk = events
    if usage_chunk.get("choices") != []:
        raise _fail(
            "stream",
            "the last event before [DONE] must be the usage chunk with choices == [], "
            f"got choices {usage_chunk.get('choices')!r}",
        )
    usage = usage_chunk.get("usage")
    if usage is None:
        raise _fail("stream", "the usage chunk carries no usage")
    _check_usage("stream usage chunk", usage)
    if not chunks:
        raise _fail("stream", "no choice chunk comes before the usage chunk")
    finished = False
    for chunk in chunks:
        if not chunk.get("choices"):
            raise _fail("stream", f"a chunk before the usage chunk has no choices: {chunk!r}")
        if chunk.get("usage") is not None:
            raise _fail("stream", "usage must be null on every chunk but the usage chunk")
        finished = finished or any(
            isinstance(c, dict) and c.get("finish_reason") for c in chunk["choices"]
        )
    if not finished:
        raise _fail("stream", "no chunk carries a finish_reason")
    if not "".join(_chunk_text(chunk, chat) for chunk in chunks).strip():
        raise _fail("stream", "the chunks carry no text at all")
    if chat:
        _check_chat_chunks(events, chunks)
    ids = {event.get("id") for event in events}
    if len(ids) != 1 or None in ids:
        raise _fail("stream", f"every chunk must carry the same id, got {sorted(map(str, ids))}")


def _check_chat_chunks(events: list[Any], chunks: list[dict[str, Any]]) -> None:
    """The chat-only shape: ``chat.completion.chunk`` everywhere, the assistant role first."""
    for event in events:
        if event.get("object") != "chat.completion.chunk":
            raise _fail(
                "stream",
                f"every chunk's object must be 'chat.completion.chunk', got {event.get('object')!r}",
            )
    first = chunks[0]["choices"][0]
    role = first.get("delta", {}).get("role") if isinstance(first, dict) else None
    if role != "assistant":
        raise _fail("stream", f"the first chunk must carry delta.role == 'assistant', got {role!r}")


def check_oversize(status: int, body: Any) -> None:
    """A request that cannot fit: HTTP 400 and an OpenAI ``invalid_request_error`` body."""
    if status != 400:
        raise _fail("oversize", f"expected HTTP 400, got {status}")
    body = _object("oversize", body)
    error = body.get("error")
    if not isinstance(error, dict) or error.get("type") != "invalid_request_error":
        raise _fail("oversize", f"expected error.type == 'invalid_request_error', got {body!r}")


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as error:
        raise SmokeCheckError(f"cannot read {path}: {error}") from None


def _read_json(check: str, path: str) -> Any:
    text = _read(path)
    try:
        return json.loads(text)
    except ValueError:
        raise _fail(check, f"the body is not JSON: {text[:200]!r}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=["models", "completion", "chat", "stream", "oversize"])
    parser.add_argument("args", nargs="+", help="oversize: STATUS FILE; others: FILE")
    parser.add_argument("--served", help="models: the model id the server must list")
    parser.add_argument("--chat", action="store_true", help="stream: the stream is a chat stream")
    ns = parser.parse_args(argv)
    if ns.chat and ns.check != "stream":
        parser.error("--chat only applies to the stream check")
    try:
        if ns.check == "oversize":
            if len(ns.args) != 2 or not ns.args[0].isdigit():
                parser.error("oversize takes STATUS FILE")
            check_oversize(int(ns.args[0]), _read_json("oversize", ns.args[1]))
        else:
            if len(ns.args) != 1:
                parser.error(f"{ns.check} takes one FILE")
            path = ns.args[0]
            if ns.check == "models":
                if not ns.served:
                    parser.error("models needs --served")
                check_models(_read_json("models", path), ns.served)
            elif ns.check == "stream":
                check_stream(_read(path), chat=ns.chat)
            elif ns.check == "completion":
                check_completion(_read_json("completion", path))
            else:
                check_chat(_read_json("chat", path))
    except SmokeCheckError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    print(f"ok: {ns.check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
