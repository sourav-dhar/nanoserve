"""Print a completion as the server streams it.

Start the server (``uv run python examples/serve.py``), then::

    uv run python examples/stream_client.py --prompt "Explain a KV cache in two sentences."
    uv run python examples/stream_client.py --chat --no-thinking --prompt "Say hello."

Each piece of text is printed the moment its server-sent event arrives. A server error (HTTP 400,
or an ``error`` event in the stream) is reported on stderr with the server's own message and the
exit code is 1. The token counts of the usage chunk go to stderr after the text. This program
prints no timing: it makes no performance claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_PROMPT = "Explain what a KV cache is in two sentences."
# A stream can be quiet while the server queues or prefills, so reads get a generous bound
# instead of none: a dead server is reported rather than waited on forever.
TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
SSE_FIELDS = ("event:", "id:", "retry:")


class StreamError(RuntimeError):
    """The server refused the request or reported an error; ``status`` is the HTTP status."""

    def __init__(self, message: str, status: int | None = None) -> None:
        self.message = message
        self.status = status
        super().__init__(f"HTTP {status}: {message}" if status is not None else message)


def _error_message(response: httpx.Response) -> str:
    """The ``error.message`` of an OpenAI error body, else the start of the body text."""
    text = response.text
    try:
        error = response.json()["error"]
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, TypeError):
        return text.strip()[:500] or response.reason_phrase


def _events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """The JSON events of an SSE response, up to and not including ``[DONE]``.

    Blank lines, comment lines and the SSE fields other than ``data`` are skipped; any other
    line, a payload that is not a JSON object (or whose ``choices`` are not a list of objects),
    an ``error`` event, and a body that ends before ``[DONE]`` raise :class:`StreamError`.
    Nothing after ``[DONE]`` is read. Each ``data:`` line is one event: this server never splits
    an event over several ``data:`` lines, so this reader does not join them.
    """
    for line in response.iter_lines():
        if not line or line.startswith(":") or line.startswith(SSE_FIELDS):
            continue
        if not line.startswith("data:"):
            raise StreamError(
                f"unexpected line in the event stream: {line[:80]!r}", response.status_code
            )
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            return
        try:
            event = json.loads(payload)
        except ValueError:
            raise StreamError(f"malformed event: {payload[:80]!r}", response.status_code) from None
        if not isinstance(event, dict):
            raise StreamError(f"malformed event: {payload[:80]!r}", response.status_code)
        if event.get("error") is not None:
            error = event["error"]
            message = error.get("message") if isinstance(error, dict) else error
            raise StreamError(str(message), response.status_code)
        choices = event.get("choices")
        if choices is not None and (
            not isinstance(choices, list) or not all(isinstance(c, dict) for c in choices)
        ):
            raise StreamError(f"malformed event: {payload[:80]!r}", response.status_code)
        yield event
    raise StreamError("the stream ended before [DONE]", response.status_code)


def _chunks(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    chat: bool,
    chat_template_kwargs: dict[str, Any] | None,
    include_usage: bool,
    client: httpx.Client | None,
) -> Iterator[dict[str, Any]]:
    if chat_template_kwargs is not None and not chat:
        raise ValueError("chat_template_kwargs only applies to chat requests (chat=True)")
    payload: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "temperature": temperature}
    if chat:
        payload["messages"] = [{"role": "user", "content": prompt}]
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
    else:
        payload["prompt"] = prompt
    payload["stream"] = True
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    path = "/v1/chat/completions" if chat else "/v1/completions"
    owned = client is None
    http = httpx.Client(timeout=TIMEOUT) if client is None else client
    try:
        with http.stream("POST", base_url.rstrip("/") + path, json=payload) as response:
            if response.status_code != 200:
                response.read()
                raise StreamError(_error_message(response), response.status_code)
            replied = False
            for event in _events(response):
                replied = replied or bool(event.get("choices"))
                yield event
            if not replied:
                raise StreamError(
                    "the stream ended without any choice chunk (no text, no finish reason)",
                    response.status_code,
                )
    finally:
        if owned:
            http.close()


def _piece(chunk: dict[str, Any], chat: bool) -> str:
    """The text of the first choice of ``chunk`` ("" for a usage chunk or a chunk without text).

    A choice that is not an object, a chat ``delta`` that is not an object, and text (or chat
    ``content``) that is neither a string nor null raise :class:`StreamError`.
    """
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        raise StreamError(f"malformed event: choices[0] is not an object: {choice!r:.80}")
    if chat:
        delta = choice.get("delta")
        if delta is None:
            return ""
        if not isinstance(delta, dict):
            raise StreamError(f"malformed event: delta is not an object: {delta!r:.80}")
        text = delta.get("content")
    else:
        text = choice.get("text")
    if text is not None and not isinstance(text, str):
        raise StreamError(f"malformed event: the text is not a string: {text!r:.80}")
    return text or ""


def stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 64,
    temperature: float = 0.7,
    chat: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
    include_usage: bool = True,
    client: httpx.Client | None = None,
) -> Iterator[str]:
    """Yield the text pieces of one streamed completion (or chat reply, with ``chat=True``).

    ``chat_template_kwargs`` (for example ``{"enable_thinking": False}``) is sent on chat requests
    only. Raises :class:`StreamError` when the server answers with a non-200 status or sends an
    ``error`` event, and ``httpx.HTTPError`` when the connection fails. ``client`` is an optional
    ``httpx.Client`` to send through; otherwise one is made and closed here.
    """
    for chunk in _chunks(
        base_url,
        model,
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        chat=chat,
        chat_template_kwargs=chat_template_kwargs,
        include_usage=include_usage,
        client=client,
    ):
        piece = _piece(chunk, chat)
        if piece:
            yield piece


def served_model(base_url: str) -> str:
    """The first model id the server lists on ``GET /v1/models``."""
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.get(base_url.rstrip("/") + "/v1/models")
    if response.status_code != 200:
        raise StreamError(_error_message(response), response.status_code)
    try:
        return str(response.json()["data"][0]["id"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise StreamError("the server lists no model on /v1/models", response.status_code) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", help="model id; default: the first id of GET /v1/models")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--chat", action="store_true", help="use /v1/chat/completions")
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help='send chat_template_kwargs {"enable_thinking": false} (chat only; Qwen3)',
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args(argv)
    if args.no_thinking and not args.chat:
        parser.error("--no-thinking needs --chat")

    printed = False
    usage: dict[str, Any] | None = None
    try:
        model = args.model or served_model(args.base_url)
        for chunk in _chunks(
            args.base_url,
            model,
            args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            chat=args.chat,
            chat_template_kwargs={"enable_thinking": False} if args.no_thinking else None,
            include_usage=True,
            client=None,
        ):
            if chunk.get("usage"):
                usage = chunk["usage"] if isinstance(chunk["usage"], dict) else {}
            piece = _piece(chunk, args.chat)
            if piece:
                sys.stdout.write(piece)
                sys.stdout.flush()
                printed = True
    except StreamError as error:
        if printed:
            sys.stdout.write("\n")
        print(f"error: {error}", file=sys.stderr)
        return 1
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        if printed:
            sys.stdout.write("\n")
        print(f"error: cannot talk to {args.base_url}: {error!r}", file=sys.stderr)
        return 1
    sys.stdout.write("\n")
    counts = ("prompt_tokens", "completion_tokens", "total_tokens")
    if usage is None:
        print("usage: not reported by the server", file=sys.stderr)
    elif any(usage.get(name) is None for name in counts):
        print("usage: unavailable (the usage chunk lacks token counts)", file=sys.stderr)
    else:
        print("usage: " + " ".join(f"{name}={usage[name]}" for name in counts), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
