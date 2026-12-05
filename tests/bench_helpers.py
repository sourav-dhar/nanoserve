"""A scripted fake completions server for the benchmark harness tests (S09, Task 6).

``FakeBench`` is a small Starlette app that speaks the part of the server's wire format the
harness reads: ``POST /v1/completions`` as server-sent events, ``GET /v1/models`` and
``GET /health``. What a request gets is chosen by its prompt: ``scripts`` maps a prompt to a
kind (the default is ``normal``), so one test can mix good and bad requests. The tests serve it
with ``UvicornServer`` (a real socket), so streaming, hangs and dropped connections behave as in
production. It lives in its own module because ``tests/conftest.py`` must stay self-contained
and no test module imports another.

Every kind streams text in ``TEXT_CHUNKS`` chunks, fewer than the ``max_tokens`` the tests use,
so a harness that counted chunks as tokens would be caught:

* ``normal``: ``TEXT_CHUNKS`` text chunks, a final chunk with ``finish_reason``, a usage chunk
  whose ``completion_tokens`` is the request's ``max_tokens``, ``[DONE]``;
* ``slow``: ``normal`` after a ``SLOW_DELAY`` pause (the request stays in flight);
* ``empty_first``: a chunk with empty text, a ``EMPTY_FIRST_DELAY`` pause, then ``normal``;
* ``no_usage``: ``normal`` without the usage chunk;
* ``no_done``: ``normal`` without ``[DONE]``;
* ``length``: ``normal`` with ``completion_tokens`` one short of ``max_tokens``;
* ``error``: one text chunk, an ``error`` event, ``[DONE]`` (what the real server does when a
  stream fails after the 200 status went out);
* ``garbage``: one text chunk, a line that is not JSON, then the rest of ``normal``;
* ``sse_variants``: ``normal`` written the way other SSE servers write it: a ``: keep-alive``
  comment line, ``data:`` with no space before the JSON (on the JSON events), and ``\\r\\n``
  line endings throughout;
* ``trickle``: one text chunk, then a ``: keep-alive`` comment every ``TRICKLE_GAP`` seconds
  forever (bytes keep arriving, so only a bound on the whole request ends it);
* ``http500``: HTTP 500 before any stream;
* ``hang``: one text chunk, then silence.

``FakeBench(hang_side_reads=True)`` makes ``GET /v1/models`` and ``GET /health`` answer only
after ``HANG_SIDE_DELAY`` seconds (long past a test's patched side timeout).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

TEXT_CHUNKS = 3
PROMPT_TOKENS = 5
MODEL_ID = "fake-model"
SLOW_DELAY = 0.3
EMPTY_FIRST_DELAY = 0.2
TRICKLE_GAP = 0.1
HANG_SIDE_DELAY = 1.0  # longer than the tests' patched side timeout, short enough to stop fast
ERROR_MESSAGE = "engine exploded"


def _sse(payload: Any) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


def _chunk(text: str, finish_reason: str | None = None) -> str:
    choice = {"index": 0, "text": text, "finish_reason": finish_reason}
    return _sse({"object": "text_completion", "model": MODEL_ID, "choices": [choice]})


def _usage(completion_tokens: int) -> str:
    usage = {
        "prompt_tokens": PROMPT_TOKENS,
        "completion_tokens": completion_tokens,
        "total_tokens": PROMPT_TOKENS + completion_tokens,
    }
    return _sse({"object": "text_completion", "model": MODEL_ID, "choices": [], "usage": usage})


async def _stream(kind: str, max_tokens: int) -> AsyncIterator[str]:
    if kind == "sse_variants":
        yield ": keep-alive\r\n\r\n"
        async for event in _stream("normal", max_tokens):
            if event.startswith("data: {"):
                event = "data:" + event[len("data: ") :]  # no space after the colon
            yield event.replace("\n", "\r\n")
        return
    if kind == "trickle":
        yield _chunk("a")
        while True:
            await asyncio.sleep(TRICKLE_GAP)
            yield ": keep-alive\n\n"
    if kind == "slow":
        await asyncio.sleep(SLOW_DELAY)
    if kind == "empty_first":
        yield _chunk("")
        await asyncio.sleep(EMPTY_FIRST_DELAY)
    if kind == "hang":
        yield _chunk("a")
        await asyncio.sleep(3600)  # cancelled when the client leaves
    if kind == "error":
        yield _chunk("a")
        yield _sse({"error": {"message": ERROR_MESSAGE, "type": "server_error", "code": "boom"}})
        yield _sse("[DONE]")
        return
    for text in "abc"[:TEXT_CHUNKS]:
        yield _chunk(text)
        if kind == "garbage" and text == "a":
            yield _sse("this is not json")
        await asyncio.sleep(0.01)  # so text arrival times differ
    yield _chunk("", "length")
    if kind != "no_usage":
        yield _usage(max_tokens - 1 if kind == "length" else max_tokens)
    if kind != "no_done":
        yield _sse("[DONE]")


class FakeBench:
    """The fake server. ``app`` is the ASGI app; the rest is what the test sets and reads.

    ``scripts`` maps a prompt to a kind. ``health`` is a list of ``/health`` answers: the n-th
    call (from 0) gets entry n, the last entry repeats; a dict is a 200 body, an int is a bare
    status code. ``bodies`` collects the JSON of every completions request, in arrival order.
    With ``hang_side_reads`` the two side endpoints (``/v1/models``, ``/health``) hang for
    ``HANG_SIDE_DELAY`` seconds before answering.
    """

    def __init__(
        self,
        scripts: dict[str, str] | None = None,
        *,
        health: list[dict[str, Any] | int] | None = None,
        hang_side_reads: bool = False,
    ) -> None:
        self.scripts = scripts or {}
        self.hang_side_reads = hang_side_reads
        self.health = health if health is not None else [{"status": "ok"}]
        self.bodies: list[dict[str, Any]] = []
        self.health_calls = 0
        self.app = Starlette(
            routes=[
                Route("/v1/completions", self._completions, methods=["POST"]),
                Route("/v1/models", self._models),
                Route("/health", self._health),
            ]
        )

    async def _completions(self, request: Request) -> Response:
        body = await request.json()
        self.bodies.append(body)
        kind = self.scripts.get(body["prompt"], "normal")
        if kind == "http500":
            return JSONResponse({"error": {"message": "internal"}}, status_code=500)
        stream = _stream(kind, body["max_tokens"])
        return StreamingResponse(stream, media_type="text/event-stream")

    async def _models(self, request: Request) -> Response:
        if self.hang_side_reads:
            await asyncio.sleep(HANG_SIDE_DELAY)
        return JSONResponse({"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})

    async def _health(self, request: Request) -> Response:
        if self.hang_side_reads:
            await asyncio.sleep(HANG_SIDE_DELAY)
        entry = self.health[min(self.health_calls, len(self.health) - 1)]
        self.health_calls += 1
        if isinstance(entry, int):
            return JSONResponse({"status": "unavailable"}, status_code=entry)
        return JSONResponse(entry)
