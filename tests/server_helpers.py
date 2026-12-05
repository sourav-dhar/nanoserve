"""Helpers for the server and async-engine tests (kept out of ``conftest.py``).

``within`` bounds every await of a test, ``tiny_async_engine`` builds the tiny CPU engine on its
own thread, ``wait_for_event`` waits for a ``threading.Event`` without blocking the loop, and
``inject_nan_row`` plants a NaN logits row (the idea of ``Spy`` in ``test_engine_pressure.py``).
``app_client`` runs the real app (lifespan included) over a tiny CPU engine behind an httpx
``ASGITransport``, and ``parse_sse`` reads a finished event stream. Note that ``ASGITransport``
returns a response only when the app finished, so a stream arrives whole.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import pathlib
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from nanoserve.engine.async_engine import AsyncEngine
from nanoserve.engine.llm_engine import LLMEngine
from tests.engine_helpers import assert_drained, tiny_config


async def within[T](seconds: float, awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` for at most ``seconds``; a timeout fails the test with a clear message."""
    scope = asyncio.timeout(seconds)
    try:
        async with scope:
            return await awaitable
    except TimeoutError:
        if scope.expired():
            pytest.fail(f"timed out after {seconds}s waiting for {awaitable!r}", pytrace=False)
        raise  # the awaited code's own TimeoutError, not ours


async def wait_for_event(event: threading.Event, seconds: float = 10.0) -> None:
    """Wait for a ``threading.Event`` off the loop; fail the test if it is not set in time."""
    was_set = await within(seconds + 2, asyncio.to_thread(event.wait, seconds))
    assert was_set, f"threading.Event not set within {seconds}s"


def tiny_async_engine(path: pathlib.Path, **config_overrides) -> AsyncEngine:
    """The tiny CPU engine of ``tiny_config(path, **config_overrides)``, wrapped and started.

    The test closes it (``await async_engine.aclose()``).
    """
    async_engine = AsyncEngine(LLMEngine(tiny_config(path, **config_overrides)))
    async_engine.start()
    return async_engine


def inject_nan_row(engine: LLMEngine, call: int, row: int = 0) -> None:
    """Make row ``row`` of the logits of the ``call``-th sampling step (from 0) NaN.

    The sampler then fails that row's request with ``finish_reason == "error"`` and samples the
    others. Patch before the first request is submitted.
    """
    real = engine.model.compute_logits
    calls = [0]

    def compute_logits(hidden, index):
        logits = real(hidden, index)
        if logits.shape[0] == 0:
            return logits
        this_call = calls[0]
        calls[0] += 1
        if this_call == call and row < logits.shape[0]:
            logits = logits.clone()
            logits[row, 3] = float("nan")
        return logits

    engine.model.compute_logits = compute_logits


@dataclasses.dataclass
class AppHandle:
    """A running app: ``client`` talks to it, ``engine`` is the ``LLMEngine`` it serves."""

    app: FastAPI
    client: httpx.AsyncClient
    engine: LLMEngine

    @property
    def async_engine(self) -> AsyncEngine:
        return self.app.state.async_engine

    async def post(self, path: str, body: dict[str, Any], seconds: float = 30.0) -> httpx.Response:
        return await within(seconds, self.client.post(path, json=body))

    async def assert_drained(self) -> None:
        """The engine ends idle with a full pool, checked on the engine thread between steps."""
        await within(10, self.async_engine.run_on_engine_thread(assert_drained))


@contextlib.asynccontextmanager
async def app_client(
    path: pathlib.Path,
    *,
    raise_app_exceptions: bool = True,
    prepare: Callable[[LLMEngine], None] | None = None,
    **config_overrides: Any,
) -> AsyncIterator[AppHandle]:
    """The real app over the tiny CPU engine of ``tiny_config(path, **config_overrides)``.

    The lifespan runs (so the ``AsyncEngine`` is started and, on exit, closed). ``prepare`` may
    patch the ``LLMEngine`` (a spy, ``inject_nan_row``) before the engine thread starts.
    ``raise_app_exceptions=False`` makes a bug in a handler an HTTP 500 instead of an exception
    in the test.
    """
    from nanoserve.server.api import create_app  # late: the api module needs this one's peers

    engine = LLMEngine(tiny_config(path, **config_overrides))
    if prepare is not None:
        prepare(engine)
    app = create_app(engine=engine)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        yield AppHandle(app, client, engine)


DONE = "[DONE]"


def parse_sse(body: str) -> list[dict[str, Any] | str]:
    """The events of a finished SSE body: dicts for JSON events, ``"[DONE]"`` for the last.

    Asserts the wire format: every event is exactly one ``data: <payload>`` line followed by a
    blank line, and ``[DONE]`` comes last and only once.
    """
    assert body.endswith("\n\n"), f"the body does not end with a blank line: {body[-40:]!r}"
    events: list[dict[str, Any] | str] = []
    for raw in body[:-2].split("\n\n"):
        assert raw.startswith("data: ") and "\n" not in raw, f"not one data line: {raw!r}"
        payload = raw[len("data: ") :]
        events.append(DONE if payload == DONE else json.loads(payload))
    assert events and events[-1] == DONE, "the stream does not end with [DONE]"
    assert DONE not in events[:-1], "[DONE] appears before the end"
    return events
