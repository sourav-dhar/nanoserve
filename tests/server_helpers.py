"""Helpers for the server and async-engine tests (kept out of ``conftest.py``).

``within`` bounds every await of a test, ``tiny_async_engine`` builds the tiny CPU engine on its
own thread, ``wait_for_event`` waits for a ``threading.Event`` without blocking the loop, and
``inject_nan_row`` plants a NaN logits row (the idea of ``Spy`` in ``test_engine_pressure.py``).
``oracle_run`` (with its ``Run``), ``comp`` and the paths and prompt they share are the helpers
of the server test modules, so that no test module imports another.
``app_client`` runs the real app (lifespan included) over a tiny CPU engine behind an httpx
``ASGITransport``, and ``parse_sse`` reads a finished event stream. Note that ``ASGITransport``
returns a response only when the app finished, so a stream arrives whole.

Disconnects need two other clients. ``AsgiCall`` is a raw ASGI client: it chooses the ASGI
``spec_version`` (uvicorn reports ``"2.3"``, so Starlette's disconnect listener is what ends a
stream; only ``"2.4"`` turns a failed ``send`` into ``ClientDisconnect``), records every message
the app sends, and can inject ``http.disconnect`` or make ``send`` raise ``OSError``.
``UvicornServer`` runs the app under a real uvicorn on a socket. ``StepGate`` and ``AbortSpy``
hold the engine thread inside a step and record the aborts the engine applies.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import pathlib
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Self

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from nanoserve.config import SamplingParams
from nanoserve.engine.async_engine import AsyncEngine, RequestGroup
from nanoserve.engine.llm_engine import LLMEngine
from nanoserve.engine.sequence import RequestOutput
from tests.engine_helpers import assert_drained, run_request, tiny_config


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


class StepGate:
    """Blocks the engine thread inside its ``at``-th ``step`` (1-based) until ``release`` is set.

    With ``fail`` the released step raises it instead of stepping. ``calls`` counts the steps
    entered and ``outputs`` collects every output the real steps returned (read it only once the
    engine is idle or the gate is held: the engine thread appends to it).
    """

    def __init__(self, engine: LLMEngine, at: int, fail: Exception | None = None) -> None:
        self.reached = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.outputs: list[RequestOutput] = []
        real = engine.step

        def step():
            self.calls += 1
            if self.calls == at:
                self.reached.set()
                if not self.release.wait(10):
                    raise AssertionError("StepGate was never released")
                if fail is not None:
                    raise fail
            outputs = real()
            self.outputs.extend(outputs)
            return outputs

        engine.step = step


class AbortSpy:
    """Records every ``abort_request``: ``(request_id, result, thread, steps_started)``."""

    def __init__(self, async_engine: AsyncEngine) -> None:
        self.calls: list[tuple[str, bool, int, int]] = []
        self.called = threading.Event()
        engine = async_engine.engine
        real = engine.abort_request

        def abort_request(request_id):
            result = real(request_id)
            self.calls.append(
                (request_id, result, threading.get_ident(), async_engine.steps_started)
            )
            self.called.set()
            return result

        engine.abort_request = abort_request


def record_groups(async_engine: AsyncEngine) -> list[RequestGroup]:
    """Make ``async_engine.submit`` append every group it returns to the returned list."""
    groups: list[RequestGroup] = []
    real = async_engine.submit

    async def submit(specs):
        group = await real(specs)
        groups.append(group)
        return group

    async_engine.submit = submit
    return groups


async def poll(condition: Callable[[], bool], seconds: float = 10.0, what: str = "condition"):
    """Wait, polling on the loop, until ``condition()`` holds; fail the test after ``seconds``."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"{what} did not hold within {seconds}s", pytrace=False)
        await asyncio.sleep(0.005)


async def wait_until_idle(async_engine: AsyncEngine, seconds: float = 20.0) -> None:
    """Wait until the engine has nothing unfinished (asked on the engine thread, between steps)."""

    async def idle() -> bool:
        return not await async_engine.run_on_engine_thread(lambda engine: engine.has_unfinished())

    async def loop() -> None:
        while not await idle():
            await asyncio.sleep(0.005)

    await within(seconds, loop())


def tiny_app(
    path: pathlib.Path,
    *,
    prepare: Callable[[LLMEngine], None] | None = None,
    **config_overrides: Any,
) -> tuple[FastAPI, LLMEngine]:
    """The app over the tiny CPU engine of ``tiny_config(path, **config_overrides)``.

    ``prepare`` may patch the ``LLMEngine`` (a spy, ``inject_nan_row``) before anything runs.
    The lifespan (which starts and closes the ``AsyncEngine``) is the caller's to run.
    """
    from nanoserve.server.api import create_app  # late: the api module needs this one's peers

    engine = LLMEngine(tiny_config(path, **config_overrides))
    if prepare is not None:
        prepare(engine)
    return create_app(engine=engine), engine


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

    def call(self, path: str, body: dict[str, Any], **options: Any) -> Self:
        """A raw ASGI POST to the app (see ``AsgiCall``); started, to be used as ``async with``."""
        return AsgiCall(self.app, path, body, **options)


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
    app, engine = tiny_app(path, prepare=prepare, **config_overrides)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        yield AppHandle(app, client, engine)


class AsgiCall:
    """One HTTP request made straight to an ASGI app, with scripted disconnects.

    ``httpx.ASGITransport`` buffers the whole response and never disconnects, and uvicorn is
    too coarse to script, so this client plays the server: it builds the scope (with the given
    ``spec_version``), delivers the JSON body, records every message the app ``send``s, and
    ends the exchange the way a test says:

    * ``disconnect()``, or ``disconnect_after_body_messages=N`` (right after the N-th
      ``http.response.body`` message was sent): later ``receive`` calls return
      ``http.disconnect``. Until then ``receive`` waits, as a server does for a live client.
    * ``fail_send_at=N``: the N-th ``send`` call (1-based, counting ``http.response.start``)
      and every later one raise ``OSError`` instead of recording, as a server whose peer is
      gone does on ASGI spec 2.4. (uvicorn 0.55 reports 2.3 and its ``send`` returns silently
      after a disconnect, so only a raw client with ``spec_version="2.4"`` reaches that path.)
    * ``fail_receive_with=exc``: the first ``receive`` after the body raises ``exc``.

    Use it as ``async with call:``; on exit the call is disconnected and, if the app still has
    not returned within the timeout, cancelled. Every wait is bounded.
    """

    def __init__(
        self,
        app: Any,
        path: str,
        body: dict[str, Any],
        *,
        spec_version: str = "2.3",
        disconnect_after_body_messages: int | None = None,
        fail_send_at: int | None = None,
        fail_receive_with: BaseException | None = None,
    ) -> None:
        self.app = app
        payload = json.dumps(body).encode()
        self._payload = payload
        self.scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": b"",
            "headers": [
                (b"host", b"test"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("test", 80),
            "state": {},
        }
        self.messages: list[dict[str, Any]] = []
        self._disconnect_after = disconnect_after_body_messages
        self._fail_send_at = fail_send_at
        self._fail_receive_with = fail_receive_with
        self._body_sent = False
        self._sends = 0
        self._send_failed = False
        self._disconnected = asyncio.Event()
        self._progress = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.error: BaseException | None = None

    # --- the server side the app talks to ---
    async def _receive(self) -> dict[str, Any]:
        if not self._body_sent:
            self._body_sent = True
            return {"type": "http.request", "body": self._payload, "more_body": False}
        if self._fail_receive_with is not None:
            raise self._fail_receive_with
        await self._disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict[str, Any]) -> None:
        self._sends += 1
        if self._send_failed or self._sends == self._fail_send_at:
            self._send_failed = True  # the peer is gone: every later send fails too
            raise OSError("the client went away")
        self.messages.append(message)
        self._progress.set()
        if self._disconnect_after is not None and len(self.body_messages) >= self._disconnect_after:
            self.disconnect()

    async def _run(self) -> None:
        try:
            await self.app(self.scope, self._receive, self._send)
        except BaseException as error:
            self.error = error
            if isinstance(error, asyncio.CancelledError):
                raise

    # --- the test side ---
    async def __aenter__(self) -> Self:
        self._task = asyncio.ensure_future(self._run())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.disconnect()
        task = self._task
        assert task is not None
        done, _ = await asyncio.wait({task}, timeout=10)
        if not done:
            task.cancel()
            await asyncio.wait({task}, timeout=5)

    def disconnect(self) -> None:
        """The client closes: ``receive`` now returns ``http.disconnect``."""
        self._disconnected.set()

    @property
    def body_messages(self) -> list[dict[str, Any]]:
        return [m for m in self.messages if m["type"] == "http.response.body"]

    @property
    def status(self) -> int | None:
        """The status of the response the app started, or None when it sent none."""
        starts = [m for m in self.messages if m["type"] == "http.response.start"]
        return starts[0]["status"] if starts else None

    @property
    def done(self) -> bool:
        return self._task is not None and self._task.done()

    async def wait_body_messages(self, count: int, seconds: float = 20.0) -> None:
        """Wait until the app has sent ``count`` body messages (stream chunks, then the end)."""
        deadline = time.monotonic() + seconds
        while len(self.body_messages) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pytest.fail(
                    f"only {len(self.body_messages)} of {count} body messages in {seconds}s",
                    pytrace=False,
                )
            self._progress.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._progress.wait(), remaining)

    async def wait_done(self, seconds: float = 20.0) -> BaseException | None:
        """Wait for the app to return; the exception it raised, or None for a clean return."""
        assert self._task is not None
        done, _ = await asyncio.wait({self._task}, timeout=seconds)
        if not done:
            pytest.fail(f"the app did not return within {seconds}s", pytrace=False)
        return self.error


class UvicornServer:
    """A real uvicorn serving ``app`` on ``127.0.0.1`` and a free port, in a daemon thread.

    ``with UvicornServer(app) as server:`` starts it (the lifespan runs, so the engine starts),
    waits until it accepts connections (``server.url``), and on exit asks it to stop and joins
    the thread, forcing the exit when it lingers; a thread that will not die fails the test.
    """

    def __init__(
        self, app: Any, *, startup_timeout: float = 60.0, shutdown_timeout: float = 20.0
    ) -> None:
        self.app = app
        self.startup_timeout = startup_timeout
        self.shutdown_timeout = shutdown_timeout
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=0,
            log_level="warning",
            lifespan="on",
            timeout_graceful_shutdown=5,
        )
        self.server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._run, name="uvicorn-test", daemon=True)
        self._error: BaseException | None = None
        self.port = 0

    def _run(self) -> None:
        try:
            self.server.run()
        except BaseException as error:  # noqa: BLE001 - SystemExit on a failed startup
            self._error = error

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Self:
        self._thread.start()
        deadline = time.monotonic() + self.startup_timeout
        while not self.server.started:
            if not self._thread.is_alive():
                raise RuntimeError(f"uvicorn exited during startup: {self._error!r}")
            if time.monotonic() > deadline:
                self.server.should_exit = self.server.force_exit = True
                raise RuntimeError(f"uvicorn did not start within {self.startup_timeout}s")
            time.sleep(0.01)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.should_exit = True
        self._thread.join(self.shutdown_timeout)
        if self._thread.is_alive():
            self.server.force_exit = True
            self._thread.join(5)
        if self._thread.is_alive():
            pytest.fail("uvicorn did not shut down", pytrace=False)


DONE = "[DONE]"
P11 = "hello world"
COMPLETIONS, CHAT_PATH = "/v1/completions", "/v1/chat/completions"


@dataclasses.dataclass
class Run:
    """What the engine itself produced for one request."""

    prompt_tokens: int
    text: str
    finish_reason: str | None
    completion_tokens: int
    deltas: list[str]
    finished: list[bool]

    @property
    def chunk_texts(self) -> list[str]:
        """The deltas the server must send: the non-empty ones and the last one."""
        return [d for d, done in zip(self.deltas, self.finished) if d or done]


def oracle_run(engine: LLMEngine, prompt: str | list[int], params: SamplingParams) -> Run:
    ids = engine.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
    outputs = run_request(engine, ids, params)
    assert outputs[-1].finished
    return Run(
        prompt_tokens=len(ids),
        text="".join(o.delta_text for o in outputs),
        finish_reason=outputs[-1].finish_reason,
        completion_tokens=outputs[-1].num_output_tokens,
        deltas=[o.delta_text for o in outputs],
        finished=[o.finished for o in outputs],
    )


def comp(prompt: str | list[str] = P11, max_tokens: int = 8, **extra) -> dict:
    """A greedy completions body that runs exactly ``max_tokens`` tokens (``ignore_eos``)."""
    return {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        **extra,
    }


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
