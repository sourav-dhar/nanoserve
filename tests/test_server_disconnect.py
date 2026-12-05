"""A client that leaves must not leak: disconnect and abort through the server (S08, Task 5).

Two clients play the other side. ``AsgiCall`` is a raw ASGI client with a chosen ``spec_version``
and scripted disconnects (``httpx.ASGITransport`` buffers the whole response and never
disconnects); ``UvicornServer`` runs the real uvicorn on a socket. uvicorn 0.55 reports ASGI
spec 2.3 and its ``send`` returns silently after a disconnect, so over a real socket a stream
ends through Starlette's ``listen_for_disconnect``; only a raw client with spec 2.4 reaches the
``OSError`` -> ``ClientDisconnect`` path.

Every test is built not to pass vacuously. Its request runs ``ignore_eos`` for ``max_tokens``
100 (a pool of 40 blocks of 3 holds 120 tokens, so the prompt is at most 21 tokens), and the
engine thread is held inside its 4th ``step`` by a ``StepGate`` until the client has left, so
the request cannot finish first. ``assert_aborted`` then checks that ``abort_request`` really
removed each live request (returned True), that no output had ``finished`` and that far fewer
than ``max_tokens`` outputs ever existed; the engine is asked only through
``run_on_engine_thread`` and must end idle (``assert_drained``) with the abort applied within
one step of being queued.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import threading

import httpx
import pytest
from starlette.requests import ClientDisconnect

from nanoserve.engine import AsyncEngine, LLMEngine, RequestGroup
from nanoserve.server import api
from tests.engine_helpers import (
    assert_drained,
    greedy,
    run_request,
    tiny_config,
    write_gate_checkpoint,
)
from tests.server_helpers import (
    AbortSpy,
    AppHandle,
    AsgiCall,
    StepGate,
    UvicornServer,
    app_client,
    parse_sse,
    poll,
    record_groups,
    tiny_app,
    wait_for_event,
    wait_until_idle,
    within,
)

pytestmark = pytest.mark.asyncio

P11, P5 = "hello world", "small"
COMPLETIONS, CHAT_PATH = "/v1/completions", "/v1/chat/completions"
GATE_STEP = 4
"""The step the engine thread is held in. ``max_num_batched_tokens`` is 7, so the 5-token prompt
``P5`` prefills in one step: steps 1 to 3 give a request using it its first three outputs."""
LONG = 100


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return write_gate_checkpoint(tmp_path_factory.mktemp("server-disconnect"), "qwen3")


def comp(prompt: str | list[str] = P5, max_tokens: int = LONG, **extra) -> dict:
    return {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        **extra,
    }


@dataclasses.dataclass
class Rig:
    """An app with its engine thread gated and its submits, aborts and body iterators recorded."""

    async_engine: AsyncEngine
    gate: StepGate
    spy: AbortSpy
    groups: list[RequestGroup]
    exited: list[bool]
    h: AppHandle | None = None

    def call(self, path: str, body: dict, **options) -> AsgiCall:
        assert self.h is not None
        return self.h.call(path, body, **options)

    async def settle(self, *aborted: RequestGroup) -> None:
        """Release the gate, wait for the engine to apply the aborts and go idle, check the pool.

        The wait for the aborts sends the engine thread no command (it only watches the spy), so
        an abort that waited for some other client message would never come and fail here.
        """
        self.gate.release.set()
        expected = sum(len(group.request_ids) for group in aborted)
        await poll(lambda: len(self.spy.calls) >= expected, 10, f"{expected} applied abort(s)")
        await wait_until_idle(self.async_engine)
        await within(10, self.async_engine.run_on_engine_thread(assert_drained))

    def assert_aborted(
        self, group: RequestGroup, max_tokens: int = LONG, *, alone: bool = True
    ) -> None:
        """Every request of ``group`` was live when aborted, within one step, far from done.

        ``alone``: nothing else ran, so no step started after the one the abort waited for.
        """
        assert group.abort_at_step is not None
        applied = {call[0]: call for call in self.spy.calls}
        # Private coupling, on purpose: ``AsyncEngine._thread`` is the engine thread, which is
        # where the abort must have run. Renaming it fails the test here, not silently.
        engine_thread = self.async_engine._thread.ident
        for request_id in group.request_ids:
            assert request_id in applied, f"abort_request never ran for {request_id}"
            _, result, thread, steps_at_apply = applied[request_id]
            assert result is True  # live when the engine thread applied the abort
            assert thread == engine_thread
            assert steps_at_apply <= group.abort_at_step + 1
            outputs = [o for o in self.gate.outputs if o.request_id == request_id]
            assert outputs, "the request never produced an output: the test would be vacuous"
            assert not any(o.finished for o in outputs)
            assert len(outputs) < max_tokens
        if alone:
            assert self.async_engine.steps_started <= group.abort_at_step + 1


def track_event_stream(monkeypatch) -> list[bool]:
    """Make ``api._event_stream`` append True to the returned list when a stream generator exits."""
    exited: list[bool] = []
    real = api._event_stream

    def tracked(*args, **kwargs):
        async def stream():
            try:
                async with contextlib.aclosing(real(*args, **kwargs)) as events:
                    async for event in events:
                        yield event
            finally:
                exited.append(True)

        return stream()

    monkeypatch.setattr(api, "_event_stream", tracked)
    return exited


def instrument(async_engine: AsyncEngine, gate: StepGate, exited: list[bool]) -> Rig:
    return Rig(async_engine, gate, AbortSpy(async_engine), record_groups(async_engine), exited)


@contextlib.asynccontextmanager
async def rig(ckpt, monkeypatch, *, gate_at: int = GATE_STEP):
    """The app over the tiny engine, step ``gate_at`` held, every submit and abort recorded."""
    exited = track_event_stream(monkeypatch)
    async with app_client(ckpt, raise_app_exceptions=False) as h:
        # The engine thread is idle (nothing submitted yet), so patching its engine is safe.
        r = instrument(h.async_engine, StepGate(h.engine, at=gate_at), exited)
        r.h = h
        try:
            yield r
        finally:
            r.gate.release.set()


def sse_events(call: AsgiCall) -> list[dict]:
    """The JSON events a call has been sent so far (a cut stream has no ``[DONE]``)."""
    text = b"".join(m["body"] for m in call.body_messages).decode()
    assert text.endswith("\n\n"), text[-30:]
    events = [raw[len("data: ") :] for raw in text[:-2].split("\n\n")]
    return [json.loads(e) for e in events if e != "[DONE]"]


# --- the roadmap gate -----------------------------------------------------------------------


async def test_disconnect_frees_blocks(ckpt, monkeypatch):
    """Spec 2.3, as under uvicorn: three chunks read, then ``http.disconnect``."""
    stream = comp(stream=True)
    async with (
        rig(ckpt, monkeypatch) as r,
        r.call(COMPLETIONS, stream, disconnect_after_body_messages=3) as call,
    ):
        assert await call.wait_done() is None  # the response returned, it did not crash
        assert call.status == 200
        chunks = sse_events(call)
        assert len(chunks) == 3
        assert all(c["choices"][0]["finish_reason"] is None for c in chunks)
        (group,) = r.groups
        assert group.abort_at_step in (3, GATE_STEP)  # queued while step 3 or 4 ran
        assert r.exited == [True]  # the body iterator is gone, its finally has run
        await r.settle(group)
        r.assert_aborted(group)


async def test_disconnect_frees_blocks_over_a_real_socket(ckpt, monkeypatch):
    """A real uvicorn and httpx: the client closes the response after three chunks."""
    exited = track_event_stream(monkeypatch)
    gates: list[StepGate] = []
    app, _ = tiny_app(ckpt, prepare=lambda engine: gates.append(StepGate(engine, at=GATE_STEP)))
    versions: list[str] = []

    async def watched(scope, receive, send):
        if scope["type"] == "http":
            versions.append(scope["asgi"]["spec_version"])
        await app(scope, receive, send)

    with UvicornServer(watched) as server:
        r = instrument(app.state.async_engine, gates[0], exited)
        try:
            async with (
                httpx.AsyncClient(timeout=30) as client,
                client.stream("POST", server.url + COMPLETIONS, json=comp(stream=True)) as response,
            ):
                assert response.status_code == 200
                text = ""
                async for piece in response.aiter_text():
                    text += piece
                    if text.count("\n\n") >= 3:
                        break
            # The response is closed, so the socket is gone while the engine is held in step 4.
            await poll(
                lambda: bool(r.groups) and r.groups[0].abort_at_step is not None, 20, "abort"
            )
            (group,) = r.groups
            await r.settle(group)
            r.assert_aborted(group)
            assert exited == [True]
        finally:
            gates[0].release.set()  # a failure above must not leave the engine thread held
    assert versions == ["2.3"], "uvicorn changed its ASGI spec_version: the premise is gone"


# --- before the first chunk -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("client", "iterator_ran", "abort_steps", "outcome"),
    [
        # uvicorn's path: the app returns cleanly, and the abort is queued while step 1 is held.
        pytest.param({"spec_version": "2.3"}, True, (1,), None, id="disconnect-2.3"),
        # The first send fails before the body iterator was ever started: nothing to unwind. The
        # failure can come before the engine thread entered step 1, so the abort may be queued at
        # step 0; the app ends with ClientDisconnect (Starlette's name for a failed send on 2.4).
        pytest.param(
            {"spec_version": "2.4", "fail_send_at": 1},
            False,
            (0, 1),
            ClientDisconnect,
            id="send-raises-2.4",
        ),
    ],
)
async def test_abort_before_first_chunk(
    ckpt, monkeypatch, client, iterator_ran, abort_steps, outcome
):
    """The client is gone before any chunk: a disconnect (2.3) or a failing first send (2.4)."""
    async with (
        rig(ckpt, monkeypatch, gate_at=1) as r,
        r.call(COMPLETIONS, comp(stream=True), **client) as call,
    ):
        await wait_for_event(r.gate.reached)  # the request is in the engine, no step ran
        assert call.body_messages == []
        call.disconnect()  # for 2.4 the failing send already ended it
        error = await call.wait_done()
        if outcome is None:
            assert error is None
        else:
            assert isinstance(error, outcome), repr(error)
        assert call.body_messages == []
        (group,) = r.groups
        assert group.abort_at_step in abort_steps
        assert r.exited == ([True] if iterator_ran else [])
        await r.settle(group)
        r.assert_aborted(group)


# --- non-stream -----------------------------------------------------------------------------


async def test_nonstream_disconnect_aborts(ckpt, monkeypatch):
    """A non-stream request waits for its answer; the client leaves, the handler stops it."""
    async with rig(ckpt, monkeypatch) as r, r.call(COMPLETIONS, comp()) as call:
        await wait_for_event(r.gate.reached)  # three steps ran, the request is held
        assert call.messages == [] and not call.done
        call.disconnect()
        assert await call.wait_done() is None
        assert call.status == api.CLIENT_CLOSED_REQUEST
        (group,) = r.groups
        assert group.abort_at_step == GATE_STEP
        await r.settle(group)
        r.assert_aborted(group)
        assert r.h.async_engine.steps_started == GATE_STEP  # no step ran for it afterwards


async def test_nonstream_receive_error_is_a_500_and_aborts(ckpt, monkeypatch):
    """A failing ``receive`` is a server error, not a client that left (no false 499)."""
    async with rig(ckpt, monkeypatch) as r:
        boom = RuntimeError("receive broke")
        async with r.call(COMPLETIONS, comp(), fail_receive_with=boom) as call:
            error = await call.wait_done()
            assert call.status == 500, f"answered {call.status}, not a server error"
            assert error is boom  # ServerErrorMiddleware re-raises after answering
            (group,) = r.groups
            assert group.abort_at_step is not None
            await r.settle(group)
            applied = {call[0]: call for call in r.spy.calls}
            assert applied[group.request_ids[0]][1] is True


# --- several requests -----------------------------------------------------------------------


async def test_list_prompt_disconnect_aborts_every_choice(ckpt, monkeypatch):
    """Both prompts of one request are live; one disconnect aborts both.

    ``max_tokens`` is 40, not 100: two 100-token requests need 37 and 35 of the 40 blocks.
    """
    async with rig(ckpt, monkeypatch) as r:
        body = comp([P5, P11], 40, stream=True)
        async with r.call(COMPLETIONS, body) as call:
            await wait_for_event(r.gate.reached)
            call.disconnect()
            assert await call.wait_done() is None
            (group,) = r.groups
            assert len(group.request_ids) == 2
            assert group.abort_at_step == GATE_STEP
            await r.settle(group)
            r.assert_aborted(group, 40)
            assert sorted(c[0] for c in r.spy.calls) == sorted(group.request_ids)


async def test_abort_terminates_streams_of_other_clients_untouched(ckpt, monkeypatch):
    """One of two concurrent streams disconnects; the other is exactly its solo run.

    Each asks for 40 tokens, not 100: two 100-token requests need 39 blocks each of the 40, so
    they would preempt each other, and this test is about the abort, not the scheduler.
    """
    solo_engine = LLMEngine(tiny_config(ckpt))
    solo_ids = solo_engine.tokenizer.encode(P11)
    solo = run_request(solo_engine, solo_ids, greedy(40, ignore_eos=True))
    expected = "".join(o.delta_text for o in solo)
    assert len(solo) == 40 and solo[-1].finished

    async with rig(ckpt, monkeypatch) as r:
        # A submit is handled by the engine thread between steps, so with the thread held in a
        # step the second client could never get in. Hold the thread before any step instead,
        # let both submits queue up, and release: both requests start together.
        entered, hold = threading.Event(), threading.Event()

        def hold_engine(engine):
            entered.set()
            hold.wait(15)

        holding = asyncio.ensure_future(r.async_engine.run_on_engine_thread(hold_engine))
        await wait_for_event(entered)
        try:
            async with (
                r.call(COMPLETIONS, comp(P5, 40, stream=True)) as leaver,
                r.call(COMPLETIONS, comp(P11, 40, stream=True)) as stayer,
            ):
                # Private coupling, on purpose: ``AsyncEngine._queue`` is its command queue, and
                # a submit waits there while the thread is held. Renaming it fails the test here.
                await poll(lambda: r.async_engine._queue.qsize() == 2, 20, "two queued submits")
                hold.set()
                await within(10, holding)
                await wait_for_event(r.gate.reached)  # both requests have run three steps
                gone, kept = sorted(r.groups, key=lambda group: group.prompt_tokens)
                assert (gone.prompt_tokens, kept.prompt_tokens) == ((5,), (11,))
                leaver.disconnect()
                assert await leaver.wait_done() is None
                assert gone.abort_at_step == GATE_STEP
                r.gate.release.set()
                assert await stayer.wait_done() is None
                events = parse_sse(b"".join(m["body"] for m in stayer.body_messages).decode())
                chunks = [e for e in events if isinstance(e, dict)]
                assert "".join(c["choices"][0]["text"] for c in chunks) == expected
                assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        finally:
            hold.set()  # a failure above must not leave the engine thread held
        await r.settle(gone)
        r.assert_aborted(gone, 40, alone=False)
        assert r.exited == [True, True]  # both body iterators ended
        # The survivor was never aborted in the engine: it finished on its own.
        assert [c[0] for c in r.spy.calls] == list(gone.request_ids)
        finished = [o for o in r.gate.outputs if o.request_id == kept.request_ids[0]]
        assert len(finished) == 40 and finished[-1].finished
