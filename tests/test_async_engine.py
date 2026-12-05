"""The engine thread: ``AsyncEngine`` runs the engine off the event loop and loses nothing.

Every await goes through ``within``; every ``threading.Event.wait`` of a spy has a timeout. The
engine is the tiny CPU engine of ``tiny_config`` (block size 3, 40 blocks, seed 1234), and every
request passes an explicit ``max_tokens`` that fits the pool.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import random
import threading
import time

import pytest
from jinja2.exceptions import TemplateError

from nanoserve.config import EngineConfig, SamplingParams
from nanoserve.engine import (
    AsyncEngine,
    EngineDeadError,
    EngineError,
    InvalidRequestError,
    LLMEngine,
    RequestGroup,
    RequestSpec,
)
from nanoserve.scheduler import RequestTooLargeError
from nanoserve.tokenizer import Tokenizer
from tests.engine_helpers import (
    POOL_BLOCKS,
    TABLE_CHARS,
    VOCAB_SIZE,
    assert_drained,
    greedy,
    run_request,
    tiny_config,
    write_gate_checkpoint,
)
from tests.server_helpers import (
    AbortSpy,
    StepGate,
    inject_nan_row,
    tiny_async_engine,
    wait_for_event,
    within,
)

pytestmark = pytest.mark.asyncio

P11, P17, P5 = "hello world", "the quick brown f", "small"
CHAT = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "say hi"}]


@pytest.fixture(scope="module", params=["qwen3", "gemma3"])
def gate_ckpt(request, tmp_path_factory):
    """``(arch, path)`` of a tiny checkpoint with varied greedy output (Gemma untied)."""
    arch = request.param
    return arch, write_gate_checkpoint(tmp_path_factory.mktemp(f"async-{arch}"), arch)


@pytest.fixture(scope="module")
def qwen_path(tmp_path_factory):
    return write_gate_checkpoint(tmp_path_factory.mktemp("async-qwen"), "qwen3")


@contextlib.asynccontextmanager
async def serving(path, **overrides):
    """A running tiny ``AsyncEngine``, closed on exit."""
    async_engine = tiny_async_engine(path, **overrides)
    try:
        yield async_engine
    finally:
        await within(15, async_engine.aclose())


def spec(prompt: str = P11, max_tokens: int = 8, **params) -> RequestSpec:
    return RequestSpec(greedy(max_tokens, ignore_eos=True, **params), prompt=prompt)


async def collect(group: RequestGroup) -> dict[int, list]:
    """Every output of a group by request index, in arrival order."""
    outputs: dict[int, list] = {}
    async for index, output in group:
        outputs.setdefault(index, []).append(output)
    return outputs


async def assert_engine_drained(async_engine: AsyncEngine) -> None:
    await within(10, async_engine.run_on_engine_thread(assert_drained))


async def test_stream_matches_direct_engine_run(gate_ckpt):
    _, path = gate_ckpt
    prompts, tokens = (P11, P17, P5), (10, 9, 12)
    direct = LLMEngine(tiny_config(path))
    expected = []
    for i, (prompt, m) in enumerate(zip(prompts, tokens)):
        ids = direct.tokenizer.encode(prompt)
        expected.append(run_request(direct, ids, greedy(m), request_id=f"d{i}"))

    async with serving(path) as ae:
        specs = [RequestSpec(greedy(m), prompt=p) for p, m in zip(prompts, tokens)]
        group = await within(10, ae.submit(specs))
        assert len(set(group.request_ids)) == 3
        assert group.prompt_tokens == (11, 17, 5)
        got = await within(10, collect(group))
    for index, outs in enumerate(expected):
        assert [(o.token_id, o.delta_text, o.finish_reason) for o in got[index]] == [
            (o.token_id, o.delta_text, o.finish_reason) for o in outs
        ], f"request {index}"
        assert got[index][-1].finished


async def test_engine_runs_off_the_loop_thread(qwen_path, monkeypatch):
    seen: dict[str, set[int]] = {"step": set(), "encode": set(), "template": set()}

    def record(kind, real):
        def wrapper(*args, **kwargs):
            seen[kind].add(threading.get_ident())
            return real(*args, **kwargs)

        return wrapper

    async with serving(qwen_path) as ae:
        monkeypatch.setattr(LLMEngine, "step", record("step", LLMEngine.step))
        monkeypatch.setattr(Tokenizer, "encode", record("encode", Tokenizer.encode))
        monkeypatch.setattr(
            Tokenizer, "apply_chat_template", record("template", Tokenizer.apply_chat_template)
        )
        group = await within(10, ae.submit([spec(P17, 4), RequestSpec(greedy(4), messages=CHAT)]))
        await within(10, collect(group))
        loop_thread = threading.get_ident()
        engine_thread = ae._thread.ident
    assert engine_thread != loop_thread
    for kind, idents in seen.items():
        assert idents == {engine_thread}, f"{kind} ran on {idents}, loop is {loop_thread}"


async def test_abort_is_applied_between_steps(qwen_path):
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=3)
        spy = AbortSpy(ae)
        group = await within(10, ae.submit([spec(P11, 12)]))
        await wait_for_event(gate.reached)
        group.abort()
        assert group.abort_at_step == 3 == ae.steps_started
        # The step is still running: the abort has not been applied inside it (or anywhere yet).
        assert group.request_ids[0] in ae.engine._seqs
        assert spy.calls == []
        gate.release.set()
        outputs = (await within(10, collect(group)))[0]

        assert len(spy.calls) == 1
        request_id, result, thread, steps_at_apply = spy.calls[0]
        assert request_id == group.request_ids[0]
        assert result is True  # the request was still alive when the engine thread applied it
        assert thread == ae._thread.ident != threading.get_ident()
        assert steps_at_apply <= group.abort_at_step + 1
        assert not any(o.finished for o in outputs)
        assert 0 < len(outputs) < 12
        await assert_engine_drained(ae)


async def test_abort_ends_the_stream(qwen_path):
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        group = await within(10, ae.submit([spec(P11, 100), spec(P5, 100)]))
        seen: list = []

        async def read():
            async for _, output in group:
                seen.append(output)
                if len(seen) == 2:
                    group.abort()

        await within(10, read())
        assert len(seen) >= 2
        assert not any(o.finished for o in seen)
        assert max(o.num_output_tokens for o in seen) < 100  # nowhere near the end
        # The abort really reached the engine: both requests were live and are gone.
        assert sorted((call[0], call[1]) for call in spy.calls) == sorted(
            (request_id, True) for request_id in group.request_ids
        )
        await assert_engine_drained(ae)
        assert ae.is_alive


async def test_early_exit_of_the_iterator_aborts(qwen_path):
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        group = await within(10, ae.submit([spec(P11, 100)]))
        iterator = group.__aiter__()
        await within(10, iterator.__anext__())
        await within(10, iterator.aclose())  # what a consumer that stops early does
        await wait_for_event(spy.called)
        assert [call[:2] for call in spy.calls] == [(group.request_ids[0], True)]
        assert spy.calls[0][2] == ae._thread.ident
        await assert_engine_drained(ae)


async def test_abort_after_finish_is_harmless(qwen_path):
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        group = await within(10, ae.submit([spec(P5, 3)]))
        outputs = (await within(10, collect(group)))[0]
        assert outputs[-1].finished and len(outputs) == 3
        group.abort()
        group.abort()
        await assert_engine_drained(ae)
        assert spy.calls == []  # nothing live was left to abort
        again = await within(10, ae.submit([spec(P5, 2)]))
        assert len((await within(10, collect(again)))[0]) == 2


async def test_abort_before_any_output_is_idempotent(qwen_path):
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=1)
        spy = AbortSpy(ae)
        group = await within(10, ae.submit([spec(P17, 20)]))
        await wait_for_event(gate.reached)
        group.abort()
        first = group.abort_at_step
        group.abort()
        assert group.abort_at_step == first == 1
        gate.release.set()
        assert await within(10, collect(group)) == {}
        assert [call[:2] for call in spy.calls] == [(group.request_ids[0], True)]
        await assert_engine_drained(ae)


async def test_submit_is_atomic(qwen_path):
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        ok, ok2 = spec(P11, 30), spec(P5, 30)
        oversize = spec(P11, 130)  # ceil(140 / 3) = 47 blocks > 40
        bad_stop = spec(P5, 4, stop_token_ids=[VOCAB_SIZE])
        for index, bad in enumerate((oversize, bad_stop), start=1):
            with pytest.raises(InvalidRequestError) as caught:
                await within(10, ae.submit([ok, bad, ok2]))
            if bad is oversize:
                assert isinstance(caught.value.__cause__, RequestTooLargeError)
                assert str(caught.value) == str(caught.value.__cause__)
            assert len(spy.calls) == index  # the one added request, rolled back
            assert spy.calls[-1][1] is True
            await assert_engine_drained(ae)

        await within(10, ae.run_on_engine_thread(_drop_template))
        with pytest.raises(InvalidRequestError, match="chat_template"):
            await within(10, ae.submit([ok, RequestSpec(greedy(4), messages=CHAT), ok2]))
        assert len(spy.calls) == 3
        await assert_engine_drained(ae)

        assert ae.is_alive
        group = await within(10, ae.submit([spec(P5, 3)]))
        assert len((await within(10, collect(group)))[0]) == 3


def _drop_template(engine: LLMEngine) -> None:
    engine.tokenizer.hf.chat_template = None


async def test_bad_chat_template_kwargs_are_invalid_requests(qwen_path):
    async with serving(qwen_path) as ae:
        bad = RequestSpec(greedy(4), messages=CHAT, chat_template_kwargs={"tokenize": False})
        with pytest.raises(InvalidRequestError):
            await within(10, ae.submit([spec(P5, 3), bad]))
        await assert_engine_drained(ae)


async def test_request_spec_template_kwargs_need_messages():
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        RequestSpec(greedy(3), prompt=P5, chat_template_kwargs={"enable_thinking": False})
    RequestSpec(greedy(3), messages=CHAT, chat_template_kwargs={"enable_thinking": False})


async def test_request_spec_needs_exactly_one_prompt():
    with pytest.raises(ValueError):
        RequestSpec(greedy(3))
    with pytest.raises(ValueError):
        RequestSpec(greedy(3), prompt=P5, messages=CHAT)


async def test_cancelled_submit_leaks_nothing(qwen_path):
    # (i) the submit is cancelled while the engine thread is still adding the request.
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        adding, release = threading.Event(), threading.Event()
        real_add = ae.engine.add_request

        def slow_add(*args, **kwargs):
            adding.set()
            assert release.wait(10), "slow_add was never released"
            return real_add(*args, **kwargs)

        ae.engine.add_request = slow_add
        task = asyncio.create_task(ae.submit([spec(P11, 40)]))
        await wait_for_event(adding)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await within(10, task)
        release.set()
        await wait_for_event(spy.called)
        await within(10, ae.run_on_engine_thread(lambda engine: None))
        assert [call[1] for call in spy.calls] == [True]
        await assert_engine_drained(ae)

    # (ii) the future already holds the group when the cancel arrives, in the same tick.
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        gate = StepGate(ae.engine, at=1)
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(ae.submit([spec(P11, 40)]))

        def hold_the_loop_until_resolved():
            # The engine thread has queued the resolution behind this callback (it reached its
            # first step, which comes after it); cancel after it, before the task resumes.
            assert gate.reached.wait(10)
            loop.call_soon(task.cancel)

        loop.call_soon(hold_the_loop_until_resolved)
        with pytest.raises(asyncio.CancelledError):
            await within(10, task)
        gate.release.set()
        await within(10, ae.run_on_engine_thread(lambda engine: None))
        assert [call[1] for call in spy.calls] == [True]
        await assert_engine_drained(ae)


async def test_non_value_error_on_add_fails_only_that_submit(qwen_path):
    async with serving(qwen_path) as ae:
        spy = AbortSpy(ae)
        real_add = ae.engine.add_request

        def add_request(*args, **kwargs):
            if kwargs.get("prompt") == "boom":
                raise TypeError("tokenizer fault")
            return real_add(*args, **kwargs)

        ae.engine.add_request = add_request
        with pytest.raises(TypeError, match="tokenizer fault") as caught:
            await within(10, ae.submit([spec(P11, 30), spec("boom", 4)]))
        assert not isinstance(caught.value, InvalidRequestError)
        assert [call[1] for call in spy.calls] == [True]
        await assert_engine_drained(ae)
        assert ae.is_alive
        group = await within(10, ae.submit([spec(P5, 3)]))
        assert len((await within(10, collect(group)))[0]) == 3


async def test_chat_spec_uses_template_ids(gate_ckpt):
    _, path = gate_ckpt
    expected = len(Tokenizer(str(path)).apply_chat_template(CHAT))
    async with serving(path) as ae:
        group = await within(
            10, ae.submit([RequestSpec(greedy(3, ignore_eos=True), messages=CHAT)])
        )
        assert group.prompt_tokens == (expected,)
        assert len((await within(10, collect(group)))[0]) == 3


async def test_engine_failure_ends_every_stream(qwen_path):
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=3, fail=EngineError("scheduler bug"))
        groups = [
            await within(10, ae.submit([spec(P11, 40)])),
            await within(10, ae.submit([spec(P17, 40), spec(P5, 40)])),
        ]
        readers = [asyncio.create_task(collect(group)) for group in groups]
        await wait_for_event(gate.reached)
        pending = asyncio.create_task(ae.submit([spec(P5, 4)]))  # queued behind the stuck step
        await asyncio.sleep(0.05)
        gate.release.set()
        for reader in readers:
            with pytest.raises(EngineDeadError) as caught:
                await within(10, reader)
            assert isinstance(caught.value.__cause__, EngineError)
        with pytest.raises(EngineDeadError):
            await within(10, pending)
        with pytest.raises(EngineDeadError):
            await within(10, ae.submit([spec(P5, 4)]))
        with pytest.raises(EngineDeadError):
            await within(10, ae.run_on_engine_thread(lambda engine: None))
        assert not ae.is_alive
        await within(10, asyncio.to_thread(ae._thread.join, 10))
        assert not ae._thread.is_alive()


async def test_stop_ends_streams_and_rejects_submits(qwen_path):
    async with serving(qwen_path) as ae:
        groups = [
            await within(10, ae.submit([spec(P11, 100)])),
            await within(10, ae.submit([spec(P17, 100), spec(P5, 100)])),
        ]
        first_outputs = asyncio.Event()

        async def read(group):
            outputs = []
            async for _, output in group:
                outputs.append(output)
                first_outputs.set()
            return outputs

        readers = [asyncio.create_task(read(group)) for group in groups]
        await within(10, first_outputs.wait())
        await within(15, ae.aclose())
        for reader in readers:
            # R5: a stopped engine is an error, never a silently truncated stream.
            with pytest.raises(EngineDeadError, match="the engine is stopped"):
                await within(10, reader)
        with pytest.raises(EngineDeadError):
            await within(10, ae.submit([spec(P5, 4)]))
        assert not ae.is_alive
        await within(15, ae.aclose())  # a second close is fine
        assert_drained(ae.engine)


async def wait_queued(ae: AsyncEngine, count: int) -> None:
    """Wait until ``count`` commands wait in the engine's queue (the thread is gated)."""

    async def poll():
        while ae._queue.qsize() < count:
            await asyncio.sleep(0.002)

    await within(10, poll())


async def test_pending_submit_fails_on_clean_stop(qwen_path):
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=1)
        live = await within(10, ae.submit([spec(P11, 40)]))
        await wait_for_event(gate.reached)
        pending = asyncio.create_task(ae.submit([spec(P5, 4)]))  # queued behind the stuck step
        call = asyncio.create_task(ae.run_on_engine_thread(lambda engine: "ran"))
        await wait_queued(ae, 2)
        closer = asyncio.create_task(ae.aclose())

        async def closed() -> None:
            while not ae._closed:
                await asyncio.sleep(0.002)

        await within(10, closed())
        gate.release.set()
        with pytest.raises(EngineDeadError, match="the engine is stopped"):
            await within(10, pending)
        with pytest.raises(EngineDeadError, match="the engine is stopped"):
            await within(10, call)
        await within(15, closer)
        with pytest.raises(EngineDeadError, match="the engine is stopped"):
            await within(10, collect(live))
        assert_drained(ae.engine)  # nothing was added by the pending submit


class Boom(BaseException):
    """Not an ``Exception``: what ``SystemExit`` or ``pytest.fail`` inside a call would be."""


async def test_base_exception_in_a_command_fails_the_rest_of_the_batch(qwen_path):
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=1)
        live = await within(10, ae.submit([spec(P11, 40)]))
        await wait_for_event(gate.reached)

        def explode(engine):
            raise Boom("fn died")

        call = asyncio.create_task(ae.run_on_engine_thread(explode))
        await wait_queued(ae, 1)
        pending = asyncio.create_task(ae.submit([spec(P5, 4)]))
        await wait_queued(ae, 2)  # both are in the same batch, the call first
        gate.release.set()
        for task in (call, pending):
            with pytest.raises(EngineDeadError) as caught:
                await within(10, task)
            assert isinstance(caught.value.__cause__, Boom)
        with pytest.raises(EngineDeadError):
            await within(10, collect(live))
        await within(10, asyncio.to_thread(ae._thread.join, 10))
        assert not ae.is_alive


async def test_template_error_is_an_invalid_request(qwen_path):
    async with serving(qwen_path) as ae:
        await within(10, ae.run_on_engine_thread(_raising_template))
        with pytest.raises(InvalidRequestError, match="no such thing") as caught:
            await within(10, ae.submit([spec(P5, 3), RequestSpec(greedy(3), messages=CHAT)]))
        assert isinstance(caught.value.__cause__, TemplateError)
        await assert_engine_drained(ae)


def _raising_template(engine: LLMEngine) -> None:
    engine.tokenizer.hf.chat_template = "{{ raise_exception('no such thing') }}"


async def test_stop_before_start_and_double_start(qwen_path):
    ae = AsyncEngine(LLMEngine(tiny_config(qwen_path)))
    await within(10, ae.aclose())
    with pytest.raises(EngineDeadError):
        await within(10, ae.submit([spec(P5, 4)]))
    async with serving(qwen_path) as running:
        with pytest.raises(RuntimeError):
            running.start()
        assert running.model_name == str(qwen_path)


async def test_closed_loop_aborts_requests(qwen_path):
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=2)
        spy = AbortSpy(ae)

        def submit_on_a_loop_that_then_closes():
            other = asyncio.new_event_loop()
            try:
                return other.run_until_complete(ae.submit([spec(P11, 40), spec(P5, 40)]))
            finally:
                other.close()

        group = await within(10, asyncio.to_thread(submit_on_a_loop_that_then_closes))
        await wait_for_event(gate.reached)
        gate.release.set()
        await wait_for_event(spy.called)
        await within(10, ae.run_on_engine_thread(lambda engine: None))
        assert sorted(call[0] for call in spy.calls) == sorted(group.request_ids)
        assert all(call[1] for call in spy.calls)
        assert ae.is_alive  # nothing escaped the thread
        await assert_engine_drained(ae)
        again = await within(10, ae.submit([spec(P5, 3)]))
        assert len((await within(10, collect(again)))[0]) == 3


async def test_error_finish_is_an_ordinary_output(qwen_path):
    async with serving(qwen_path) as ae:
        inject_nan_row(ae.engine, call=3, row=0)
        group = await within(10, ae.submit([spec(P11, 10), spec(P17, 10), spec(P5, 10)]))
        got = await within(10, collect(group))
        reasons = {i: outs[-1].finish_reason for i, outs in got.items()}
        assert sorted(reasons.values()).count("error") == 1, reasons
        assert [r for r in reasons.values() if r != "error"] == ["length", "length"]
        (failed,) = (outs for outs in got.values() if outs[-1].finish_reason == "error")
        assert failed[-1].token_id is None and failed[-1].finished
        assert ae.is_alive
        await assert_engine_drained(ae)
        again = await within(10, ae.submit([spec(P5, 3)]))
        assert len((await within(10, collect(again)))[0]) == 3


# --- Review Focus 4: random interleavings ----------------------------------------------------


def _text(rng: random.Random, low: int, high: int) -> str:
    return "".join(rng.choice(TABLE_CHARS) for _ in range(rng.randint(low, high)))


def _random_spec(rng: random.Random, *, long: bool = False) -> tuple[RequestSpec, bool]:
    """A random spec and whether it is oversize (the engine refuses it).

    A ``long`` spec cannot finish before its client aborts it: 100 tokens with ``ignore_eos``
    and a short prompt (8 + 99 tokens = 36 blocks of the 40-block pool).
    """
    if long:
        params = SamplingParams(
            max_tokens=100,
            temperature=0.0 if rng.random() < 0.5 else 0.8,
            top_k=rng.choice([-1, 5]),
            seed=rng.choice([None, 0, 31337]),
            ignore_eos=True,
        )
        return RequestSpec(params, prompt=_text(rng, 3, 8)), False
    oversize = rng.random() < 0.06
    params = SamplingParams(
        max_tokens=500 if oversize else rng.randint(1, 10),
        temperature=0.0 if rng.random() < 0.4 else rng.choice([0.7, 1.0]),
        top_k=rng.choice([-1, 5]),
        seed=rng.choice([None, None, 0, 31337]),
        stop=[_text(rng, 1, 2) for _ in range(rng.randint(0, 2))],
        stop_token_ids=[rng.randrange(VOCAB_SIZE)] if rng.random() < 0.3 else [],
        ignore_eos=rng.random() < 0.3,
    )
    if rng.random() < 0.3:
        return RequestSpec(
            params, messages=[{"role": "user", "content": _text(rng, 1, 8)}]
        ), oversize
    return RequestSpec(params, prompt=_text(rng, 3, 17)), oversize


async def _client(
    ae: AsyncEngine,
    specs: list[RequestSpec],
    *,
    oversize: bool,
    mode: str,
    stop_at: int,
    delay: float,
    long_ids: list[str],
) -> None:
    """Submit, then stream per ``mode``; ``long_ids`` collects the ids that must be aborted."""
    await asyncio.sleep(delay)
    try:
        group = await within(10, ae.submit(specs))
    except InvalidRequestError:
        assert oversize
        return
    assert not oversize
    if mode != "finish":
        long_ids.extend(group.request_ids)
    seen = []
    iterator = group.__aiter__()
    async with contextlib.aclosing(iterator):
        async for _, output in iterator:
            seen.append(output)
            if len(seen) == stop_at and mode in ("abort", "abort-and-break"):
                group.abort()
            if len(seen) == stop_at and mode in ("break", "abort-and-break"):
                break
    group.abort()  # idempotent; also after the stream ended
    if mode != "finish":  # an aborted request never runs to its length
        assert not any(o.finished for o in seen), [o.finish_reason for o in seen if o.finished]


async def _run_case(case: int, path) -> None:
    rng = random.Random(case)
    async with serving(
        path, max_num_seqs=rng.randint(1, 4), max_num_batched_tokens=rng.randint(4, 9)
    ) as ae:
        spy = AbortSpy(ae)
        long_ids: list[str] = []
        clients = []
        for _ in range(rng.randint(1, 6)):
            mode = rng.choice(["finish", "abort", "break", "abort-and-break"])
            drawn = [_random_spec(rng, long=mode != "finish") for _ in range(rng.randint(1, 3))]
            task = asyncio.create_task(
                _client(
                    ae,
                    [spec for spec, _ in drawn],
                    oversize=any(oversize for _, oversize in drawn),
                    mode=mode,
                    stop_at=rng.randint(1, 6),
                    delay=rng.random() * 0.01,
                    long_ids=long_ids,
                )
            )
            clients.append(task)
            if rng.random() < 0.3:  # a disconnect at a random awaited point
                asyncio.get_running_loop().call_later(rng.random() * 0.03, task.cancel)
        results = await within(10, asyncio.gather(*clients, return_exceptions=True))
        for result in results:
            assert result is None or isinstance(result, asyncio.CancelledError), repr(result)

        async def until_idle():
            while await ae.run_on_engine_thread(lambda engine: engine.has_unfinished()):
                await asyncio.sleep(0.002)

        await within(10, until_idle())
        await assert_engine_drained(ae)
        # Every request that could not have finished was ended by an abort the engine applied
        # (a lost abort would let it run to length, which until_idle alone would not notice).
        aborted = {request_id for request_id, result, *_ in spy.calls if result}
        assert set(long_ids) <= aborted, sorted(set(long_ids) - aborted)
        engine = ae.engine
    assert_drained(engine, POOL_BLOCKS)
    assert engine.generators.num_cached == 0


@pytest.mark.parametrize("case", range(25))
async def test_random_interleavings_leak_nothing(qwen_path, case):
    try:
        await _run_case(case, qwen_path)
    except BaseException as error:
        if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)):
            raise
        raise AssertionError(f"random interleaving case {case} failed: {error!r}") from error


# --- stats and engine_info (S09 D1, D2) ---------------------------------------------------------


async def test_stats_snapshot_published_by_engine_thread(qwen_path):
    async with serving(qwen_path) as ae:
        idle = ae.stats
        assert idle.kv_blocks_free == idle.kv_blocks_total and idle.num_running == 0
        # at=2 holds the engine at the start of step 2, so step 1 has run and published.
        gate = StepGate(ae.engine, at=2)
        group = await within(10, ae.submit([spec(P11, 8)]))
        try:
            await wait_for_event(gate.reached)
            held = ae.stats
            assert held.kv_blocks_free < held.kv_blocks_total
            assert held.num_running == 1 and held.num_steps == 1
            assert held is ae.stats  # one reference, not rebuilt on every read
            # Make the engine thread slow to publish the snapshot of the finishing step (the engine
            # is drained then). Delivering that step's outputs first would let the stream end while
            # the old snapshot is still the latest.
            real_stats = ae.engine.stats

            def slow_when_drained():
                if not ae.engine.has_unfinished():
                    time.sleep(0.3)
                return real_stats()

            ae.engine.stats = slow_when_drained
        finally:
            gate.release.set()
        got = await within(10, collect(group))
        assert got[0][-1].finished
        # No waiting and no polling: the final snapshot was published before the finishing
        # step's outputs were delivered, so a client that saw the end never reads older stats.
        done = ae.stats
        assert done.kv_blocks_free == done.kv_blocks_total
        assert done.num_running == 0 and done.num_steps == gate.calls


async def test_stats_published_after_a_command_batch(qwen_path):
    """A submit is visible in ``stats`` while the engine is held at the start of step 1."""
    async with serving(qwen_path) as ae:
        gate = StepGate(ae.engine, at=1)
        group = await within(10, ae.submit([spec(P11, 4)]))
        try:
            await wait_for_event(gate.reached)
            queued = ae.stats
            assert queued.num_waiting == 1 and queued.num_running == 0 and queued.num_steps == 0
        finally:
            gate.release.set()
        await within(10, collect(group))


async def test_stats_reads_no_engine_state_from_loop(qwen_path):
    async with serving(qwen_path) as ae:
        callers: list[int] = []
        real = ae.engine.stats

        def spy():
            callers.append(threading.get_ident())
            return real()

        ae.engine.stats = spy
        loop_thread = threading.get_ident()
        for _ in range(100):
            assert ae.stats is not None
        assert loop_thread not in callers
        # The engine thread does call it (an engine command makes it publish). The result of a
        # command reaches the loop before that batch's publish, so a second command is the
        # barrier: the thread handles it only after the first iteration, publish included.
        await within(10, ae.run_on_engine_thread(lambda engine: None))
        await within(10, ae.run_on_engine_thread(lambda engine: None))
        assert callers and loop_thread not in callers


async def test_engine_info_keys(qwen_path):
    async with serving(qwen_path) as ae:
        info = ae.engine_info
        expected = {f.name for f in dataclasses.fields(EngineConfig)} | {"kv_budget_bytes"}
        assert set(info) == expected
        assert info["kv_budget_bytes"] == ae.engine.kv_budget_bytes
        assert info["dtype"] == str(ae.engine.config.dtype)
        assert info["block_size"] == ae.engine.config.block_size
        assert info["model"] == ae.engine.config.model
        assert json.loads(json.dumps(info, allow_nan=False)) == info


async def test_engine_info_is_a_copy(qwen_path):
    async with serving(qwen_path) as ae:
        ae.engine_info["block_size"] = -1
        assert ae.engine_info["block_size"] == ae.engine.config.block_size
