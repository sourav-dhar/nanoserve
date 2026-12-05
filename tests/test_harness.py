"""The load generator: arrival schedule, one streamed request, and the /health poller (S09, Task 6).

Every await runs under ``within``. The fake server of ``tests/bench_helpers.py`` runs under a
real uvicorn on a socket, scripted per prompt, so each failure kind (no usage, error event, HTTP
500, hang, wrong length) is a stream a real server could send. One test drives the real tiny
server on CPU. The ``max_tokens`` of the fake-server tests is 7 and the fake streams 3 text
chunks, so a count taken from chunks would differ from the usage count.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import socket
import time

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from bench import harness
from bench.harness import arrival_offsets, one_request, read_health, run_point, served_model
from bench.metrics import RequestRecord
from bench.workloads.sharegpt import WorkItem
from nanoserve.utils.timing import now
from tests.bench_helpers import (
    ERROR_MESSAGE,
    MODEL_ID,
    PROMPT_TOKENS,
    SLOW_DELAY,
    TEXT_CHUNKS,
    FakeBench,
)
from tests.engine_helpers import write_gate_checkpoint
from tests.server_helpers import StepGate, UvicornServer, tiny_app, within

pytestmark = pytest.mark.asyncio

MAX_TOKENS = 7
TIMEOUT = 30.0
POINT = {"temperature": 0.0, "request_timeout": TIMEOUT, "health_interval": 0.02}


def item(prompt: str, max_tokens: int = MAX_TOKENS) -> WorkItem:
    return WorkItem(prompt=prompt, prompt_len=PROMPT_TOKENS, max_tokens=max_tokens)


async def send_one(
    fake: FakeBench, prompt: str = "p", *, request_timeout: float = TIMEOUT, url: str | None = None
) -> RequestRecord:
    """One request through a real uvicorn serving ``fake`` (or to ``url``)."""
    with UvicornServer(fake.app) as server:
        async with httpx.AsyncClient(timeout=httpx.Timeout(request_timeout)) as client:
            return await within(
                request_timeout + 10,
                one_request(
                    client,
                    url or server.url,
                    MODEL_ID,
                    item(prompt),
                    scheduled_time=now(),
                    temperature=0.0,
                    request_timeout=request_timeout,
                ),
            )


def assert_failed(record: RequestRecord, reason: str) -> None:
    assert not record.ok
    assert record.failure_reason() == reason
    assert record.end_time is not None  # the client always says when it stopped waiting


# --- the arrival schedule ---------------------------------------------------------------------


async def test_arrival_offsets_seeded_poisson():
    rate, n = 5.0, 10_000
    offsets = arrival_offsets(n, rate, seed=3)
    assert offsets == arrival_offsets(n, rate, seed=3)
    assert offsets != arrival_offsets(n, rate, seed=4)
    assert offsets[0] > 0
    assert all(b > a for a, b in itertools.pairwise(offsets))
    # The gaps are exponential draws with mean 1/rate. The standard error of the mean of n
    # draws is (1/rate)/sqrt(n) = 0.2/100 = 0.002 here, so 5 standard errors is 0.01. The seed
    # makes the draw deterministic; the bound documents that it is not luck.
    mean_gap = offsets[-1] / n
    assert abs(mean_gap - 1 / rate) < 5 * (1 / rate) / math.sqrt(n)


@pytest.mark.parametrize("rate", [0.0, -1.0, math.nan])
async def test_arrival_offsets_rejects_a_bad_rate(rate):
    with pytest.raises(ValueError, match="rate"):
        arrival_offsets(3, rate, seed=1)


async def test_inf_rate_sends_at_once():
    assert arrival_offsets(4, math.inf, seed=1) == [0.0] * 4
    fake = FakeBench({"s": "slow"})
    with UvicornServer(fake.app) as server:
        records, _ = await within(
            TIMEOUT,
            run_point(server.url, MODEL_ID, [item("s")] * 4, rate=math.inf, seed=1, **POINT),
        )
    assert len({r.scheduled_time for r in records}) == 1  # one schedule slot for all
    # They were all in flight together: the last send came before the first end.
    assert max(r.send_time for r in records) < min(r.end_time for r in records)
    assert all(r.ok for r in records)


async def test_schedule_is_absolute_when_the_client_stalls(monkeypatch):
    """A stall of the client's loop must not push the later sends back.

    The first request blocks the event loop for 0.3 s (a saturated client). With targets at
    start + offset, the later items are sent as soon as the loop is free and the last one is on
    time; a schedule built from gaps after each send would carry the stall into every later send.
    """
    offsets = [0.0, 0.1, 0.2, 0.3, 0.4]
    monkeypatch.setattr(harness, "arrival_offsets", lambda n, rate, seed: offsets)
    calls: list[RequestRecord] = []

    async def fake_one_request(client, base_url, model, work, *, scheduled_time, **kwargs):
        sent = now()
        if not calls:
            time.sleep(0.3)  # noqa: ASYNC251 - blocks the loop, as a client stuck in CPU work would
        record = RequestRecord(
            max_tokens=work.max_tokens,
            send_time=sent,
            scheduled_time=scheduled_time,
            first_text_time=None,
            text_times=[],
            end_time=now(),
            done=True,
            prompt_tokens=1,
            completion_tokens=work.max_tokens,
            error=None,
        )
        calls.append(record)
        return record

    monkeypatch.setattr(harness, "one_request", fake_one_request)
    records, _ = await within(
        TIMEOUT,
        run_point("http://127.0.0.1:1", MODEL_ID, [item("x")] * 5, rate=1.0, seed=1, **POINT),
    )
    lags = {r.scheduled_time: r.send_time - r.scheduled_time for r in records}
    assert lags[min(lags)] < 0.05  # the first is on time
    assert max(lags.values()) < 0.3  # the stalled ones are late, but...
    assert lags[max(lags)] < 0.1  # ...the last one is back on schedule


# --- one request ---------------------------------------------------------------------------


async def test_request_body_is_exactly_d7():
    fake = FakeBench()
    record = await send_one(fake, "hello there")
    assert record.ok
    assert fake.bodies == [
        {
            "model": MODEL_ID,
            "prompt": "hello there",
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]
    assert type(fake.bodies[0]["temperature"]) is float  # the server's field is StrictFloat


async def test_a_normal_request_counts_tokens_from_usage():
    record = await send_one(FakeBench())
    assert record.ok and record.error is None and record.done
    assert record.prompt_tokens == PROMPT_TOKENS
    assert record.completion_tokens == MAX_TOKENS  # not TEXT_CHUNKS
    assert len(record.text_times) == TEXT_CHUNKS
    assert record.text_times == sorted(record.text_times)
    assert record.first_text_time == record.text_times[0]
    assert record.send_time <= record.first_text_time <= record.text_times[-1] <= record.end_time


async def test_missing_usage_is_a_failure():
    record = await send_one(FakeBench({"p": "no_usage"}))
    assert record.completion_tokens is None  # never the number of chunks
    assert record.prompt_tokens is None
    assert record.done
    assert_failed(record, "no usage")


async def test_missing_done_is_a_failure():
    record = await send_one(FakeBench({"p": "no_done"}))
    assert record.completion_tokens == MAX_TOKENS
    assert not record.done
    assert_failed(record, "no [DONE]")


async def test_error_event_is_a_failure():
    record = await send_one(FakeBench({"p": "error"}))
    assert record.error == ERROR_MESSAGE
    assert record.done  # the server still sent [DONE] after the error event
    assert len(record.text_times) == 1
    assert_failed(record, ERROR_MESSAGE)


async def test_http_500_is_a_failure():
    record = await send_one(FakeBench({"p": "http500"}))
    assert record.error == "http 500"
    assert record.first_text_time is None and record.text_times == []
    assert not record.done
    assert_failed(record, "http 500")


async def test_timeout_is_a_failure():
    started = now()
    record = await send_one(FakeBench({"p": "hang"}), request_timeout=0.5)
    assert record.error == "timeout"
    assert record.first_text_time is not None  # the first chunk came; the rest never did
    assert not record.done
    assert_failed(record, "timeout")
    # It stopped waiting at the timeout: end_time is set, and about 0.5 s after the send.
    assert 0.45 <= record.end_time - record.send_time < 5
    assert record.end_time - started < 10


async def test_total_timeout_bounds_a_stream_that_keeps_trickling():
    """Bytes arrive every 0.1 s, so httpx's per-read timeout (0.5 s) never fires: only the
    ``asyncio.timeout`` around the whole request ends this one."""
    record = await send_one(FakeBench({"p": "trickle"}), request_timeout=0.5)
    assert record.error == "timeout"
    assert not record.done
    assert record.end_time is not None
    assert record.end_time - record.send_time < 2


async def test_sse_variants_are_read():
    """A comment line, ``data:`` without a space and CRLF line endings are valid SSE."""
    record = await send_one(FakeBench({"p": "sse_variants"}))
    assert record.ok, record.failure_reason()
    assert len(record.text_times) == TEXT_CHUNKS
    assert record.completion_tokens == MAX_TOKENS


async def test_connection_refused_is_a_failure():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # nothing listens here once the probe closes
    record = await send_one(FakeBench(), url=f"http://127.0.0.1:{port}")
    assert record.error == "connection: ConnectError"
    assert_failed(record, "connection: ConnectError")


async def test_length_mismatch_is_a_failure():
    record = await send_one(FakeBench({"p": "length"}))
    assert record.completion_tokens == MAX_TOKENS - 1
    assert record.done and record.error is None
    assert_failed(record, "length mismatch")


async def test_a_line_that_is_not_json_is_a_failure_not_a_crash():
    record = await send_one(FakeBench({"p": "garbage"}))
    assert record.error == "malformed event"
    assert record.done
    assert_failed(record, "malformed event")


async def test_ttft_counts_first_text_chunk():
    """The fake sends an empty-text chunk at once and the first text 0.2 s later."""
    record = await send_one(FakeBench({"p": "empty_first"}))
    assert record.ok
    assert len(record.text_times) == TEXT_CHUNKS  # the empty chunk is not a text time
    assert record.ttft is not None and record.ttft >= 0.15


# --- /v1/models and /health ------------------------------------------------------------------


async def test_served_model_reads_the_first_id():
    with UvicornServer(FakeBench().app) as server:
        async with httpx.AsyncClient() as client:
            assert await within(TIMEOUT, served_model(client, server.url)) == MODEL_ID


async def test_served_model_failure_raises():
    with UvicornServer(FakeBench().app) as server:
        async with httpx.AsyncClient() as client:
            with pytest.raises(RuntimeError, match="/v1/models"):
                await within(TIMEOUT, served_model(client, server.url + "/nowhere"))


async def test_an_unexpected_exception_is_a_failed_request_not_a_crash(monkeypatch):
    async def boom(*args, **kwargs):
        raise ZeroDivisionError

    monkeypatch.setattr(harness, "_read_stream", boom)
    record = await send_one(FakeBench())
    assert record.error == "client: ZeroDivisionError"
    assert_failed(record, "client: ZeroDivisionError")


async def test_read_health_returns_the_body_or_none():
    body = {"status": "ok", "kv": {"kv_pool_used": 0.5}}
    fake = FakeBench(health=[body, 503])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    with UvicornServer(fake.app) as server:
        async with httpx.AsyncClient() as client:
            assert await within(TIMEOUT, read_health(client, server.url)) == body
            assert await within(TIMEOUT, read_health(client, server.url)) is None  # 503
            assert await within(TIMEOUT, read_health(client, dead)) is None  # refused


async def test_read_health_of_a_200_without_json_is_an_empty_dict():
    """vLLM's healthy ``/health`` is an empty 200: up, reporting nothing."""
    app = Starlette(routes=[Route("/health", lambda request: Response(b""))])
    with UvicornServer(app) as server:
        async with httpx.AsyncClient() as client:
            assert await within(TIMEOUT, read_health(client, server.url)) == {}


async def test_side_reads_that_hang_end_at_the_side_timeout(monkeypatch):
    """A hung ``/health`` is None and a hung ``/v1/models`` is a RuntimeError, not a stall."""
    monkeypatch.setattr(harness, "SIDE_TIMEOUT", 0.3)
    with UvicornServer(FakeBench(hang_side_reads=True).app) as server:
        async with httpx.AsyncClient() as client:
            start = time.perf_counter()
            assert await within(TIMEOUT, read_health(client, server.url)) is None
            with pytest.raises(RuntimeError, match="cannot read"):
                await within(TIMEOUT, served_model(client, server.url))
            assert time.perf_counter() - start < 2.0


async def test_served_model_without_a_model_raises():
    async def models(request):
        return JSONResponse({"object": "list", "data": []})

    with UvicornServer(Starlette(routes=[Route("/v1/models", models)])) as server:
        async with httpx.AsyncClient() as client:
            with pytest.raises(RuntimeError, match="no model"):
                await within(TIMEOUT, served_model(client, server.url))


NO_HEALTH = {
    "kv_pool_used_max": None,
    "kv_pool_used_mean": None,
    "kv_slot_utilization_max": None,
    "kv_slot_utilization_mean": None,
    "num_running_max": None,
    "health_samples": 0,
    "kv_before": None,
    "kv_after": None,
}


async def run_slow_point(fake: FakeBench, n: int = 3) -> tuple[list[RequestRecord], dict]:
    with UvicornServer(fake.app) as server:
        return await within(
            TIMEOUT,
            run_point(server.url, MODEL_ID, [item("s")] * n, rate=math.inf, seed=1, **POINT),
        )


async def test_health_without_kv_records_null():
    fake = FakeBench({"s": "slow"}, health=[{}])  # a server like vLLM: no "kv"
    records, summary = await run_slow_point(fake)
    assert all(r.ok for r in records)
    assert fake.health_calls >= 3  # it was polled, and the answers had no kv
    assert summary == NO_HEALTH  # null, never 0


async def test_poller_failure_records_null():
    fake = FakeBench({"s": "slow"}, health=[503])
    records, summary = await run_slow_point(fake)
    assert all(r.ok for r in records)
    assert fake.health_calls >= 3
    assert summary == NO_HEALTH


async def test_health_summary_over_the_polls():
    before = {"kv_pool_used": 0.0, "kv_slot_utilization": None, "num_running": 0}
    first = {"kv_pool_used": 0.2, "kv_slot_utilization": None, "num_running": 1}
    later = {"kv_pool_used": 0.6, "kv_slot_utilization": 0.5, "num_running": 3}
    # Call 0 is the read before the first send, call 1 the poller's first sample, every later
    # call (the other samples and the read after the last request) gets ``later``.
    fake = FakeBench({"s": "slow"}, health=[{"kv": before}, {"kv": first}, {"kv": later}])
    _, summary = await run_slow_point(fake)
    assert summary["kv_before"] == before
    assert summary["kv_after"] == later
    assert summary["health_samples"] >= 3  # SLOW_DELAY / the 0.02 s interval is about 15
    assert summary["kv_pool_used_max"] == 0.6
    assert 0.2 < summary["kv_pool_used_mean"] < 0.6  # the first sample 0.2, the others 0.6
    # The slot utilisation is averaged over the samples that have one, not counting None as 0.
    assert summary["kv_slot_utilization_max"] == 0.5
    assert summary["kv_slot_utilization_mean"] == pytest.approx(0.5)
    assert summary["num_running_max"] == 3
    assert SLOW_DELAY > 0.2  # the point lasts long enough for the poller to sample


# --- the real tiny server ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return write_gate_checkpoint(tmp_path_factory.mktemp("bench-harness"), "qwen3")


async def test_real_server_usage_counts_match_max_tokens(ckpt):
    max_tokens = 20
    gates: list[StepGate] = []
    app, _ = tiny_app(ckpt, prepare=lambda engine: gates.append(StepGate(engine, at=3)))
    (gate,) = gates
    items = [item("small", max_tokens)] * 5
    health_interval = 0.01

    async def hold_then_release() -> None:
        """Hold the engine inside its 3rd step, so the pool is in use while the poller reads."""
        await within(15, asyncio.to_thread(gate.reached.wait, 10))
        await asyncio.sleep(5 * health_interval)
        gate.release.set()

    with UvicornServer(app) as server:
        try:
            async with httpx.AsyncClient() as client:
                model = await within(TIMEOUT, served_model(client, server.url))
            (records, summary), _ = await within(
                60,
                asyncio.gather(
                    run_point(
                        server.url,
                        model,
                        items,
                        rate=math.inf,
                        seed=1,
                        temperature=0.0,
                        request_timeout=30.0,
                        health_interval=health_interval,
                    ),
                    hold_then_release(),
                ),
            )
        finally:
            gate.release.set()  # never leave the engine thread held
    assert len(records) == 5
    assert all(r.ok for r in records), [r.failure_reason() for r in records]
    assert all(r.completion_tokens == max_tokens for r in records)
    assert all(r.end_time is not None and r.done for r in records)
    assert summary["health_samples"] > 0
    assert summary["kv_pool_used_max"] > 0  # held in step 3: blocks of steps 1 and 2 are in use
    assert summary["num_running_max"] >= 1
    assert summary["kv_before"]["num_running"] == 0
    assert summary["kv_after"]["num_running"] == 0  # drained at the end
    assert summary["kv_after"]["kv_blocks_free"] == summary["kv_after"]["kv_blocks_total"]
