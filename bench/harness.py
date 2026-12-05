"""The load generator: one sweep point of open-loop requests against a running server.

``run_point`` sends every item of a point at its scheduled time (Poisson arrivals at a request
rate, or all at once for an infinite rate), one task per request, and returns one
``RequestRecord`` per request plus a summary of what ``GET /health`` said while the point ran.
Times come from ``nanoserve.utils.timing.now()``, the clock the engine's own timers use.

What a request records (S09 plan D7, D8, D12):

* The body is exactly ``model``, ``prompt``, ``max_tokens``, ``temperature``, ``ignore_eos``,
  ``stream`` and ``stream_options``, so vLLM and this server do identical work.
* Token counts come only from the ``usage`` chunk. A chunk can hold more than one token, so
  chunks are never counted as tokens; a stream without ``usage`` has ``completion_tokens`` None.
* ``first_text_time`` is the arrival of the first chunk whose text is non-empty; ``text_times``
  has every such chunk. ``done`` is true only when ``[DONE]`` arrived.
* ``end_time`` is when the client stopped waiting, set on every path (``[DONE]``, an error, a
  timeout, a dropped connection, a cancel), so a failed request still ends the point's duration.
* ``error`` is None or a short reason: the message of an ``error`` event, ``"http <status>"``,
  ``"timeout"``, ``"connection: <exception class>"`` or ``"malformed event"``.

The schedule is absolute: request i is sent at ``start + offsets[i]``, so a client that falls
behind sends late requests at once instead of stretching the whole schedule (the lag is visible
as ``send_time - scheduled_time``).
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from typing import Any

import httpx

from bench.metrics import RequestRecord
from bench.workloads.sharegpt import WorkItem
from nanoserve.utils.timing import now

# The timeout of the ``/v1/models`` and ``/health`` reads. A chosen value, not measured: both
# answer at once on a healthy server, and neither may borrow the (much longer) request timeout.
SIDE_TIMEOUT = 5.0
# How much of an ``error`` event's message is kept as the request's error string. A chosen value.
MAX_ERROR_CHARS = 100
# Connections beyond one per request, for the ``/health`` poller. A chosen headroom.
POOL_HEADROOM = 8


def arrival_offsets(n: int, rate: float, seed: int) -> list[float]:
    """Seconds after the point's start at which each of ``n`` requests is sent.

    The gaps are exponential draws with mean ``1 / rate`` from ``random.Random(seed)`` (a Poisson
    process), summed; the same seed gives the same schedule. An infinite rate sends every request
    at 0.0 (all at once).
    """
    if not rate > 0:  # also rejects nan
        raise ValueError(f"rate must be positive, got {rate}")
    if math.isinf(rate):
        return [0.0] * n
    rng = random.Random(seed)
    offsets: list[float] = []
    elapsed = 0.0
    for _ in range(n):
        elapsed += rng.expovariate(rate)
        offsets.append(elapsed)
    return offsets


async def served_model(client: httpx.AsyncClient, base_url: str) -> str:
    """The first model id of ``GET /v1/models``; raises ``RuntimeError`` when there is none."""
    url = base_url.rstrip("/") + "/v1/models"
    try:
        # httpx's timeout is per read; the asyncio one bounds the whole call.
        async with asyncio.timeout(SIDE_TIMEOUT):
            response = await client.get(url, timeout=SIDE_TIMEOUT)
    except (TimeoutError, httpx.HTTPError) as error:
        raise RuntimeError(f"cannot read {url}: {type(error).__name__}") from error
    if response.status_code != 200:
        raise RuntimeError(f"{url} answered HTTP {response.status_code}")
    try:
        return str(response.json()["data"][0]["id"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError(f"{url} lists no model") from None


async def read_health(client: httpx.AsyncClient, base_url: str) -> dict[str, Any] | None:
    """The JSON body of ``GET /health``, or None on any failure or a status other than 200.

    A 200 whose body is empty or not a JSON object (vLLM's healthy ``/health`` is an empty 200)
    gives ``{}``: the server is up and reports nothing.
    """
    try:
        async with asyncio.timeout(SIDE_TIMEOUT):
            response = await client.get(base_url.rstrip("/") + "/health", timeout=SIDE_TIMEOUT)
    except (TimeoutError, httpx.HTTPError):
        return None
    if response.status_code != 200:
        return None
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _error_text(error: Any) -> str:
    """A short reason out of the ``error`` member of an error event."""
    message = error.get("message") or error.get("code") if isinstance(error, dict) else error
    return str(message or "error event")[:MAX_ERROR_CHARS]


def _apply_event(record: RequestRecord, event: Any, arrived: float) -> None:
    """Fold one JSON event, read at time ``arrived``, into ``record``.

    A malformed event is an error.
    """
    if not isinstance(event, dict):
        record.error = record.error or "malformed event"
        return
    if event.get("error") is not None:
        record.error = record.error or _error_text(event["error"])
        return
    choices = event.get("choices") or []
    if not isinstance(choices, list) or not all(isinstance(c, dict) for c in choices):
        record.error = record.error or "malformed event"
        return
    if any(isinstance(c.get("text"), str) and c["text"] for c in choices):
        if record.first_text_time is None:
            record.first_text_time = arrived
        record.text_times.append(arrived)
    usage = event.get("usage")
    if isinstance(usage, dict):
        record.prompt_tokens = usage.get("prompt_tokens")
        record.completion_tokens = usage.get("completion_tokens")


async def _read_stream(response: httpx.Response, record: RequestRecord) -> None:
    async for line in response.aiter_lines():
        arrived = now()  # as soon as the line is in hand, before any parsing
        if not line.startswith("data:"):
            continue  # blank separators, comments, other SSE fields
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            record.done = True
            record.end_time = arrived
            return
        try:
            event = json.loads(payload)
        except ValueError:
            record.error = record.error or "malformed event"
            continue
        _apply_event(record, event, arrived)


async def one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    item: WorkItem,
    *,
    scheduled_time: float,
    temperature: float,
    request_timeout: float,
) -> RequestRecord:
    """Send one streamed completion and record what the client saw.

    It raises only ``CancelledError`` (a cancelled ``run_point`` returns no records); any other
    exception becomes the record's ``error``. A ``data:`` event split over several lines is
    treated as malformed (neither this server nor vLLM sends one).

    ``request_timeout`` bounds the whole request (httpx's own timeout is per read, so a server
    that trickles bytes would never trip it). The record's ``end_time`` is set on every path.
    """
    record = RequestRecord(
        max_tokens=item.max_tokens,
        send_time=0.0,
        scheduled_time=scheduled_time,
        first_text_time=None,
        text_times=[],
        end_time=None,
        done=False,
        prompt_tokens=None,
        completion_tokens=None,
        error=None,
    )
    body = {
        "model": model,
        "prompt": item.prompt,
        "max_tokens": item.max_tokens,
        "temperature": temperature,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    url = base_url.rstrip("/") + "/v1/completions"
    try:
        async with asyncio.timeout(request_timeout):
            record.send_time = now()
            async with client.stream("POST", url, json=body) as response:
                if response.status_code != 200:
                    record.error = f"http {response.status_code}"
                else:
                    await _read_stream(response, record)
    except (TimeoutError, httpx.TimeoutException):  # httpx's timeouts are transport errors too
        record.error = "timeout"
    except httpx.RequestError as error:  # includes every transport error
        record.error = f"connection: {type(error).__name__}"
    except Exception as error:  # noqa: BLE001 - one bad request must not abort the whole point
        record.error = f"client: {type(error).__name__}"
    finally:
        if record.end_time is None:  # [DONE] set it already when it arrived
            record.end_time = now()
    return record


async def _send_at(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    item: WorkItem,
    target: float,
    temperature: float,
    request_timeout: float,
) -> RequestRecord:
    await asyncio.sleep(max(0.0, target - now()))
    return await one_request(
        client,
        base_url,
        model,
        item,
        scheduled_time=target,
        temperature=temperature,
        request_timeout=request_timeout,
    )


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


class _HealthSamples:
    """The ``kv`` readings of the polls of one point."""

    def __init__(self) -> None:
        self.count = 0
        self.pool_used: list[float] = []
        self.slot_utilization: list[float] = []
        self.num_running: list[float] = []

    def add(self, body: dict[str, Any] | None) -> None:
        kv = None if body is None else body.get("kv")
        if not isinstance(kv, dict):
            return  # a failed poll, or a server with no kv (vLLM): no sample, never 0
        self.count += 1
        for samples, key in (
            (self.pool_used, "kv_pool_used"),
            (self.slot_utilization, "kv_slot_utilization"),
            (self.num_running, "num_running"),
        ):
            value = _number(kv.get(key))
            if value is not None:
                samples.append(value)

    def summary(self, kv_before: dict | None, kv_after: dict | None) -> dict[str, Any]:
        def mean(values: list[float]) -> float | None:
            return sum(values) / len(values) if values else None

        return {
            "kv_pool_used_max": max(self.pool_used, default=None),
            "kv_pool_used_mean": mean(self.pool_used),
            "kv_slot_utilization_max": max(self.slot_utilization, default=None),
            "kv_slot_utilization_mean": mean(self.slot_utilization),
            "num_running_max": max(self.num_running, default=None),
            "health_samples": self.count,
            "kv_before": kv_before,
            "kv_after": kv_after,
        }


def _kv_of(body: dict[str, Any] | None) -> dict[str, Any] | None:
    kv = None if body is None else body.get("kv")
    return kv if isinstance(kv, dict) else None


async def _poll_health(
    client: httpx.AsyncClient, base_url: str, interval: float, samples: _HealthSamples
) -> None:
    while True:
        samples.add(await read_health(client, base_url))
        await asyncio.sleep(interval)


async def run_point(
    base_url: str,
    model: str,
    items: list[WorkItem],
    *,
    rate: float,
    seed: int,
    temperature: float,
    request_timeout: float,
    health_interval: float,
) -> tuple[list[RequestRecord], dict[str, Any]]:
    """Send ``items`` at ``rate`` requests per second and return the records and health summary.

    The records are in the order of ``items``. The summary has ``kv_pool_used_{max,mean}``,
    ``kv_slot_utilization_{max,mean}`` and ``num_running_max`` (raw floats over the polls whose
    answer had a value, None when no poll did), ``health_samples`` (the polls with a ``kv``),
    and ``kv_before`` / ``kv_after``, the ``kv`` dicts read just before the first send and just
    after the last request ended (None when absent), for the preemption deltas.
    """
    offsets = arrival_offsets(len(items), rate, seed)
    # One connection per request, plus headroom for the poller (a chosen number).
    limits = httpx.Limits(max_connections=len(items) + POOL_HEADROOM)
    samples = _HealthSamples()
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(request_timeout)) as client:
        kv_before = _kv_of(await read_health(client, base_url))
        poller = asyncio.create_task(_poll_health(client, base_url, health_interval, samples))
        tasks: list[asyncio.Task[RequestRecord]] = []
        try:
            start = now()
            tasks = [
                asyncio.create_task(
                    _send_at(
                        client, base_url, model, item, start + offset, temperature, request_timeout
                    )
                )
                for item, offset in zip(items, offsets, strict=True)
            ]
            records = list(await asyncio.gather(*tasks))
            kv_after = _kv_of(await read_health(client, base_url))
        finally:
            for task in (poller, *tasks):
                task.cancel()
            await asyncio.wait({poller, *tasks})  # wait() does not re-raise their cancellation
    return records, samples.summary(kv_before, kv_after)
