"""Per-request records, one sweep point's metrics, and the headline numbers.

The harness records one ``RequestRecord`` per request, with times from the client's clock
(seconds). ``compute_point`` turns the records of one sweep point into the metric dictionary
that goes into the results file, and ``throughput_at_slo`` and ``peak_throughput`` pick the
headline out of a list of points. This module uses the standard library only.

Definitions:

* A request is ok when usage arrived, ``[DONE]`` arrived (``done``), no error was seen, and
  the usage count equals ``max_tokens``. The workload sets ``ignore_eos``, so any other
  count is a failure and is named "length mismatch".
* TTFT is the first text chunk minus the send time. A request with ``done`` and no text
  chunk at all (the final chunk and ``[DONE]`` arrive together) takes ``end_time`` minus the
  send time instead; this is an approximation, and such a request has no TPOT. TTFT, TPOT,
  inter-chunk gap and E2E percentiles are over ok requests only. TPOT is
  (E2E - TTFT) / (completion_tokens - 1) and is None for a request with one token or fewer.
  The inter-chunk gaps are the differences between successive ``text_times`` of each
  request, pooled across requests.
* ``end_time`` is when the client stopped waiting: ``[DONE]``, an error event, an HTTP error,
  a timeout or a dropped connection. The harness sets it on every record. Duration is the
  latest ``end_time`` over all records, ok or failed, minus the earliest send time. As a
  fallback for a hand-built record whose ``end_time`` is None, the latest of its send time,
  first text time and text arrival times stands in.
* Output throughput is the sum of ok ``completion_tokens`` over the duration; request
  throughput is the ok count over the duration. A zero duration gives 0.0 for both.
* Goodput (S09 plan D9) is the number of ok requests with TTFT at most ``slo_ttft_ms`` and
  (TPOT is None or TPOT at most ``slo_tpot_ms``), over the duration, so it is in requests
  per second.
* A failed request is counted in ``num_requests`` and ``num_failed`` with its reason in
  ``failure_reasons``. The reason is the error string if there is one, else "no usage" when
  no usage arrived, else "no [DONE]" when the stream did not finish, else "length mismatch".
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class RequestRecord:
    """What the client saw for one request. Times are seconds on one monotonic clock."""

    max_tokens: int
    send_time: float
    scheduled_time: float  # the send time the schedule asked for
    first_text_time: float | None
    text_times: list[float]  # arrival of every text-bearing chunk
    end_time: float | None  # when the client stopped waiting; the harness always sets it
    done: bool  # [DONE] was received
    prompt_tokens: int | None  # from the usage chunk
    completion_tokens: int | None  # from the usage chunk
    error: str | None

    @property
    def ok(self) -> bool:
        return (
            self.completion_tokens is not None
            and self.done
            and self.error is None
            and self.completion_tokens == self.max_tokens
        )

    @property
    def ttft(self) -> float | None:
        if self.first_text_time is not None:
            return self.first_text_time - self.send_time
        if self.done and self.end_time is not None:
            return self.end_time - self.send_time  # no text ever came: an approximation
        return None

    @property
    def e2e(self) -> float | None:
        if self.end_time is None:
            return None
        return self.end_time - self.send_time

    @property
    def tpot(self) -> float | None:
        ttft, e2e = self.ttft, self.e2e
        if self.completion_tokens is None or self.completion_tokens <= 1:
            return None
        if self.first_text_time is None or ttft is None or e2e is None:
            return None  # no text chunk, so no decode phase to time
        return (e2e - ttft) / (self.completion_tokens - 1)

    def failure_reason(self) -> str | None:
        """Why this request is not ok, or None when it is."""
        if self.error is not None:
            return self.error
        if self.completion_tokens is None:
            return "no usage"
        if not self.done:
            return "no [DONE]"
        if self.completion_tokens != self.max_tokens:
            return "length mismatch"
        return None

    def last_time(self) -> float:
        """The end time, or for an unfinished request the latest time it was seen."""
        if self.end_time is not None:
            return self.end_time
        seen = [self.send_time, *self.text_times]
        if self.first_text_time is not None:
            seen.append(self.first_text_time)
        return max(seen)


def percentile(values: Sequence[float], q: float) -> float | None:
    """The q-th percentile (0 to 100) by linear interpolation, as numpy's default method.

    An empty list gives None.
    """
    if not 0 <= q <= 100:
        raise ValueError(f"q must be between 0 and 100, got {q}")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = math.ceil(position)
    fraction = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


DECIMALS = 3


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DECIMALS)


def round_floats(value: Any) -> Any:
    """Every float rounded to ``DECIMALS`` places, through nested dicts and lists."""
    if isinstance(value, float):
        return round(value, DECIMALS)
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_floats(item) for item in value]
    return value


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _ms(values: Sequence[float]) -> list[float]:
    return [value * 1000 for value in values]


def _sorted_by_rate(points: list[dict]) -> list[dict]:
    return sorted(points, key=lambda p: _rate_key(p["request_rate"]))


def _rate_key(rate: float | str) -> float:
    """Sort key for a request rate: the string "inf" is the largest."""
    return math.inf if rate == "inf" else float(rate)


def compute_point(
    records: list[RequestRecord],
    *,
    request_rate: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    workload_sha256: str | None = None,
) -> dict[str, object]:
    """The metrics of one sweep point. Every float is rounded to 3 decimals.

    ``request_rate`` must be positive and not NaN; infinity (everything at once) is allowed.
    """
    if math.isnan(request_rate) or request_rate <= 0:
        raise ValueError(f"request_rate must be positive and not NaN, got {request_rate}")
    ok = [r for r in records if r.ok]
    reasons = Counter(r.failure_reason() for r in records if not r.ok)

    if records:
        duration = max(r.last_time() for r in records) - min(r.send_time for r in records)
        max_lag_ms: float | None = max((r.send_time - r.scheduled_time) * 1000 for r in records)
    else:
        duration = 0.0
        max_lag_ms = None

    completion_tokens = sum(r.completion_tokens or 0 for r in ok)
    prompt_tokens = sum(r.prompt_tokens or 0 for r in ok)

    ttfts = _ms([r.ttft for r in ok if r.ttft is not None])
    tpots = _ms([r.tpot for r in ok if r.tpot is not None])
    e2es = _ms([r.e2e for r in ok if r.e2e is not None])
    gaps = _ms([b - a for r in ok for a, b in zip(r.text_times, r.text_times[1:])])

    good = sum(
        1
        for r in ok
        if r.ttft is not None
        and r.ttft * 1000 <= slo_ttft_ms
        and (r.tpot is None or r.tpot * 1000 <= slo_tpot_ms)
    )

    def per_second(count: float) -> float:
        return count / duration if duration > 0 else 0.0

    return {
        "request_rate": "inf" if math.isinf(request_rate) else _round(request_rate),
        "num_requests": len(records),
        "num_ok": len(ok),
        "num_failed": len(records) - len(ok),
        "failure_reasons": {reason: reasons[reason] for reason in sorted(reasons)},
        "duration_s": _round(duration),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "output_throughput": _round(per_second(completion_tokens)),
        "request_throughput": _round(per_second(len(ok))),
        "goodput": _round(per_second(good)),
        "ttft_ms_p50": _round(percentile(ttfts, 50)),
        "ttft_ms_p95": _round(percentile(ttfts, 95)),
        "ttft_ms_p99": _round(percentile(ttfts, 99)),
        "ttft_ms_mean": _round(_mean(ttfts)),
        "tpot_ms_p50": _round(percentile(tpots, 50)),
        "tpot_ms_p95": _round(percentile(tpots, 95)),
        "tpot_ms_mean": _round(_mean(tpots)),
        "inter_chunk_ms_p50": _round(percentile(gaps, 50)),
        "inter_chunk_ms_p95": _round(percentile(gaps, 95)),
        "e2e_ms_p50": _round(percentile(e2es, 50)),
        "e2e_ms_p95": _round(percentile(e2es, 95)),
        "max_send_lag_ms": _round(max_lag_ms),
        "workload_sha256": workload_sha256,
    }


def _best(points: list[dict]) -> dict | None:
    """The point with the highest output throughput; the lowest rate wins a tie."""
    best = None
    for candidate in _sorted_by_rate(points):
        if best is None or candidate["output_throughput"] > best["output_throughput"]:
            best = candidate
    return best


def throughput_at_slo(points: list[dict], slo_ttft_ms: float) -> dict | None:
    """The highest output throughput among points with no failures and p95 TTFT within the SLO.

    ``next_rate`` is the request rate of the next higher swept rate that did not qualify, or
    None. It brackets the answer: below saturation an open-loop point's throughput tracks its
    offered rate, so the result is only as fine as the rate grid. The string "inf" counts as
    the largest rate. Returns None when no point qualifies.
    """

    def eligible(p: dict) -> bool:
        p95 = p["ttft_ms_p95"]
        return p["num_failed"] == 0 and p95 is not None and p95 <= slo_ttft_ms

    best = _best([p for p in points if eligible(p)])
    if best is None:
        return None
    higher_misses = [
        p
        for p in _sorted_by_rate(points)
        if _rate_key(p["request_rate"]) > _rate_key(best["request_rate"]) and not eligible(p)
    ]
    return {
        "output_throughput": best["output_throughput"],
        "request_rate": best["request_rate"],
        "ttft_ms_p95": best["ttft_ms_p95"],
        "next_rate": higher_misses[0]["request_rate"] if higher_misses else None,
    }


def peak_throughput(points: list[dict]) -> dict | None:
    """The highest output throughput among points with no failures, or None."""
    best = _best([p for p in points if p["num_failed"] == 0])
    if best is None:
        return None
    return {
        "output_throughput": best["output_throughput"],
        "request_rate": best["request_rate"],
        "ttft_ms_p95": best["ttft_ms_p95"],
    }
