"""Benchmark metrics: request records, percentiles, one sweep point, and the headline.

Every expected value is worked out by hand from small records whose times are exact binary
fractions (0.25, 0.5, 0.75), so the arithmetic carries no rounding noise. The percentile
check against numpy is the one statistical test: seeded random lists, with the bound taken
from a measurement.
"""

import json
import math

import numpy as np
import pytest

from bench.metrics import (
    RequestRecord,
    compute_point,
    peak_throughput,
    percentile,
    throughput_at_slo,
)


def make_record(**overrides) -> RequestRecord:
    """An ok request: sent at 0, first text at 0.5, done at 1.0, 5 of 5 tokens.

    ``end_time`` is when the client stopped waiting and ``done`` says [DONE] arrived, so a
    test that sets ``error`` for a timeout or dropped stream also sets ``done=False``.
    """
    fields = {
        "max_tokens": 5,
        "send_time": 0.0,
        "scheduled_time": 0.0,
        "first_text_time": 0.5,
        "text_times": [0.5, 0.75, 1.0],
        "end_time": 1.0,
        "done": True,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "error": None,
    }
    fields.update(overrides)
    return RequestRecord(**fields)


def two_ok_records() -> list[RequestRecord]:
    """Two ok requests: TTFT 0.5 and 0.25 s, TPOT 0.125 and 0.1875 s, E2E 1.0 s each."""
    first = make_record()
    second = make_record(
        send_time=1.0,
        scheduled_time=0.9,
        first_text_time=1.25,
        text_times=[1.25, 1.75],
        end_time=2.0,
        prompt_tokens=20,
    )
    return [first, second]


def point(rate, throughput, ttft_p95, failed=0) -> dict:
    return {
        "request_rate": rate,
        "output_throughput": throughput,
        "ttft_ms_p95": ttft_p95,
        "num_failed": failed,
    }


# ---- percentile ----------------------------------------------------------------------


def test_percentile_matches_numpy():
    # Measured on this seed set (100 lists of 1 to 200 floats, q in 0, 25, 50, 90, 95, 99,
    # 100): the largest absolute difference from numpy.percentile is 4.5e-13. The bound
    # is the smallest one-digit number at least ten times that.
    rng = np.random.default_rng(1234)
    worst = 0.0
    for _ in range(100):
        values = rng.normal(100.0, 30.0, size=int(rng.integers(1, 201))).tolist()
        for q in (0, 25, 50, 90, 95, 99, 100):
            worst = max(worst, abs(percentile(values, q) - float(np.percentile(values, q))))
    assert worst <= 5e-12


def test_percentile_hand_values():
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5  # input order does not matter
    assert percentile([float(i) for i in range(1, 11)], 95) == pytest.approx(9.55)
    assert percentile([250.0, 250.0, 500.0], 95) == pytest.approx(475.0)
    assert percentile([7.0], 99) == 7.0
    assert percentile([1.0, 2.0, 3.0], 0) == 1.0
    assert percentile([1.0, 2.0, 3.0], 100) == 3.0


def test_percentile_empty_is_none():
    assert percentile([], 50) is None


def test_percentile_rejects_q_outside_0_to_100():
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0], 101)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0], -1)


# ---- RequestRecord -------------------------------------------------------------------


def test_ok_requires_usage_done_and_exact_length():
    assert make_record().ok
    assert not make_record(completion_tokens=None).ok  # no usage chunk
    assert not make_record(done=False).ok  # no [DONE]
    assert not make_record(error="boom").ok
    assert not make_record(completion_tokens=4).ok  # too short
    assert not make_record(completion_tokens=6).ok  # too long


def test_ok_requires_done_and_names_the_reason():
    stream_cut = make_record(done=False)  # usage, no error, but [DONE] never arrived
    assert not stream_cut.ok
    assert stream_cut.failure_reason() == "no [DONE]"
    result = compute_point([stream_cut], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["failure_reasons"] == {"no [DONE]": 1}


def test_ttft_uses_first_text_chunk():
    record = make_record(send_time=2.0, first_text_time=2.5, text_times=[2.5, 3.0], end_time=3.0)
    assert record.ttft == 0.5
    assert make_record(first_text_time=None, text_times=[], done=False).ttft is None


def test_ttft_of_done_request_without_text_is_end_minus_send():
    # [DONE] arrived but no text chunk ever did: the end time stands in (an approximation).
    no_text = make_record(send_time=0.25, first_text_time=None, text_times=[], end_time=1.0)
    assert no_text.ttft == 0.75
    assert no_text.tpot is None  # no decode phase was seen, so no TPOT
    # A request that failed without text has no TTFT.
    cut = make_record(
        first_text_time=None, text_times=[], end_time=1.0, done=False, error="timeout"
    )
    assert cut.ttft is None


def test_ttft_approximation_counts_in_the_percentiles():
    no_text = make_record(send_time=0.25, first_text_time=None, text_times=[], end_time=1.0)
    result = compute_point(
        [make_record(), no_text], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["ttft_ms_p50"] == 625.0  # TTFT 500 ms and 750 ms
    assert result["tpot_ms_p50"] == 125.0  # the no-text request adds no TPOT


def test_e2e_is_done_minus_send():
    assert make_record(send_time=0.25, end_time=1.0).e2e == 0.75
    assert make_record(end_time=None).e2e is None


def test_tpot_is_decode_time_per_later_token():
    # (E2E 1.0 - TTFT 0.5) / (5 - 1) tokens
    assert make_record().tpot == 0.125


def test_tpot_none_for_one_token():
    assert make_record(max_tokens=1, completion_tokens=1).tpot is None
    assert make_record(completion_tokens=None).tpot is None
    assert make_record(completion_tokens=0, max_tokens=0).tpot is None


# ---- compute_point -------------------------------------------------------------------


def test_compute_point_hand_values():
    result = compute_point(
        two_ok_records(), request_rate=2.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result == {
        "request_rate": 2.0,
        "num_requests": 2,
        "num_ok": 2,
        "num_failed": 0,
        "failure_reasons": {},
        "duration_s": 2.0,
        "total_prompt_tokens": 30,
        "total_completion_tokens": 10,
        "output_throughput": 5.0,
        "request_throughput": 1.0,
        "goodput": 1.0,
        "ttft_ms_p50": 375.0,
        "ttft_ms_p95": 487.5,
        "ttft_ms_p99": 497.5,
        "ttft_ms_mean": 375.0,
        "tpot_ms_p50": 156.25,
        "tpot_ms_p95": 184.375,
        "tpot_ms_mean": 156.25,
        "inter_chunk_ms_p50": 250.0,
        "inter_chunk_ms_p95": 475.0,
        "e2e_ms_p50": 1000.0,
        "e2e_ms_p95": 1000.0,
        "max_send_lag_ms": 100.0,
        "workload_sha256": None,
    }


def test_workload_sha256_is_copied_in():
    result = compute_point(
        two_ok_records(),
        request_rate=1.0,
        slo_ttft_ms=1.0,
        slo_tpot_ms=1.0,
        workload_sha256="abc123",
    )
    assert result["workload_sha256"] == "abc123"


def test_throughput_counts_usage_not_chunks():
    # Three text chunks, but usage says 10 tokens: throughput counts the 10.
    record = make_record(
        max_tokens=10, completion_tokens=10, text_times=[0.5, 0.75, 1.0], end_time=1.0
    )
    result = compute_point([record], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["total_completion_tokens"] == 10
    assert result["output_throughput"] == 10.0  # 10 tokens over a 1.0 s duration


def test_failed_requests_are_counted_not_dropped():
    records = [
        make_record(),
        make_record(send_time=1.0, first_text_time=1.5, text_times=[1.5], end_time=2.0),
        make_record(send_time=0.5, end_time=None, error="timeout", done=False),
        make_record(completion_tokens=None),
        # Meets both SLOs and has full usage, but carries an error: not ok, not good.
        make_record(send_time=1.0, first_text_time=1.5, text_times=[1.5], end_time=2.0, error="x"),
    ]
    result = compute_point(records, request_rate=4.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["num_requests"] == 5
    assert result["num_ok"] == 2
    assert result["num_failed"] == 3
    assert result["failure_reasons"] == {"no usage": 1, "timeout": 1, "x": 1}
    assert result["goodput"] == 1.0  # 2 good requests over the 2.0 s duration
    assert result["total_completion_tokens"] == 10  # only the two ok requests
    assert result["total_prompt_tokens"] == 20


def test_failure_reasons_keys_are_sorted():
    records = [
        make_record(error="timeout", end_time=None, done=False),
        make_record(completion_tokens=None),
        make_record(error="HTTP 500", end_time=None, done=False),
    ]
    result = compute_point(records, request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert list(result["failure_reasons"]) == ["HTTP 500", "no usage", "timeout"]


def test_length_mismatch_is_a_named_failure():
    records = [make_record(completion_tokens=4), make_record(completion_tokens=6)]
    result = compute_point(records, request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["num_ok"] == 0
    assert result["failure_reasons"] == {"length mismatch": 2}
    assert result["total_completion_tokens"] == 0


def test_error_beats_other_reasons():
    # An error event is the reason even when usage is also missing.
    record = make_record(error="engine error", completion_tokens=None, end_time=None, done=False)
    result = compute_point([record], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["failure_reasons"] == {"engine error": 1}


def test_percentiles_use_ok_requests_only():
    slow_failure = make_record(
        error="timeout", done=False, first_text_time=50.0, text_times=[50.0], end_time=60.0
    )
    result = compute_point(
        [*two_ok_records(), slow_failure], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["ttft_ms_p95"] == 487.5
    assert result["e2e_ms_p95"] == 1000.0
    assert result["inter_chunk_ms_p95"] == 475.0


def test_duration_includes_failed_requests():
    # The failed request is the last to finish (at 9.0): the duration runs to it.
    late_failure = make_record(
        send_time=1.0,
        first_text_time=None,
        text_times=[],
        end_time=9.0,
        error="timeout",
        done=False,
    )
    result = compute_point(
        [make_record(), late_failure], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["duration_s"] == 9.0
    assert result["output_throughput"] == round(5 / 9.0, 3)


def test_duration_runs_to_the_end_of_a_timed_out_request():
    # An ok request ends at 1.0. A request sent at 0.9 times out with end_time 3.0 after
    # its first text at 1.5: the duration is 3.0 from the first send at 0.0.
    timed_out = make_record(
        send_time=0.9,
        scheduled_time=0.9,
        first_text_time=1.5,
        text_times=[1.5],
        end_time=3.0,
        done=False,
        error="timeout",
    )
    result = compute_point(
        [make_record(), timed_out], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["duration_s"] == 3.0
    assert result["output_throughput"] == round(5 / 3.0, 3)


def test_duration_of_unfinished_failure_uses_last_known_time():
    # A hand-built record with no end time: the latest of send, first text and text arrivals
    # (here 7.0) stands in for it.
    stuck = make_record(
        send_time=1.0,
        first_text_time=2.0,
        text_times=[2.0, 7.0],
        end_time=None,
        error="dropped",
        done=False,
    )
    result = compute_point(
        [make_record(), stuck], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["duration_s"] == 7.0
    # A failed request that never received anything counts from its send time.
    silent = make_record(
        send_time=8.0,
        first_text_time=None,
        text_times=[],
        end_time=None,
        error="timeout",
        done=False,
    )
    result = compute_point(
        [make_record(), silent], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["duration_s"] == 8.0


def test_goodput_applies_ttft_and_tpot():
    # Both ok. TTFT 0.5 s / TPOT 0.125 s and TTFT 0.25 s / TPOT 0.1875 s over 2.0 s.
    records = two_ok_records()

    def goodput(slo_ttft_ms, slo_tpot_ms):
        point_ = compute_point(
            records, request_rate=1.0, slo_ttft_ms=slo_ttft_ms, slo_tpot_ms=slo_tpot_ms
        )
        return point_["goodput"]

    assert goodput(2000.0, 200.0) == 1.0  # both pass: 2 requests / 2.0 s
    assert goodput(300.0, 200.0) == 0.5  # first fails TTFT
    assert goodput(2000.0, 150.0) == 0.5  # second fails TPOT
    assert goodput(300.0, 150.0) == 0.0  # each fails one
    assert goodput(500.0, 187.5) == 1.0  # the limits are inclusive


def test_goodput_one_token_request_passes_tpot_and_failures_never_count():
    one_token = make_record(max_tokens=1, completion_tokens=1, text_times=[0.5], end_time=0.5)
    failed = make_record(
        error="timeout", done=False, first_text_time=None, text_times=[], end_time=None
    )
    result = compute_point(
        [one_token, failed], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=0.001
    )
    assert result["goodput"] == 2.0  # 1 request over 0.5 s


def test_zero_duration_is_safe():
    record = make_record(first_text_time=0.0, text_times=[0.0], end_time=0.0)
    result = compute_point([record], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["duration_s"] == 0.0
    assert result["output_throughput"] == 0.0
    assert result["request_throughput"] == 0.0
    assert result["goodput"] == 0.0


def test_empty_records_are_safe():
    result = compute_point([], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["num_requests"] == 0
    assert result["output_throughput"] == 0.0
    assert result["ttft_ms_p95"] is None
    assert result["max_send_lag_ms"] is None


@pytest.mark.parametrize("rate", [math.nan, 0.0, -1.0, -math.inf])
def test_request_rate_must_be_positive_and_not_nan(rate):
    with pytest.raises(ValueError, match="request_rate"):
        compute_point([make_record()], request_rate=rate, slo_ttft_ms=1.0, slo_tpot_ms=1.0)


def test_inf_rate_is_string():
    result = compute_point(
        two_ok_records(), request_rate=math.inf, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["request_rate"] == "inf"
    json.dumps(result, allow_nan=False)  # strict JSON: no Infinity, no NaN


def test_floats_are_rounded_to_three_decimals_and_none_stays_none():
    # TPOT = 1.0 s / 3 tokens = 333.333... ms.
    record = make_record(
        max_tokens=4,
        completion_tokens=4,
        first_text_time=0.0,
        text_times=[0.0, 1.0],
        end_time=1.0,
    )
    result = compute_point([record], request_rate=1.23456, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["tpot_ms_p50"] == 333.333
    assert result["request_rate"] == 1.235
    one_token = make_record(max_tokens=1, completion_tokens=1, text_times=[0.5], end_time=0.5)
    result = compute_point([one_token], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0)
    assert result["tpot_ms_p50"] is None
    assert result["tpot_ms_mean"] is None
    assert result["inter_chunk_ms_p50"] is None  # one chunk has no gap


def test_max_send_lag_is_over_all_records():
    late_failure = make_record(
        send_time=1.5, scheduled_time=1.0, error="timeout", end_time=None, done=False
    )
    result = compute_point(
        [*two_ok_records(), late_failure], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0
    )
    assert result["max_send_lag_ms"] == 500.0


# ---- the headline --------------------------------------------------------------------


def test_point_with_failure_is_not_headline_eligible():
    points = [
        point(1.0, 10.0, 100.0),
        point(2.0, 99.0, 100.0, failed=1),  # higher throughput, under the SLO, but failed
    ]
    result = throughput_at_slo(points, 500.0)
    assert result is not None
    assert result["request_rate"] == 1.0
    assert result["output_throughput"] == 10.0
    assert throughput_at_slo([point(2.0, 99.0, 100.0, failed=1)], 500.0) is None


def test_throughput_at_slo_picks_best_point_under_slo():
    points = [
        point(1.0, 0.9, 100.0),
        point(2.0, 1.8, 300.0),
        point(4.0, 2.5, 900.0),  # over the 500 ms SLO
        point(8.0, 2.6, 5000.0),
    ]
    assert throughput_at_slo(points, 500.0) == {
        "output_throughput": 1.8,
        "request_rate": 2.0,
        "ttft_ms_p95": 300.0,
        "next_rate": 4.0,
    }


def test_throughput_at_slo_bracket_edges():
    # Unsorted input; the SLO limit is inclusive; every point qualifies, so no next rate.
    points = [point(4.0, 3.0, 500.0), point(1.0, 1.0, 100.0), point(2.0, 2.0, 200.0)]
    result = throughput_at_slo(points, 500.0)
    assert result == {
        "output_throughput": 3.0,
        "request_rate": 4.0,
        "ttft_ms_p95": 500.0,
        "next_rate": None,
    }


def test_throughput_at_slo_inf_is_the_largest_rate():
    points = [point("inf", 5.0, 9000.0), point(1.0, 1.0, 100.0), point(8.0, 6.0, 9000.0)]
    result = throughput_at_slo(points, 500.0)
    assert result is not None
    assert result["request_rate"] == 1.0
    assert result["next_rate"] == 8.0  # the lowest rate above 1.0 that did not qualify
    only_inf_fails = [point(1.0, 1.0, 100.0), point("inf", 5.0, 9000.0)]
    assert throughput_at_slo(only_inf_fails, 500.0)["next_rate"] == "inf"
    inf_best = [point(1.0, 1.0, 100.0), point("inf", 5.0, 100.0)]
    best = throughput_at_slo(inf_best, 500.0)
    assert best["request_rate"] == "inf"
    assert best["next_rate"] is None


def test_throughput_at_slo_next_rate_skips_qualifying_points():
    # Best is rate 2.0. Rate 3.0 qualifies (lower throughput), rate 4.0 does not.
    points = [
        point(1.0, 1.0, 100.0),
        point(2.0, 5.0, 100.0),
        point(3.0, 4.0, 100.0),
        point(4.0, 3.0, 900.0),
    ]
    assert throughput_at_slo(points, 500.0)["next_rate"] == 4.0


def test_no_point_meets_slo_returns_none():
    assert throughput_at_slo([point(1.0, 1.0, 900.0), point(2.0, 2.0, 950.0)], 500.0) is None
    assert throughput_at_slo([point(1.0, 1.0, None)], 500.0) is None  # no ok request, no p95
    assert throughput_at_slo([], 500.0) is None


def test_peak_throughput():
    points = [
        point(1.0, 1.0, 100.0),
        point(2.0, 7.0, 9000.0),  # over any SLO, still the peak
        point(4.0, 50.0, 100.0, failed=2),  # failed: not eligible
    ]
    assert peak_throughput(points) == {
        "output_throughput": 7.0,
        "request_rate": 2.0,
        "ttft_ms_p95": 9000.0,
    }
    assert peak_throughput([point(1.0, 1.0, 100.0, failed=1)]) is None
    assert peak_throughput([]) is None
