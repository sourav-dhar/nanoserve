import logging
import shutil
import sys

import pytest
import torch

from nanoserve.utils import (
    ENV_STAMP_KEYS,
    RequestTiming,
    StepTimer,
    env_stamp,
    get_logger,
    log_json,
    log_step,
    timing,
)


@pytest.fixture
def captured(caplog):
    # get_logger sets propagate=False, so caplog's root handler sees nothing unless attached.
    logger = get_logger("nanoserve.test.utils")
    logger.addHandler(caplog.handler)
    yield logger, caplog
    logger.removeHandler(caplog.handler)


def test_step_log_is_debug_not_info(captured):
    logger, caplog = captured
    logger.setLevel(logging.INFO)
    log_step(logger, step_ms=1.5)
    assert caplog.records == []
    logger.setLevel(logging.DEBUG)
    log_step(logger, step_ms=1.5)
    [record] = caplog.records
    assert record.levelno == logging.DEBUG
    assert record.getMessage() == 'step {"step_ms": 1.5}'


def test_log_json_skips_serialization_when_level_disabled(captured):
    logger, _ = captured
    logger.setLevel(logging.INFO)
    calls = []

    class Probe:
        def __str__(self):
            calls.append(1)
            return "probe"

    log_json(logger, "x", level=logging.DEBUG, value=Probe())
    assert calls == []
    log_json(logger, "x", value=Probe())
    assert calls == [1]


def test_get_logger_rejects_unknown_level(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "LOUD")
    with pytest.raises(ValueError, match="NANOSERVE_LOG_LEVEL"):
        get_logger("nanoserve.test.badlevel")


def test_env_stamp_without_cuda_is_quiet(monkeypatch, capfd):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    stamp = env_stamp()
    assert tuple(stamp) == ENV_STAMP_KEYS
    assert stamp["cuda_available"] is False
    assert stamp["gpu_name"] is None and stamp["nvidia_driver"] is None
    assert capfd.readouterr().err == ""  # the reference's os.popen printed "not found" here


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple chip name comes from sysctl")
def test_env_stamp_names_the_apple_chip():
    assert env_stamp()["chip"].startswith("Apple")


def test_request_timing_metrics():
    t = RequestTiming(arrival=0.5)
    for x in (1.0, 1.5, 2.25):
        t.record_token(x)
    t.record_finish(3.0)
    assert (t.ttft, t.itls, t.num_output_tokens, t.latency) == (0.5, [0.5, 0.75], 3, 2.5)


def test_request_timing_before_first_token():
    t = RequestTiming(arrival=0.0)
    assert (t.ttft, t.itls, t.latency) == (None, [], None)


def test_step_timer_records_elapsed_even_when_body_raises(monkeypatch):
    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(timing, "now", lambda: next(ticks))
    timer = StepTimer()
    with pytest.raises(RuntimeError), timer:
        raise RuntimeError("step failed")
    assert timer.elapsed == 0.25


def test_request_timing_arrival_uses_patched_clock(monkeypatch):
    monkeypatch.setattr(timing, "now", lambda: 100.0)
    t = RequestTiming()
    assert t.arrival == 100.0
    monkeypatch.setattr(timing, "now", lambda: 101.5)
    t.record_token()
    assert t.ttft == 1.5
    assert t.ttft >= 0
