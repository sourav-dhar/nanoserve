import logging
import platform
import shutil
import subprocess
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
from nanoserve.utils import logging as ns_logging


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


def test_get_logger_treats_an_empty_level_as_unset(monkeypatch):
    # `uv run --env-file` turns "NANOSERVE_LOG_LEVEL=" into an empty string, not an unset variable.
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "")
    assert get_logger("nanoserve.test.emptylevel").level == logging.INFO


def test_log_step_cannot_take_a_level_field(captured):
    logger, _ = captured
    with pytest.raises(TypeError, match="level"):
        log_step(logger, level=2)


def test_get_logger_rejects_notset(monkeypatch):
    # NOTSET would hand the decision to the root logger, which is not what the variable means.
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "NOTSET")
    with pytest.raises(ValueError, match="NANOSERVE_LOG_LEVEL"):
        get_logger("nanoserve.test.notset")


def test_bad_level_error_lists_the_allowed_names_not_the_value(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "LOUD")
    with pytest.raises(ValueError) as excinfo:
        get_logger("nanoserve.test.badlevel2")
    message = str(excinfo.value)
    assert "LOUD" not in message
    assert "NOTSET" not in message
    assert all(name in message for name in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"))


def test_level_names_are_case_insensitive(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", " debug ")
    assert get_logger("nanoserve.test.lowercase").level == logging.DEBUG


def _own_handlers(logger):
    return [h for h in logger.handlers if isinstance(h, ns_logging._NanoserveHandler)]


def test_get_logger_has_one_own_handler_and_does_not_propagate(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "WARNING")
    first = get_logger("nanoserve.test.once")
    second = get_logger("nanoserve.test.once")
    assert first is second
    assert len(_own_handlers(first)) == 1
    assert first.propagate is False
    assert first.level == logging.WARNING


def test_foreign_handler_does_not_skip_configuration(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "ERROR")
    foreign = logging.NullHandler()
    logging.getLogger("nanoserve.test.foreign").addHandler(foreign)
    logger = get_logger("nanoserve.test.foreign")
    assert foreign in logger.handlers  # we leave other people's handlers alone
    assert len(_own_handlers(logger)) == 1
    assert logger.propagate is False
    assert logger.level == logging.ERROR
    get_logger("nanoserve.test.foreign")
    assert len(_own_handlers(logger)) == 1


def _fake_run(stdout="", returncode=0, raises=None):
    def run(cmd, **kwargs):
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")

    return run


@pytest.fixture
def tool_on_path(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")


def test_run_returns_stripped_stdout(monkeypatch, tool_on_path):
    monkeypatch.setattr(subprocess, "run", _fake_run(stdout="  hello\n"))
    assert ns_logging._run(["tool"]) == "hello"


@pytest.mark.parametrize(
    "fake",
    [
        _fake_run(stdout="partial", returncode=1),
        _fake_run(raises=subprocess.TimeoutExpired(cmd="tool", timeout=5)),
        _fake_run(raises=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")),
        _fake_run(raises=OSError("exec format error")),
        _fake_run(stdout="  \n"),
    ],
    ids=["non-zero-exit", "timeout", "undecodable-output", "os-error", "empty-output"],
)
def test_run_returns_none_when_output_cannot_be_read(monkeypatch, tool_on_path, fake):
    monkeypatch.setattr(subprocess, "run", fake)
    assert ns_logging._run(["tool"]) is None


def test_run_returns_none_for_a_missing_executable(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "run", _fake_run(raises=AssertionError("must not run")))
    assert ns_logging._run(["tool"]) is None


def test_env_stamp_driver_is_the_first_line_only(monkeypatch, tool_on_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(platform, "platform", lambda: "test")  # platform shells out on macOS
    monkeypatch.setattr(subprocess, "run", _fake_run(stdout="550.54.15\n535.104.05\n"))
    assert env_stamp()["nvidia_driver"] == "550.54.15"


def test_env_stamp_without_cuda_is_quiet(monkeypatch, capfd):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    stamp = env_stamp()
    assert tuple(stamp) == ENV_STAMP_KEYS
    assert stamp["cuda_available"] is False
    assert stamp["gpu_name"] is None and stamp["nvidia_driver"] is None
    assert capfd.readouterr().err == ""  # the reference's os.popen printed "not found" here


@pytest.mark.skipif(sys.platform != "darwin", reason="the chip name comes from sysctl")
def test_env_stamp_names_the_chip():
    chip = env_stamp()["chip"]
    assert chip
    if platform.machine() == "arm64":  # an Intel Mac reports its Intel CPU string instead
        assert chip.startswith("Apple")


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
