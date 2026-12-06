"""The sweep, the results JSON and the ``run_ours`` command line (S09, Task 7).

``run_sweep`` runs against the scripted fake server of ``tests/bench_helpers.py`` under a real
uvicorn. The ``--serve`` tests start a throwaway child: a small script that answers ``/health``
and ``/v1/models`` and keeps a grandchild alive, so a child or grandchild left behind is visible.
One test runs the whole thing on the real tiny model on CPU, in its own process group, killed in a
``finally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from typing import Any

import pytest

from bench import run_ours, sweep
from bench.metrics import RequestRecord, compute_point, peak_throughput, throughput_at_slo
from bench.report import load_results, render_results
from bench.sweep import (
    check_open_files,
    client_env,
    hardware_label,
    parse_rates,
    result_file_name,
    run_sweep,
    write_results,
)
from bench.workloads.sharegpt import (
    SHAREGPT_REVISION,
    SHAREGPT_SHA256,
    WorkItem,
    file_sha256,
    workload_meta,
    workload_sha256,
)
from nanoserve.utils.logging import git_state
from tests.bench_helpers import FakeBench
from tests.engine_helpers import write_tiny_engine_checkpoint
from tests.server_helpers import UvicornServer, within

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "sharegpt_fixture.json"
TIMEOUT = 30.0
MAX_TOKENS = 7
SWEEP = {
    "engine": "nanoserve",
    "seed": 3,
    "temperature": 0.0,
    "slo_ttft_ms": 2000.0,
    "slo_tpot_ms": 200.0,
    "request_timeout": TIMEOUT,
    "health_interval": 0.02,
    "model_label": "fake",
}
MPS_HEALTH = {
    "status": "ok",
    "engine": {"device": "mps", "dtype": "torch.bfloat16"},
    "env": {"chip": "Apple M6", "platform": "macOS-client-like", "git_commit": "abc"},
    "kv": {"num_preemptions_total": 2, "num_discarded_tokens_total": 10},
}


def make_items(count: int) -> list[WorkItem]:
    return [
        WorkItem(prompt=f"prompt {i}", prompt_len=2, max_tokens=MAX_TOKENS) for i in range(count)
    ]


def meta(items: list[WorkItem]) -> dict[str, Any]:
    return workload_meta(items, seed=SWEEP["seed"], path_sha256=None)


async def sweep_against(
    fake: FakeBench, *, items: list[WorkItem], rates: list[float], warmup: int, **extra: Any
) -> dict[str, Any]:
    with UvicornServer(fake.app) as server:
        return await within(
            TIMEOUT * 2,
            run_sweep(
                server.url,
                items=items,
                workload=meta(items),
                rates=rates,
                warmup=warmup,
                **{**SWEEP, **extra},
            ),
        )


def ok_record(max_tokens: int = MAX_TOKENS) -> RequestRecord:
    return RequestRecord(
        max_tokens=max_tokens,
        send_time=0.0,
        scheduled_time=0.0,
        first_text_time=0.1,
        text_times=[0.1, 0.2],
        end_time=0.3,
        done=True,
        prompt_tokens=2,
        completion_tokens=max_tokens,
        error=None,
    )


def fixed_result(rate: float = math.inf, **overrides: Any) -> dict[str, Any]:
    """A result dictionary built without a server: one real point and one empty point."""
    items = make_items(3)
    point = compute_point(
        [ok_record(), ok_record()],
        request_rate=rate,
        slo_ttft_ms=2000.0,
        slo_tpot_ms=200.0,
        workload_sha256=workload_sha256(items[:2]),
    )
    empty = compute_point(
        [], request_rate=1.0, slo_ttft_ms=2000.0, slo_tpot_ms=200.0, workload_sha256=None
    )
    result: dict[str, Any] = {
        "schema_version": 1,
        "engine": "nanoserve",
        "model": "m",
        "model_label": "Qwen/Qwen3-0.6B",
        "hardware": "Apple M6 (MPS)",
        "server": {"engine": None, "env": None},
        "client_env": client_env(),
        "workload": {**meta(items), "num_requests": 2},
        "request": {"endpoint": "/v1/completions", "temperature": 0.0, "ignore_eos": True},
        "slo": {"ttft_ms": 2000.0, "tpot_ms": 200.0},
        "warmup": 1,
        "seed": 3,
        "points": [point, empty],
        "headline": {
            "throughput_at_slo": throughput_at_slo([point, empty], 2000.0),
            "peak": peak_throughput([point, empty]),
        },
        "started_at": "2026-12-05T10:00:00Z",
    }
    return {**result, **overrides}


def strict_loads(text: str) -> Any:
    def refuse(constant: str) -> Any:
        raise AssertionError(f"non-finite constant {constant} in the JSON")

    return json.loads(text, parse_constant=refuse)


# --- parsing and labels ---------------------------------------------------------------------


def test_parse_rates():
    assert parse_rates("1,2,inf") == [1.0, 2.0, math.inf]
    assert parse_rates(" 0.5 , 4 ") == [0.5, 4.0]
    assert parse_rates("INF") == [math.inf]
    for bad in ["", "0", "-1", "nan", "1,,2", "abc", "1,0", "1,-inf", ","]:
        with pytest.raises(ValueError):
            parse_rates(bad)


def test_file_name_from_hardware_and_label():
    assert (
        result_file_name("nanoserve", "Apple M6 (MPS)", "Qwen/Qwen3-0.6B", "sharegpt")
        == "nanoserve__apple-m6-mps__qwen-qwen3-0-6b__sharegpt.json"
    )
    assert result_file_name("vllm", "NVIDIA A100-SXM4-80GB", "x", "sharegpt") == (
        "vllm__nvidia-a100-sxm4-80gb__x__sharegpt.json"
    )


def test_hardware_label_comes_from_the_server_stamp():
    assert hardware_label({"device": "mps"}, {"chip": "Apple M6"}) == "Apple M6 (MPS)"
    assert hardware_label({"device": "cuda"}, {"gpu_name": "NVIDIA A100"}) == "NVIDIA A100"
    # The CPU label is the server's platform string, not this client's.
    assert hardware_label({"device": "cpu"}, {"platform": "Linux-6.1-x86_64"}) == (
        "Linux-6.1-x86_64 (CPU)"
    )
    assert "Linux-6.1" not in hardware_label({"device": "mps"}, {"chip": "Apple M6"})


@pytest.mark.parametrize(
    ("engine_info", "env"),
    [
        (None, None),
        ({"device": "mps"}, None),
        (None, {"chip": "Apple M6"}),
        ({"device": "mps"}, {}),
        ({"device": "cuda"}, {"chip": "Apple M6"}),
        ({"device": "cpu"}, {"chip": "Apple M6"}),
        ({}, {"chip": "Apple M6", "platform": "p"}),
    ],
)
def test_unknown_hardware_label(engine_info, env):
    assert hardware_label(engine_info, env) == "unknown"


def test_client_env_has_the_torch_free_keys():
    env = client_env()
    assert set(env) == {"python", "platform", "httpx", "git_commit", "git_dirty"}
    assert (env["git_commit"], env["git_dirty"]) == git_state()


# --- the file ---------------------------------------------------------------------------------


def test_results_json_is_strict_json(tmp_path):
    path = write_results(fixed_result(), tmp_path)
    text = path.read_text()
    assert text.endswith("}\n") and not text.endswith("\n\n")
    data = strict_loads(text)
    assert data["points"][0]["request_rate"] == "inf"
    assert data["points"][1]["ttft_ms_p95"] is None  # the empty point: missing is null
    assert text == json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n"


def test_write_results_rejects_non_finite_numbers(tmp_path):
    for bad in (math.nan, math.inf):
        result = fixed_result(warmup=bad)
        with pytest.raises(ValueError):
            write_results(result, tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing was written for a value that is not JSON


def test_write_results_rounds_floats_to_three_decimals(tmp_path):
    result = fixed_result(slo={"ttft_ms": 2000.123456, "tpot_ms": 1 / 3})
    data = strict_loads(write_results(result, tmp_path).read_text())
    assert data["slo"] == {"ttft_ms": 2000.123, "tpot_ms": 0.333}
    assert data["points"][0]["duration_s"] == round(data["points"][0]["duration_s"], 3)


def test_write_results_refuses_overwrite(tmp_path):
    path = write_results(fixed_result(), tmp_path)
    before = path.read_text()
    with pytest.raises(FileExistsError):
        write_results(fixed_result(seed=99), tmp_path)
    assert path.read_text() == before
    assert write_results(fixed_result(seed=99), tmp_path, overwrite=True) == path
    assert strict_loads(path.read_text())["seed"] == 99


def test_written_file_loads_and_renders(tmp_path):
    write_results(fixed_result(), tmp_path)
    loaded = load_results(tmp_path)
    assert len(loaded) == 1
    text = render_results(loaded)
    assert "Apple M6 (MPS)" in text and "inf" in text


# --- the sweep ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_points_get_disjoint_slices():
    items = make_items(2 + 3 * 4)
    fake = FakeBench()
    result = await sweep_against(fake, items=items, rates=[math.inf, math.inf, math.inf], warmup=2)
    sent = [body["prompt"] for body in fake.bodies]
    assert sorted(sent) == sorted(item.prompt for item in items)  # each exactly once
    assert len(set(sent)) == len(sent)
    assert sent[:2] == [items[0].prompt, items[1].prompt]  # warmup first, in order
    for k, point in enumerate(result["points"]):
        start = 2 + k * 4
        assert point["workload_sha256"] == workload_sha256(items[start : start + 4])
        assert point["num_requests"] == 4
    assert len({p["workload_sha256"] for p in result["points"]}) == 3
    assert result["workload"]["num_requests"] == 4
    assert result["workload"]["workload_sha256"] == workload_sha256(items)
    assert result["warmup"] == 2


@pytest.mark.asyncio
async def test_slos_are_rounded_before_the_headline_is_picked(tmp_path):
    # The file stores the SLOs rounded to 3 decimals and the report recomputes the headline from
    # the stored values, so the sweep must pick its headline with the same rounded SLOs.
    items = make_items(1 + 2)
    result = await sweep_against(
        FakeBench(),
        items=items,
        rates=[math.inf],
        warmup=1,
        slo_ttft_ms=2000.0006,
        slo_tpot_ms=200.0004,
    )
    assert result["slo"] == {"ttft_ms": 2000.001, "tpot_ms": 200.0}
    path = write_results(result, tmp_path)
    assert load_results(tmp_path)[0]["headline"] == json.loads(path.read_text())["headline"]


@pytest.mark.asyncio
async def test_inf_rate_round_trips(tmp_path):
    items = make_items(1 + 2 * 3)
    result = await sweep_against(
        FakeBench(), items=items, rates=[math.inf, 200.0], warmup=1, model_label=None
    )
    assert [p["request_rate"] for p in result["points"]] == ["inf", 200.0]
    assert all(p["num_failed"] == 0 for p in result["points"])
    path = write_results(result, tmp_path)
    data = strict_loads(path.read_text())  # raises on Infinity
    assert data["points"][0]["request_rate"] == "inf"
    assert load_results(tmp_path)  # the report's schema check accepts it
    render_results(load_results(tmp_path))
    assert result["model_label"] == "fake-model"  # defaults to the served id


@pytest.mark.asyncio
async def test_result_has_exactly_the_schema_keys_and_headline():
    items = make_items(1 + 2)
    result = await sweep_against(FakeBench(), items=items, rates=[math.inf], warmup=1)
    assert set(result) == {
        "schema_version",
        "engine",
        "model",
        "model_label",
        "hardware",
        "server",
        "server_env_overrides",
        "client_env",
        "client_settings",
        "workload",
        "request",
        "slo",
        "warmup",
        "seed",
        "points",
        "headline",
        "started_at",
    }
    assert result["request"] == {
        "endpoint": "/v1/completions",
        "temperature": 0.0,
        "ignore_eos": True,
    }
    assert result["slo"] == {"ttft_ms": 2000.0, "tpot_ms": 200.0}
    assert result["client_env"] == client_env()
    assert time.strptime(result["started_at"], "%Y-%m-%dT%H:%M:%SZ")
    point = result["points"][0]
    assert "kv_before" not in point and "kv_after" not in point
    assert (
        result["headline"]["throughput_at_slo"]["output_throughput"] == point["output_throughput"]
    )
    assert result["headline"]["peak"]["output_throughput"] == point["output_throughput"]
    assert point["preemptions"] is None and point["discarded_tokens"] is None  # no kv in /health


@pytest.mark.asyncio
async def test_unknown_hardware_when_the_server_reports_nothing():
    result = await sweep_against(
        FakeBench(health=[{}]), items=make_items(3), rates=[math.inf], warmup=1
    )
    assert result["hardware"] == "unknown"
    assert result["server"] == {"engine": None, "env": None}


@pytest.mark.asyncio
async def test_hardware_is_the_servers_not_the_clients():
    health = {
        "status": "ok",
        "engine": {"device": "cpu"},
        "env": {"platform": "Linux-6.1-fake-x86_64"},
    }
    result = await sweep_against(
        FakeBench(health=[health]), items=make_items(3), rates=[math.inf], warmup=1
    )
    assert result["hardware"] == "Linux-6.1-fake-x86_64 (CPU)"
    assert result["server"] == {"engine": health["engine"], "env": health["env"]}


@pytest.mark.asyncio
async def test_preemption_deltas_come_from_kv_before_and_after(monkeypatch):
    async def fake_run_point(base_url, model, items, *, rate, **kwargs):
        records = [ok_record() for _ in items]
        summary = {
            "kv_pool_used_max": 0.5,
            "kv_pool_used_mean": 0.25,
            "kv_slot_utilization_max": 0.4,
            "kv_slot_utilization_mean": 0.2,
            "num_running_max": 3.0,
            "health_samples": 4,
            "kv_before": {"num_preemptions_total": 2, "num_discarded_tokens_total": 10},
            "kv_after": {"num_preemptions_total": 5, "num_discarded_tokens_total": 44},
        }
        if rate == 1.0:
            summary["kv_after"] = None  # the closing read failed
        return records, summary

    monkeypatch.setattr(sweep, "run_point", fake_run_point)
    result = await sweep_against(
        FakeBench(health=[MPS_HEALTH]), items=make_items(5), rates=[math.inf, 1.0], warmup=1
    )
    first, second = result["points"]
    assert (first["preemptions"], first["discarded_tokens"]) == (3, 34)
    assert (second["preemptions"], second["discarded_tokens"]) == (None, None)
    assert first["kv_pool_used_max"] == 0.5 and first["health_samples"] == 4
    assert "kv_before" not in first and "kv_after" not in first
    assert result["hardware"] == "Apple M6 (MPS)"


@pytest.mark.asyncio
async def test_a_health_that_is_not_200_stops_before_warmup():
    fake = FakeBench(health=[503])
    with pytest.raises(RuntimeError, match="health"):
        await sweep_against(fake, items=make_items(3), rates=[math.inf], warmup=1)
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_open_file_limit_stops_before_the_point(monkeypatch):
    monkeypatch.setattr(sweep.resource, "getrlimit", lambda which: (100, 1000))
    fake = FakeBench()
    with pytest.raises(sweep.OpenFileLimitError, match="ulimit -n"):
        await sweep_against(fake, items=make_items(0 + 80), rates=[math.inf], warmup=0)
    assert fake.bodies == []
    check_open_files(100 - sweep.POOL_HEADROOM - sweep.OPEN_FILE_MARGIN)  # exactly enough
    with pytest.raises(sweep.OpenFileLimitError):
        check_open_files(100 - sweep.POOL_HEADROOM - sweep.OPEN_FILE_MARGIN + 1)


@pytest.mark.asyncio
async def test_check_output_runs_before_the_warmup():
    names: list[str] = []
    fake = FakeBench()

    def refuse(name: str) -> None:
        names.append(name)
        raise FileExistsError(name)

    with pytest.raises(FileExistsError):
        await sweep_against(
            fake, items=make_items(3), rates=[math.inf], warmup=1, check_output=refuse
        )
    assert names == ["nanoserve__unknown__fake__sharegpt.json"]
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_a_sample_that_does_not_split_is_an_error():
    with pytest.raises(ValueError, match="split"):
        await sweep_against(FakeBench(), items=make_items(6), rates=[math.inf, 1.0], warmup=1)


# --- run_ours ----------------------------------------------------------------------------------

FAKE_SERVER = textwrap.dedent(
    """
    import json, os, signal, subprocess, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    if os.environ.get("FAKE_EXIT"):
        print("fake server refuses to start", flush=True)
        sys.exit(3)
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.environ["FAKE_PIDFILE"], "w") as handle:
        json.dump({"server": os.getpid(), "grandchild": grandchild.pid}, handle)
    if os.environ.get("FAKE_IGNORE_TERM"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        def shut_down(signum, frame):
            print("fake server shutting down", flush=True)
            sys.exit(0)

        signal.signal(signal.SIGTERM, shut_down)
    print("fake server up on " + os.environ["PORT"], flush=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"status": "ok"} if self.path == "/health" else {"data": [{"id": "fake"}]}
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    HTTPServer(("127.0.0.1", int(os.environ["PORT"])), Handler).serve_forever()
    """
)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_gone(pid: int, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return not alive(pid)


def parse_server_pid(output: str) -> int | None:
    """The server pid of run_ours's ``serving ... (pid N, ...)`` line, if it was printed."""
    match = re.search(r"serving .* \(pid (\d+)", output)
    return int(match.group(1)) if match else None


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    """Point ``--serve`` at the throwaway script; returns the pid file the script writes."""
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)
    pidfile = tmp_path / "pids.json"
    monkeypatch.setattr(run_ours, "SERVER_ARGV", [sys.executable, str(script)])
    monkeypatch.setenv("FAKE_PIDFILE", str(pidfile))
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    return pidfile


def cli(tmp_path: pathlib.Path, *extra: str) -> list[str]:
    return [
        "--dataset-path",
        str(FIXTURE),
        "--dataset-sha256",
        "none",
        "--num-requests",
        "2",
        "--rates",
        "inf",
        "--warmup",
        "1",
        "--out-dir",
        str(tmp_path / "out"),
        "--server-log",
        str(tmp_path / "server.log"),
        "--health-interval",
        "0.05",
        *extra,
    ]


def test_run_ours_against_a_base_url_writes_the_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    fake = FakeBench()
    with UvicornServer(fake.app) as server:
        code = run_ours.main(["--base-url", server.url, "--model-label", "label x", *cli(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    files = list((tmp_path / "out").glob("*.json"))
    assert [f.name for f in files] == ["nanoserve__unknown__label-x__sharegpt.json"]
    assert str(files[0]) in out
    assert "rate inf" in out and "2/2 ok" in out  # one line per point
    data = strict_loads(files[0].read_text())
    assert data["workload"]["file_sha256"] is None  # --dataset-sha256 none is recorded as null
    assert data["workload"]["num_requests"] == 2
    assert load_results(tmp_path / "out")
    assert len(fake.bodies) == 1 + 2  # warmup plus one point


def test_run_ours_refuses_an_existing_file_before_the_warmup(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    fake = FakeBench()
    with UvicornServer(fake.app) as server:
        args = ["--base-url", server.url, *cli(tmp_path)]
        assert run_ours.main(args) == 0
        sent = len(fake.bodies)
        assert run_ours.main(args) != 0
        assert len(fake.bodies) == sent  # the second run sent nothing
        assert "--overwrite" in capsys.readouterr().err
        assert run_ours.main([*args, "--overwrite"]) == 0
    assert len(fake.bodies) == 2 * sent


def test_run_ours_stops_unless_health_is_200(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    fake = FakeBench(health=[503])
    with UvicornServer(fake.app) as server:
        code = run_ours.main(["--base-url", server.url, *cli(tmp_path)])
    assert code != 0
    assert "health" in capsys.readouterr().err
    assert fake.bodies == []
    assert not list((tmp_path / "out").glob("*.json"))


def test_serve_refuses_busy_port(tmp_path, monkeypatch, capsys):
    started: list[Any] = []

    def no_spawn(*args, **kwargs):
        started.append(args)
        raise AssertionError("a server was started on a busy port")

    monkeypatch.setattr(run_ours.subprocess, "Popen", no_spawn)
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(["--serve", "whatever", "--port", str(server.port), *cli(tmp_path)])
    assert code != 0 and started == []
    assert str(server.port) in capsys.readouterr().err


def test_serve_starts_a_child_on_a_free_port_and_logs_to_server_log(
    tmp_path, fake_server, monkeypatch, capsys
):
    seen: dict[str, Any] = {}
    real_popen = subprocess.Popen

    def spy(argv, **kwargs):
        if "env" in kwargs:  # the server child, not a git call of the stamp
            seen["env"], seen["kwargs"] = kwargs["env"], kwargs
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(run_ours.subprocess, "Popen", spy)
    code = run_ours.main(["--serve", "model-dir", *cli(tmp_path)])
    out = capsys.readouterr()
    assert code == 0, out.err
    env, kwargs = seen["env"], seen["kwargs"]
    assert env["MODEL_ID"] == "model-dir" and env["HOST"] == "127.0.0.1"
    assert int(env["PORT"]) > 0
    assert kwargs["start_new_session"] is True
    assert kwargs["stdout"] is not subprocess.PIPE and kwargs["stderr"] is not subprocess.PIPE
    log = (tmp_path / "server.log").read_text()
    assert f"fake server up on {env['PORT']}" in log
    pids = json.loads(fake_server.read_text())
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])  # normal exit also stops it


def test_serve_kills_the_child_and_its_group_when_the_sweep_raises(
    tmp_path, fake_server, monkeypatch
):
    async def boom(*args, **kwargs):
        raise RuntimeError("the sweep failed")

    monkeypatch.setattr(run_ours, "run_sweep", boom)
    code = run_ours.main(["--serve", "model-dir", *cli(tmp_path)])
    assert code != 0
    pids = json.loads(fake_server.read_text())
    assert wait_gone(pids["server"]), "the server child is still running"
    assert wait_gone(pids["grandchild"]), "the server's own child is still running"


def test_serve_sigkills_a_child_that_ignores_sigterm(tmp_path, fake_server, monkeypatch):
    monkeypatch.setenv("FAKE_IGNORE_TERM", "1")
    monkeypatch.setattr(run_ours, "KILL_GRACE_S", 0.5)
    started = time.monotonic()
    assert run_ours.main(["--serve", "model-dir", *cli(tmp_path)]) == 0
    assert time.monotonic() - started < 20
    pids = json.loads(fake_server.read_text())
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])


def test_serve_reports_a_child_that_exits_during_startup(
    tmp_path, fake_server, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_EXIT", "1")
    started = time.monotonic()
    code = run_ours.main(["--serve", "model-dir", "--startup-timeout", "60", *cli(tmp_path)])
    assert time.monotonic() - started < 30  # it did not wait for the timeout
    assert code != 0
    assert "server.log" in capsys.readouterr().err
    assert "refuses to start" in (tmp_path / "server.log").read_text()


def test_serve_times_out_when_the_child_never_answers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    spawned: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def spy(argv, **kwargs):
        proc = real_popen(argv, **kwargs)
        if "env" in kwargs:  # the server child, not a git call of the stamp
            spawned.append(proc)
        return proc

    monkeypatch.setattr(run_ours.subprocess, "Popen", spy)
    monkeypatch.setattr(
        run_ours, "SERVER_ARGV", [sys.executable, "-c", "import time; time.sleep(600)"]
    )
    code = run_ours.main(["--serve", "model-dir", "--startup-timeout", "1", *cli(tmp_path)])
    assert code != 0
    assert "startup" in capsys.readouterr().err
    assert len(spawned) == 1 and wait_gone(spawned[0].pid)


def test_run_ours_serve_tiny_end_to_end(tmp_path):
    checkpoint = write_tiny_engine_checkpoint(tmp_path / "tiny")
    out_dir = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "NANOSERVE_GIT_COMMIT"}
    env["NANOSERVE_DEVICE"] = "cpu"
    # The fixture under the tiny tokenizer (one token per character) keeps 22 entries; the run
    # needs 1 warmup + 6 requests.
    argv = [
        sys.executable,
        "-m",
        "bench.run_ours",
        "--serve",
        str(checkpoint),
        "--dataset-path",
        str(FIXTURE),
        "--dataset-sha256",
        "none",
        "--num-requests",
        "6",
        "--rates",
        "inf",
        "--warmup",
        "1",
        "--startup-timeout",
        "60",
        "--out-dir",
        str(out_dir),
        "--model-label",
        "tiny",
    ]
    log_path = tmp_path / "run_ours.out"
    server_log = tmp_path / "server.log"
    argv += ["--server-log", str(server_log)]
    server_pid = None
    with open(log_path, "w") as stdout:
        proc = subprocess.Popen(
            argv,
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    try:
        try:
            proc.wait(timeout=240)
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGTERM)  # run_ours stops its server on SIGTERM
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                pass
            pytest.fail("run_ours did not finish within 240 s")
        output = log_path.read_text()
        assert proc.returncode == 0, output
        server_pid = parse_server_pid(output)
        match = re.search(r"serving .* on http://127\.0\.0\.1:(\d+) \(pid", output)
        assert match and server_pid, output
        # run_ours has exited: its server must be gone already, not killed by the cleanup below.
        assert wait_gone(server_pid, 10), "the server process outlived run_ours"
        listening = subprocess.run(
            ["lsof", "-ti", f"tcp:{match.group(1)}", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert listening.stdout.split() == [], "something still listens on the server's port"
    finally:
        # The server runs in its own session, so killing run_ours's group does not reach it.
        server_pid = server_pid or parse_server_pid(log_path.read_text())
        for group in (proc.pid, server_pid):
            if group:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(group, signal.SIGKILL)
        proc.wait()
    files = list(out_dir.glob("*.json"))
    assert len(files) == 1, output
    data = strict_loads(files[0].read_text())
    assert len(data["points"]) == 1
    assert all(point["num_failed"] == 0 for point in data["points"]), data["points"]
    assert data["points"][0]["num_ok"] == 6
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert data["server"]["env"]["git_commit"] == head
    assert data["hardware"].endswith("(CPU)")
    assert data["server"]["engine"]["device"] == "cpu"
    assert data["points"][0]["preemptions"] is not None
    assert server_log.is_file() and not (out_dir / "server.log").exists()
    assert load_results(out_dir)


# --- review fixes: signals, early failures, record keeping -----------------------------------

DRIVER = textwrap.dedent(
    """
    import asyncio, os, sys
    from bench import run_ours

    if os.environ.get("DRIVER_KILL_GRACE"):
        run_ours.KILL_GRACE_S = float(os.environ["DRIVER_KILL_GRACE"])
    run_ours.SERVER_ARGV = [sys.executable, sys.argv[1]]
    run_ours.tokenizer_encoder = lambda model: str.split

    async def hang(*args, **kwargs):
        print("SWEEP STARTED", flush=True)
        try:
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            if os.environ.get("DRIVER_SLOW_CANCEL"):
                # cancelling a real sweep takes a while (open requests, the HTTP client)
                await asyncio.sleep(float(os.environ["DRIVER_SLOW_CANCEL"]))
            raise

    run_ours.run_sweep = hang
    sys.exit(run_ours.main(sys.argv[2:]))
    """
)


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM, signal.SIGINT])
def test_a_signal_to_run_ours_stops_the_server_it_started(tmp_path, sig):
    (tmp_path / "fake_server.py").write_text(FAKE_SERVER)
    (tmp_path / "driver.py").write_text(DRIVER)
    pidfile = tmp_path / "pids.json"
    env = {**os.environ, "FAKE_PIDFILE": str(pidfile)}
    out_path = tmp_path / "driver.out"
    with open(out_path, "w") as stdout:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(tmp_path / "driver.py"),
                str(tmp_path / "fake_server.py"),
                *cli(tmp_path, "--serve", "m"),
            ],
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 60
        while "SWEEP STARTED" not in out_path.read_text():
            assert proc.poll() is None and time.monotonic() < deadline, out_path.read_text()
            time.sleep(0.1)
        proc.send_signal(sig)
        proc.wait(timeout=30)
        pids = json.loads(pidfile.read_text())
        assert wait_gone(pids["server"]), f"{sig.name} left the server running"
        assert wait_gone(pids["grandchild"]), f"{sig.name} left the server's child running"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        if pidfile.exists():
            for pid in json.loads(pidfile.read_text()).values():
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)  # the server leads its own group
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
        proc.wait()


@pytest.mark.parametrize(
    "signals",
    [(signal.SIGTERM, signal.SIGTERM), (signal.SIGHUP, signal.SIGINT)],
    ids=["term-term", "hup-int"],
)
def test_a_second_signal_during_teardown_still_kills_the_server(tmp_path, signals):
    """A server that ignores SIGTERM is killed after the grace, however many signals arrive."""
    (tmp_path / "fake_server.py").write_text(FAKE_SERVER)
    (tmp_path / "driver.py").write_text(DRIVER)
    pidfile = tmp_path / "pids.json"
    env = {
        **os.environ,
        "FAKE_PIDFILE": str(pidfile),
        "FAKE_IGNORE_TERM": "1",
        "DRIVER_KILL_GRACE": "3",
    }
    out_path = tmp_path / "driver.out"
    with open(out_path, "w") as stdout:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(tmp_path / "driver.py"),
                str(tmp_path / "fake_server.py"),
                *cli(tmp_path, "--serve", "m"),
            ],
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 60
        while "SWEEP STARTED" not in out_path.read_text():
            assert proc.poll() is None and time.monotonic() < deadline, out_path.read_text()
            time.sleep(0.1)
        proc.send_signal(signals[0])
        time.sleep(1.0)  # teardown has started: the server ignored SIGTERM and is being waited for
        assert proc.poll() is None
        proc.send_signal(signals[1])
        proc.wait(timeout=30)
        pids = json.loads(pidfile.read_text())
        assert wait_gone(pids["server"]), "a second signal left the server running"
        assert wait_gone(pids["grandchild"]), "a second signal left the server's child running"
        assert "Traceback" not in out_path.read_text(), out_path.read_text()
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        if pidfile.exists():
            for pid in json.loads(pidfile.read_text()).values():
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
        proc.wait()


def _start_driver(tmp_path, argv_prefix, env_extra=None):
    """Start the driver in its own session; returns ``(proc, out_path, pidfile)`` once the sweep runs."""
    (tmp_path / "fake_server.py").write_text(FAKE_SERVER)
    (tmp_path / "driver.py").write_text(DRIVER)
    pidfile = tmp_path / "pids.json"
    env = {
        **os.environ,
        "FAKE_PIDFILE": str(pidfile),
        "DRIVER_KILL_GRACE": "3",
        "DRIVER_SLOW_CANCEL": "1",
        **(env_extra or {}),
    }
    out_path = tmp_path / "driver.out"
    with open(out_path, "w") as stdout:
        proc = subprocess.Popen(
            [
                *argv_prefix,
                str(tmp_path / "driver.py"),
                str(tmp_path / "fake_server.py"),
                *cli(tmp_path, "--serve", "m"),
            ],
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 120
    while "SWEEP STARTED" not in out_path.read_text():
        assert proc.poll() is None and time.monotonic() < deadline, out_path.read_text()
        time.sleep(0.1)
    return proc, out_path, pidfile


def _kill_leftovers(proc, pidfile):
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    if pidfile.exists():
        for pid in json.loads(pidfile.read_text()).values():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
    proc.wait()


def _assert_server_stopped(tmp_path, pidfile, out_path, what):
    pids = json.loads(pidfile.read_text())
    assert wait_gone(pids["server"]), f"{what} left the server running"
    assert wait_gone(pids["grandchild"]), f"{what} left the server's child running"
    server_log = (tmp_path / "server.log").read_text()
    assert "fake server shutting down" in server_log, server_log
    assert "Traceback" not in out_path.read_text(), out_path.read_text()


@pytest.mark.parametrize("sig", run_ours.STOP_SIGNALS)
def test_the_first_stop_signal_makes_every_stop_signal_ignored_before_it_unwinds(sig):
    """So a second signal cannot interrupt the unwind into the server teardown."""
    saved = {s: signal.getsignal(s) for s in run_ours.STOP_SIGNALS}
    try:
        for s in run_ours.STOP_SIGNALS:
            signal.signal(s, run_ours._on_signal)
        with pytest.raises(SystemExit) as raised:
            run_ours._on_signal(sig, None)
        assert raised.value.code == 128 + sig
        assert {s: signal.getsignal(s) for s in run_ours.STOP_SIGNALS} == dict.fromkeys(
            run_ours.STOP_SIGNALS, signal.SIG_IGN
        )
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)


@pytest.mark.parametrize(
    "sig,code",
    [(signal.SIGTERM, 128 + signal.SIGTERM), (signal.SIGINT, 128 + signal.SIGINT)],
    ids=["term-term", "int-int"],
)
def test_two_back_to_back_stop_signals_still_stop_the_server(tmp_path, sig, code):
    """The second signal lands while the first one's exit is unwinding; teardown must still run."""
    proc, out_path, pidfile = _start_driver(tmp_path, [sys.executable])
    try:
        proc.send_signal(sig)
        time.sleep(0.05)  # two instant signals would merge into one; this lands in the unwind
        proc.send_signal(sig)
        assert proc.wait(timeout=30) == code
        _assert_server_stopped(tmp_path, pidfile, out_path, f"two {sig.name}")
    finally:
        _kill_leftovers(proc, pidfile)


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["term", "int"])
def test_a_signal_to_uv_run_and_its_python_child_at_once_stops_the_server(tmp_path, sig):
    """What ``pkill -f`` (or Ctrl-C) does: ``uv run`` and python get the signal together."""
    proc, out_path, pidfile = _start_driver(tmp_path, ["uv", "run", "--no-sync", "python"])
    try:
        children = subprocess.run(
            ["pgrep", "-P", str(proc.pid)], capture_output=True, text=True, check=False
        ).stdout.split()
        assert children, "uv run has no child process"
        os.kill(proc.pid, sig)
        for child in children:
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(child), sig)
        proc.wait(timeout=30)
        _assert_server_stopped(tmp_path, pidfile, out_path, f"{sig.name} to uv and python")
    finally:
        _kill_leftovers(proc, pidfile)


def test_a_server_that_died_mid_sweep_does_not_hide_the_real_error(
    tmp_path, fake_server, monkeypatch, capsys
):
    """``killpg`` on a group of only a zombie is EPERM on macOS; the sweep's error still shows."""

    async def server_dies_then_boom(*args, **kwargs):
        pids = json.loads(fake_server.read_text())
        for pid in (pids["server"], pids["grandchild"]):
            os.kill(pid, signal.SIGKILL)
        await asyncio.sleep(0.5)  # the leader stays an unreaped zombie of this process
        raise RuntimeError("boom")

    monkeypatch.setattr(run_ours, "run_sweep", server_dies_then_boom)
    code = run_ours.main(["--serve", "model-dir", *cli(tmp_path)])
    assert code != 0
    assert "boom" in capsys.readouterr().err


class SpawnSpy:
    """Record the server children ``run_ours`` starts (a Popen with ``env``), not git calls."""

    def __init__(self, monkeypatch):
        self.spawned: list[Any] = []
        real_popen = subprocess.Popen

        def spy(argv, **kwargs):
            if "env" in kwargs:
                self.spawned.append(argv)
                raise AssertionError("a server was started although the run could not succeed")
            return real_popen(argv, **kwargs)

        monkeypatch.setattr(run_ours.subprocess, "Popen", spy)


@pytest.mark.parametrize(
    "bad",
    [
        ["--slo-ttft-ms", "inf"],
        ["--slo-ttft-ms", "0"],
        ["--slo-ttft-ms", "-5"],
        ["--slo-tpot-ms", "nan"],
        ["--slo-tpot-ms", "0"],
        ["--temperature", "-1"],
        ["--temperature", "inf"],
        ["--request-timeout", "nan"],
        ["--request-timeout", "0"],
        ["--health-interval", "0"],
        ["--health-interval", "inf"],
        ["--startup-timeout", "nan"],
        ["--startup-timeout", "0"],
        ["--startup-timeout", "-3"],
    ],
)
def test_bad_settings_fail_before_any_server_starts(tmp_path, monkeypatch, capsys, bad):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    spy = SpawnSpy(monkeypatch)
    code = run_ours.main(["--serve", "model-dir", *cli(tmp_path), *bad])
    assert code != 0 and spy.spawned == []
    assert bad[0] in capsys.readouterr().err


def test_a_low_open_file_limit_fails_before_any_server_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    monkeypatch.setattr(sweep.resource, "getrlimit", lambda which: (50, 50))
    spy = SpawnSpy(monkeypatch)
    code = run_ours.main(["--serve", "model-dir", *cli(tmp_path, "--num-requests", "20")])
    assert code != 0 and spy.spawned == []
    assert "ulimit -n" in capsys.readouterr().err


def test_too_few_dataset_survivors_fail_before_any_server_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    spy = SpawnSpy(monkeypatch)
    code = run_ours.main(["--serve", "model-dir", *cli(tmp_path, "--num-requests", "500")])
    assert code != 0 and spy.spawned == []
    assert "pass the filters" in capsys.readouterr().err


def test_a_missing_dataset_fails_before_any_server_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    spy = SpawnSpy(monkeypatch)
    code = run_ours.main(
        ["--serve", "model-dir", *cli(tmp_path, "--dataset-path", str(tmp_path / "missing.json"))]
    )
    assert code != 0 and spy.spawned == []


def test_the_dataset_is_sampled_and_freed_before_the_server_starts(
    tmp_path, fake_server, monkeypatch
):
    events: list[str] = []

    def encoder(model):
        events.append(f"tokenizer {model}")
        return str.split

    real_popen = subprocess.Popen

    def spy(argv, **kwargs):
        if "env" in kwargs:
            events.append("spawn")
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(run_ours, "tokenizer_encoder", encoder)
    monkeypatch.setattr(run_ours.subprocess, "Popen", spy)
    assert run_ours.main(["--serve", "model-dir", *cli(tmp_path)]) == 0
    assert events == ["tokenizer model-dir", "spawn"]  # the tokenizer defaults to --serve


def test_base_url_mode_gates_on_health_before_sampling(tmp_path, monkeypatch):
    def refuse(model):
        raise AssertionError("sampled although /health was not 200")

    monkeypatch.setattr(run_ours, "tokenizer_encoder", refuse)
    with UvicornServer(FakeBench(health=[503]).app) as server:
        assert run_ours.main(["--base-url", server.url, *cli(tmp_path)]) != 0


def test_the_server_log_defaults_outside_bench_results():
    args = run_ours.build_parser().parse_args(["--num-requests", "1", "--rates", "1"])
    assert args.server_log == pathlib.Path("artifacts/bench/server.log")
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "bench/results/server.log"], cwd=ROOT, check=False
    )
    assert ignored.returncode == 0  # a stray log in bench/results is never committed
    kept = subprocess.run(
        ["git", "check-ignore", "-q", "bench/results/x.json"], cwd=ROOT, check=False
    )
    assert kept.returncode == 1  # the results themselves stay committed


def test_the_nanoserve_environment_is_printed_and_recorded(
    tmp_path, fake_server, monkeypatch, capsys
):
    monkeypatch.setenv("NANOSERVE_DEVICE", "cpu")
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "16")
    assert run_ours.main(["--serve", "model-dir", *cli(tmp_path)]) == 0
    out = capsys.readouterr().out
    serving = next(line for line in out.splitlines() if line.startswith("serving "))
    assert "NANOSERVE_BLOCK_SIZE=16 NANOSERVE_DEVICE=cpu" in serving
    data = strict_loads(next((tmp_path / "out").glob("*.json")).read_text())
    assert data["server_env_overrides"] == {"NANOSERVE_BLOCK_SIZE": "16", "NANOSERVE_DEVICE": "cpu"}


def test_base_url_mode_cannot_know_the_server_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(
            [
                "--base-url",
                server.url,
                *cli(tmp_path, "--request-timeout", "77", "--health-interval", "0.25"),
            ]
        )
    assert code == 0
    data = strict_loads(next((tmp_path / "out").glob("*.json")).read_text())
    assert data["server_env_overrides"] is None
    assert data["client_settings"] == {"request_timeout_s": 77.0, "health_interval_s": 0.25}
    assert load_results(tmp_path / "out")  # the report ignores the new keys


def test_a_custom_dataset_hash_is_recorded_and_the_pinned_revision_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    digest = file_sha256(FIXTURE)
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(["--base-url", server.url, *cli(tmp_path, "--dataset-sha256", digest)])
    assert code == 0
    workload = strict_loads(next((tmp_path / "out").glob("*.json")).read_text())["workload"]
    assert workload["file_sha256"] == digest
    assert workload["revision"] is None  # the pinned revision does not describe this file
    assert workload["verified"] is True
    assert workload["file_name"] == FIXTURE.name


def test_an_unverified_dataset_records_no_revision_and_no_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(["--base-url", server.url, *cli(tmp_path, "--dataset-sha256", "none")])
    assert code == 0
    workload = strict_loads(next((tmp_path / "out").glob("*.json")).read_text())["workload"]
    assert workload["revision"] is None
    assert workload["file_sha256"] is None
    assert workload["verified"] is False
    assert workload["file_name"] == FIXTURE.name
    assert load_results(tmp_path / "out")  # the report reads the new keys


def test_the_pinned_download_is_recorded_as_verified_with_the_pinned_revision(monkeypatch):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    monkeypatch.setattr(run_ours, "download_sharegpt", lambda: FIXTURE)
    monkeypatch.setattr(run_ours, "sample_sharegpt", lambda path, **kw: make_items(4))
    args = run_ours.build_parser().parse_args(
        ["--base-url", "http://x", "--num-requests", "2", "--rates", "inf", "--warmup", "1"]
    )
    _, workload = run_ours.prepare(args, "tok")
    assert workload["verified"] is True
    assert workload["file_sha256"] == SHAREGPT_SHA256
    assert workload["revision"] == SHAREGPT_REVISION
    assert workload["file_name"] == FIXTURE.name


@pytest.mark.asyncio
async def test_client_env_is_taken_before_the_warmup(monkeypatch):
    fake = FakeBench()
    seen: list[int] = []
    real = sweep.client_env

    def spy():
        seen.append(len(fake.bodies))
        return real()

    monkeypatch.setattr(sweep, "client_env", spy)
    await sweep_against(fake, items=make_items(3), rates=[math.inf], warmup=1)
    assert seen == [0]


def test_a_failed_write_dumps_the_result_and_exits_non_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    monkeypatch.setattr(run_ours, "FAILED_DIR", tmp_path / "failed")

    def broken(result, out_dir, *, overwrite=False):
        raise ValueError("Out of range float values are not JSON compliant")

    monkeypatch.setattr(run_ours, "write_results", broken)
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(["--base-url", server.url, *cli(tmp_path)])
    assert code != 0
    dumps = list((tmp_path / "failed").glob("failed-*.json"))
    assert len(dumps) == 1
    assert json.loads(dumps[0].read_text())["points"]  # the measurement is not lost
    assert str(dumps[0]) in capsys.readouterr().err


def test_make_bench_passes_the_model_label():
    out = subprocess.run(
        ["make", "-n", "bench"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    assert "--model-label Qwen/Qwen3-0.6B" in out


def test_a_failed_dump_reports_both_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x")
    monkeypatch.setattr(run_ours, "FAILED_DIR", blocker / "failed")

    def broken(result, out_dir, *, overwrite=False):
        raise ValueError("cannot write the results")

    monkeypatch.setattr(run_ours, "write_results", broken)
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(["--base-url", server.url, *cli(tmp_path)])
    err = capsys.readouterr().err
    assert code != 0
    assert "cannot write the results" in err
    assert "could not save" in err and "not_a_directory" in err
