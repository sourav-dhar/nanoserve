"""Benchmark a nanoserve server: sample the workload, sweep the request rates, write the JSON.

    python -m bench.run_ours --serve ./models/Qwen__Qwen3-0.6B --num-requests 100 --rates 1,2,4,inf
    python -m bench.run_ours --base-url http://127.0.0.1:8000 --num-requests 100 --rates 1,2,4,inf

With ``--serve MODEL_ID`` the command starts ``python -m nanoserve.server.api`` itself, on a free
port, in its own process group, with its output in ``<out-dir>/server.log`` (never a pipe nobody
reads), waits for ``/health``, and stops the whole group when the run ends for any reason:
SIGTERM, then SIGKILL after ``KILL_GRACE_S``. With ``--base-url`` it uses a server that is already
running and stops before the warmup unless that server's ``/health`` answers 200.

The sample is ``warmup + num_requests * len(rates)`` ShareGPT items (``bench.sweep`` splits it);
the results go to ``--out-dir`` under the name ``bench.sweep.result_file_name`` gives, and an
existing file is refused (before the warmup) unless ``--overwrite`` is given.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from bench.harness import read_health, served_model
from bench.sweep import parse_rates, run_sweep, write_results
from bench.workloads.sharegpt import (
    SHAREGPT_SHA256,
    download_sharegpt,
    sample_sharegpt,
    tokenizer_encoder,
    workload_meta,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
HOST = "127.0.0.1"
SERVER_ARGV = [sys.executable, "-m", "nanoserve.server.api"]
# Seconds between SIGTERM and SIGKILL when the server is stopped (a chosen value).
KILL_GRACE_S = 30.0
# Seconds between two ``/health`` polls while the server starts (a chosen value).
STARTUP_POLL_S = 0.5
# Exit code of a run stopped by SIGTERM: 128 plus the signal number, as a shell reports it.
SIGTERM_EXIT = 128 + signal.SIGTERM


class ServerError(RuntimeError):
    """The server this command started did not come up."""


def free_port() -> int:
    """A port the OS has just handed out (``bind`` to port 0). It is free until someone takes it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def port_in_use(port: int) -> bool:
    """True when something accepts connections on ``127.0.0.1:port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        return sock.connect_ex((HOST, port)) == 0


def _signal_group(pid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, sig)


def stop_server(proc: subprocess.Popen) -> None:
    """SIGTERM the server's process group, SIGKILL it after ``KILL_GRACE_S``, and reap it.

    The group is signalled, not just the child, so a process the server started (a uvicorn
    worker, a compile helper) cannot outlive it. The SIGKILL goes to the group even when the
    leader exited on SIGTERM, because a member may have ignored it.
    """
    _signal_group(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(KILL_GRACE_S)
    _signal_group(proc.pid, signal.SIGKILL)
    proc.wait()


@contextlib.contextmanager
def start_server(model_id: str, port: int, log_path: Path) -> Iterator[subprocess.Popen]:
    """Start the server as a child in its own session; stop its whole group on exit."""
    env = {
        **os.environ,
        "MODEL_ID": model_id,
        "HOST": HOST,
        "PORT": str(port),
        "PYTHONUNBUFFERED": "1",
    }
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            SERVER_ARGV,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        yield proc
    finally:
        stop_server(proc)


async def wait_until_ready(
    proc: subprocess.Popen, base_url: str, timeout: float, log_path: Path
) -> None:
    """Wait for ``/health`` to answer 200, failing at once if the child has exited."""
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient() as client:
        while True:
            code = proc.poll()
            if code is not None:
                raise ServerError(f"the server exited with code {code} at startup; see {log_path}")
            if await read_health(client, base_url) is not None:
                return
            if time.monotonic() > deadline:
                raise ServerError(
                    f"server startup did not finish within {timeout:g} s; see {log_path}"
                )
            await asyncio.sleep(STARTUP_POLL_S)


def _rate_text(rate: Any) -> str:
    return rate if isinstance(rate, str) else f"{rate:g}"


def _number(value: Any) -> str:
    return "n/a" if value is None else f"{value:g}"


def print_point(point: dict[str, Any]) -> None:
    print(
        f"rate {_rate_text(point['request_rate'])}: {point['num_ok']}/{point['num_requests']} ok, "
        f"{_number(point['output_throughput'])} tok/s, p95 TTFT {_number(point['ttft_ms_p95'])} ms, "
        f"{_number(point['duration_s'])} s",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--base-url", help=f"a running server (default {DEFAULT_BASE_URL})")
    where.add_argument("--serve", metavar="MODEL_ID", help="start the server on this model")
    parser.add_argument("--port", type=int, default=0, help="with --serve; 0 asks the OS (default)")
    parser.add_argument("--startup-timeout", type=float, default=300.0, help="seconds, --serve")
    parser.add_argument(
        "--dataset-path", help="a ShareGPT JSON file (default: download the pinned one)"
    )
    parser.add_argument(
        "--dataset-sha256",
        help="expected sha256 of --dataset-path (default: the pinned one; 'none' skips the check)",
    )
    parser.add_argument("--tokenizer", help="default: the served model id")
    parser.add_argument("--num-requests", type=int, required=True, help="requests per point")
    parser.add_argument("--rates", type=parse_rates, required=True, help="e.g. 1,2,4,inf")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=200.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--health-interval", type=float, default=0.5)
    parser.add_argument("--model-label", help="default: the served model id")
    parser.add_argument("--out-dir", type=Path, default=Path("bench/results"))
    parser.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    return parser


def resolve_dataset(args: argparse.Namespace) -> tuple[Path, str | None, str | None]:
    """``(path, expected sha256 for the sampler, sha256 to record)``: the file is hashed once.

    Without ``--dataset-path`` the pinned file is downloaded and verified by
    ``download_sharegpt`` (its one hash), so the sampler is told to skip its own check.
    """
    if args.dataset_path is None:
        if args.dataset_sha256 is not None:
            raise ValueError("--dataset-sha256 needs --dataset-path")
        return download_sharegpt(), None, SHAREGPT_SHA256
    expected = args.dataset_sha256 or SHAREGPT_SHA256
    expected = None if expected == "none" else expected
    return Path(args.dataset_path), expected, expected


async def run(args: argparse.Namespace, base_url: str) -> int:
    """Everything after the server is up: sample, sweep, write."""
    async with httpx.AsyncClient() as client:
        if await read_health(client, base_url) is None:
            raise RuntimeError(f"{base_url}/health is not answering 200; the server is not ready")
        model = await served_model(client, base_url)

    path, expected_sha, recorded_sha = resolve_dataset(args)
    total = args.warmup + args.num_requests * len(args.rates)
    items = sample_sharegpt(
        path,
        num_requests=total,
        seed=args.seed,
        encode=tokenizer_encoder(args.tokenizer or model),
        expected_sha256=expected_sha,
    )
    workload = workload_meta(items, seed=args.seed, path_sha256=recorded_sha)

    def refuse_existing(name: str) -> None:
        target = args.out_dir / name
        if target.exists() and not args.overwrite:
            raise FileExistsError(f"{target} already exists; pass --overwrite to replace it")

    result = await run_sweep(
        base_url,
        engine="nanoserve",
        items=items,
        workload=workload,
        rates=args.rates,
        seed=args.seed,
        temperature=args.temperature,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        warmup=args.warmup,
        request_timeout=args.request_timeout,
        health_interval=args.health_interval,
        model_label=args.model_label,
        check_output=refuse_existing,
        progress=print_point,
    )
    written = write_results(result, args.out_dir, overwrite=args.overwrite)
    print(f"wrote {written}", flush=True)
    return 0


async def serve_and_run(args: argparse.Namespace) -> int:
    port = args.port or free_port()
    if args.port and port_in_use(port):
        raise ServerError(f"port {port} on {HOST} is already in use; pick another or use --port 0")
    base_url = f"http://{HOST}:{port}"
    log_path = args.out_dir / "server.log"
    with start_server(args.serve, port, log_path) as proc:
        print(f"serving {args.serve} on {base_url} (pid {proc.pid}, log {log_path})", flush=True)
        await wait_until_ready(proc, base_url, args.startup_timeout, log_path)
        return await run(args, base_url)


def _on_sigterm(signum: int, frame: Any) -> None:
    raise SystemExit(SIGTERM_EXIT)  # unwinds through ``start_server``'s finally


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup < 0 or args.num_requests < 1:
        print("error: --warmup must be 0 or more and --num-requests 1 or more", file=sys.stderr)
        return 2
    previous = None
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.serve is not None:
            # A SIGTERM to this command must stop the server it started, so it unwinds.
            with contextlib.suppress(ValueError):  # not the main thread: keep the default
                previous = signal.signal(signal.SIGTERM, _on_sigterm)
            return asyncio.run(serve_and_run(args))
        return asyncio.run(run(args, (args.base_url or DEFAULT_BASE_URL).rstrip("/")))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
