"""The smoke script (``scripts/smoke.sh``), its response checks and the tiny-checkpoint helper.

The unit tests feed ``scripts/smoke_check.py`` good bodies and deliberately broken ones: every
check must reject what it is meant to reject, so a broken usage chunk cannot pass. The shell
tests run the real script against the real server over a tiny CPU checkpoint (no network, no
weights). Every wait is bounded: the scripts' own timeouts sit inside ``subprocess.run(timeout=)``.

Hygiene: the child's environment is built from the parent's without ``MODEL_ID``, ``HOST``,
``PORT`` and any ``NANOSERVE_*`` variable, so a developer's shell cannot leak into a run.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time

import pytest

from scripts import make_tiny_checkpoint, smoke_check
from scripts.smoke_check import SmokeCheckError

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMOKE = ROOT / "scripts" / "smoke.sh"
MODEL = "tiny-model"

needs_tools = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("curl") is None,
    reason="smoke.sh needs bash and curl",
)

USAGE = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}


def models_body() -> dict:
    return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


def completion_body() -> dict:
    return {
        "id": "cmpl-1",
        "object": "text_completion",
        "model": MODEL,
        "choices": [{"index": 0, "text": " Paris", "finish_reason": "length"}],
        "usage": dict(USAGE),
    }


def chat_body() -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": dict(USAGE),
    }


def sse(events: list, *, done: bool = True) -> str:
    lines = [f"data: {json.dumps(e)}\n\n" if not isinstance(e, str) else e for e in events]
    return "".join(lines) + ("data: [DONE]\n\n" if done else "")


def stream_events() -> list[dict]:
    def chunk(text: str, finish: str | None, id_: str = "cmpl-1") -> dict:
        choice = {"index": 0, "text": text, "finish_reason": finish}
        return {"id": id_, "object": "text_completion", "choices": [choice], "usage": None}

    return [
        chunk(" Paris", None),
        chunk(" is", None),
        chunk("", "length"),
        {"id": "cmpl-1", "object": "text_completion", "choices": [], "usage": dict(USAGE)},
    ]


def oversize_body() -> dict:
    return {"error": {"message": "too long", "type": "invalid_request_error", "param": None}}


# --- the good fixtures pass ------------------------------------------------------------------


def test_good_fixtures_pass():
    smoke_check.check_models(models_body(), MODEL)
    smoke_check.check_completion(completion_body())
    smoke_check.check_chat(chat_body())
    smoke_check.check_stream(sse(stream_events()))
    smoke_check.check_oversize(400, oversize_body())


def test_chat_stream_fixture_passes():
    events = [
        {
            "id": "c1",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}],
            "usage": None,
        },
        {
            "id": "c1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": None,
        },
        {"id": "c1", "choices": [], "usage": dict(USAGE)},
    ]
    smoke_check.check_stream(sse(events))


# --- check_models ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.update(data=[]),
        lambda b: b.update(data=[{"id": "other"}]),
        lambda b: b.update(data="nope"),
        lambda b: b.pop("data"),
    ],
    ids=["empty", "wrong-id", "not-a-list", "no-data"],
)
def test_check_models_rejects(mutate):
    body = models_body()
    mutate(body)
    with pytest.raises(SmokeCheckError, match="models"):
        smoke_check.check_models(body, MODEL)


def test_check_models_rejects_a_non_object():
    with pytest.raises(SmokeCheckError):
        smoke_check.check_models([], MODEL)


# --- check_completion ------------------------------------------------------------------------


def _set(path: list, value):
    def mutate(body):
        target = body
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


BROKEN_COMPLETIONS = {
    "empty-text": _set(["choices", 0, "text"], ""),
    "no-finish": _set(["choices", 0, "finish_reason"], None),
    "no-choices": _set(["choices"], []),
    "zero-completion": lambda b: b["usage"].update(completion_tokens=0, total_tokens=5),
    "bad-total": _set(["usage", "total_tokens"], 99),
    "no-usage": lambda b: b.pop("usage"),
    "string-count": _set(["usage", "completion_tokens"], "3"),
}


@pytest.mark.parametrize("name", list(BROKEN_COMPLETIONS))
def test_check_completion_rejects(name):
    body = completion_body()
    BROKEN_COMPLETIONS[name](body)
    with pytest.raises(SmokeCheckError):
        smoke_check.check_completion(body)


# --- check_chat ------------------------------------------------------------------------------

BROKEN_CHATS = {
    "wrong-role": _set(["choices", 0, "message", "role"], "user"),
    "no-message": lambda b: b["choices"][0].pop("message"),
    "no-finish": _set(["choices", 0, "finish_reason"], None),
    "bad-total": _set(["usage", "total_tokens"], 1),
    "no-usage": lambda b: b.pop("usage"),
    "zero-completion": lambda b: b["usage"].update(completion_tokens=0, total_tokens=5),
}


@pytest.mark.parametrize("name", list(BROKEN_CHATS))
def test_check_chat_rejects(name):
    body = chat_body()
    BROKEN_CHATS[name](body)
    with pytest.raises(SmokeCheckError):
        smoke_check.check_chat(body)


# --- check_stream ----------------------------------------------------------------------------


def broken_streams() -> dict[str, str]:
    base = stream_events()
    out: dict[str, str] = {}
    out["no-done"] = sse(base, done=False)
    out["empty"] = ""
    out["not-sse-line"] = "hello\n\n" + sse(base)
    out["bad-json"] = sse(["data: {oops\n\n"] + base)
    out["data-after-done"] = sse(base) + sse(base[:1], done=False)
    no_usage = copy.deepcopy(base)[:-1]
    out["no-usage-chunk"] = sse(no_usage)
    bad_total = copy.deepcopy(base)
    bad_total[-1]["usage"]["total_tokens"] = 99
    out["usage-does-not-add-up"] = sse(bad_total)
    zero = copy.deepcopy(base)
    zero[-1]["usage"].update(completion_tokens=0, total_tokens=5)
    out["usage-zero-completion"] = sse(zero)
    missing = copy.deepcopy(base)
    del missing[-1]["usage"]["prompt_tokens"]
    out["usage-missing-count"] = sse(missing)
    with_choices = copy.deepcopy(base)
    with_choices[-1]["choices"] = [{"index": 0, "text": "x", "finish_reason": None}]
    out["usage-chunk-has-choices"] = sse(with_choices)
    not_last = copy.deepcopy(base)
    not_last[-1], not_last[-2] = not_last[-2], not_last[-1]
    out["usage-before-finish"] = sse(not_last)
    two_usage = copy.deepcopy(base) + [copy.deepcopy(base[-1])]
    out["two-usage-chunks"] = sse(two_usage)
    no_finish = copy.deepcopy(base)
    no_finish[2]["choices"][0]["finish_reason"] = None
    out["no-finish-chunk"] = sse(no_finish)
    other_id = copy.deepcopy(base)
    other_id[1]["id"] = "cmpl-2"
    out["id-changes"] = sse(other_id)
    leaky = copy.deepcopy(base)
    leaky[0]["usage"] = dict(USAGE)
    out["usage-on-a-content-chunk"] = sse(leaky)
    out["error-event"] = sse([{"error": {"message": "boom"}}])
    return out


@pytest.mark.parametrize("name", list(broken_streams()))
def test_check_stream_rejects(name):
    with pytest.raises(SmokeCheckError):
        smoke_check.check_stream(broken_streams()[name])


def test_check_stream_catches_a_broken_usage_chunk_by_name():
    with pytest.raises(SmokeCheckError, match="usage"):
        smoke_check.check_stream(broken_streams()["usage-does-not-add-up"])


# --- check_oversize --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, oversize_body()),
        (500, oversize_body()),
        (422, oversize_body()),
        (400, {"detail": "x"}),
        (400, {"error": {"message": "x", "type": "server_error"}}),
        (400, {"error": "x"}),
        (400, "text"),
    ],
)
def test_check_oversize_rejects(status, body):
    with pytest.raises(SmokeCheckError):
        smoke_check.check_oversize(status, body)


# --- the CLI ---------------------------------------------------------------------------------


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "smoke_check.py"), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )


def test_cli_passes_good_and_fails_broken(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(completion_body()))
    bad = tmp_path / "bad.json"
    broken = completion_body()
    broken["usage"]["total_tokens"] = 1
    bad.write_text(json.dumps(broken))
    ok = run_cli("completion", str(good))
    assert ok.returncode == 0, ok.stderr
    failed = run_cli("completion", str(bad))
    assert failed.returncode == 1
    assert "FAILED" in failed.stderr and "total_tokens" in failed.stderr


def test_cli_models_oversize_and_stream(tmp_path):
    models = tmp_path / "m.json"
    models.write_text(json.dumps(models_body()))
    assert run_cli("models", str(models), "--served", MODEL).returncode == 0
    assert run_cli("models", str(models), "--served", "other").returncode == 1
    over = tmp_path / "o.json"
    over.write_text(json.dumps(oversize_body()))
    assert run_cli("oversize", "400", str(over)).returncode == 0
    assert run_cli("oversize", "200", str(over)).returncode == 1
    stream = tmp_path / "s.txt"
    stream.write_text(sse(stream_events()))
    assert run_cli("stream", str(stream)).returncode == 0


def test_cli_reports_an_unreadable_file(tmp_path):
    result = run_cli("completion", str(tmp_path / "missing.json"))
    assert result.returncode == 1
    assert "FAILED" in result.stderr


def test_cli_rejects_a_body_that_is_not_json(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("<html>")
    result = run_cli("chat", str(path))
    assert result.returncode == 1
    assert "JSON" in result.stderr


# --- make_tiny_checkpoint --------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_make_tiny_checkpoint_writes_a_loadable_checkpoint(tmp_path, arch, capsys):
    target = tmp_path / "ckpt"
    assert make_tiny_checkpoint.main([str(target), "--arch", arch]) == 0
    assert capsys.readouterr().out.strip() == str(target)
    assert (target / "config.json").is_file()
    assert list(target.glob("*.safetensors"))


def test_make_tiny_checkpoint_runs_as_a_script_from_any_directory(tmp_path):
    target = tmp_path / "ckpt"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_tiny_checkpoint.py"), str(target)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(target)
    assert (target / "config.json").is_file()


# --- smoke.sh --------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def clean_env(**extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"MODEL_ID", "HOST", "PORT", "SMOKE_TINY", "SMOKE_SERVER_CMD"}
        and not k.startswith("NANOSERVE_")
    }
    env["PYTHON"] = sys.executable
    env.update(extra)
    return env


def run_smoke(env: dict[str, str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SMOKE)],
        env=env,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@needs_tools
def test_smoke_tiny_passes():
    port = free_port()
    result = run_smoke(clean_env(SMOKE_TINY="1", PORT=str(port)), timeout=240)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "SMOKE OK" in result.stdout, out
    for step in range(1, 8):
        assert f"== {step}/7 " in result.stdout, out
    assert not listening(port), "the server outlived the script"


@needs_tools
def test_smoke_fails_when_the_server_dies():
    port = free_port()
    env = clean_env(
        SMOKE_TINY="1",
        PORT=str(port),
        SMOKE_SERVER_CMD="echo the-server-says-goodbye; exit 3",
    )
    start = time.monotonic()
    result = run_smoke(env, timeout=120)
    elapsed = time.monotonic() - start
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert elapsed < 60, f"took {elapsed:.0f}s: the health poll did not stop at once"
    assert "server exited" in out, out
    assert "the-server-says-goodbye" in out, out  # the log tail
    assert "SMOKE OK" not in out


@needs_tools
def test_smoke_fails_on_unreachable_model(tmp_path):
    port = free_port()
    missing = tmp_path / "no-such-model"
    env = clean_env(MODEL_ID=str(missing), PORT=str(port), HF_HUB_OFFLINE="1")
    result = run_smoke(env, timeout=120)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "SMOKE OK" not in out
    assert str(missing) in out, out
    assert "does not exist" in out or "not found" in out.lower(), out
    assert "huggingface.co" not in out, "the Hub was contacted"
    assert not listening(port)


@needs_tools
def test_leftover_server_is_killed(tmp_path):
    """A run that fails after the server came up must not leave the server listening.

    The server command serves another tiny model than the script's ``MODEL_ID``, so the script
    gets as far as ``/v1/models``, finds the wrong id and fails, with the server still running.
    """
    from tests.engine_helpers import write_tiny_engine_checkpoint

    port = free_port()
    other = write_tiny_engine_checkpoint(tmp_path / "other")
    command = f"{sys.executable} examples/serve.py --model {other} --host 127.0.0.1 --port {port}"
    env = clean_env(
        SMOKE_TINY="1", PORT=str(port), SMOKE_SERVER_CMD=command, NANOSERVE_DEVICE="cpu"
    )
    result = run_smoke(env, timeout=240)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "server healthy" in out, out  # the server did come up before the failure
    assert "models" in out and "FAILED" in out, out
    deadline = time.monotonic() + 10
    while listening(port) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not listening(port), "the server outlived the failed script"
