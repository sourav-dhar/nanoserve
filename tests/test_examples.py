"""The three examples, run the way a user runs them, against the tiny CPU model.

``stream_client`` is driven against a real uvicorn serving a tiny ``LLMEngine`` (so the SSE it
parses is the server's own) and against a small scripted HTTP server for the wire cases the real
server never produces (an ``error`` event, a stream cut short, bytes after ``[DONE]``).
``offline_generate`` runs a tiny checkpoint. ``serve`` has its ``main`` replaced, so nothing
listens. Every network wait has a timeout; the scripted server's hold on a connection is bounded.

Hygiene: ``NANOSERVE_DEVICE=cpu`` so no test picks MPS or BF16 on a Mac, and ``MODEL_ID``,
``HOST``, ``PORT`` and ``NANOSERVE_ATTENTION_BACKEND`` are pre-set through ``monkeypatch`` so
the writes ``serve.py`` makes to ``os.environ`` are undone at teardown.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import socket
import threading
import time

import httpx
import pytest

from examples import offline_generate, serve, stream_client
from nanoserve.config import SamplingParams
from nanoserve.engine import LLM, LLMEngine
from nanoserve.server.api import create_app
from tests.engine_helpers import tiny_config, write_tiny_engine_checkpoint
from tests.server_helpers import UvicornServer
from tests.tiny_tokenizer import use_kwarg_chat_template

PROMPT = "hello world"
USAGE_LINE = re.compile(
    r"usage: prompt_tokens=(?P<prompt>\d+) completion_tokens=(?P<completion>\d+) "
    r"total_tokens=(?P<total>\d+)"
)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("NANOSERVE_DEVICE", "cpu")
    monkeypatch.setenv("MODEL_ID", "env-model")
    monkeypatch.setenv("HOST", "127.0.0.9")
    monkeypatch.setenv("PORT", "8123")
    monkeypatch.setenv("NANOSERVE_ATTENTION_BACKEND", "reference")
    # A hung tiny server fails the test in 30 s, not after the client's 120 s read bound.
    monkeypatch.setattr(stream_client, "TIMEOUT", httpx.Timeout(10.0, read=30.0))


@pytest.fixture
def ckpt(tmp_path):
    return use_kwarg_chat_template(write_tiny_engine_checkpoint(tmp_path))


@pytest.fixture
def server(ckpt):
    app = create_app(engine=LLMEngine(tiny_config(ckpt)))
    with UvicornServer(app) as running:
        yield running


def unnumbered(text: str) -> str:
    """``text`` without the engine's request ids (``'async-3'``), which differ per request."""
    return re.sub(r"'async-\d+'", "'<id>'", text)


def run_client(capsys, *argv: str) -> tuple[int, str, str]:
    code = stream_client.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def nonstream_text(server, ckpt, path: str, body: dict) -> tuple[str, dict]:
    reply = httpx.post(
        server.url + path, json={"model": str(ckpt), "stream": False, **body}, timeout=60
    )
    assert reply.status_code == 200, reply.text
    data = reply.json()
    choice = data["choices"][0]
    return choice.get("text", choice.get("message", {}).get("content")), data["usage"]


# --- a scripted server for the wire cases the real one never produces ---------------------------


class Scripted:
    """An HTTP/1.0 server: ``GET /v1/models`` and one scripted ``POST`` answer.

    ``events`` are written to the POST response one by one (then the handler holds the connection
    for at most ``hold`` seconds, so a client that does not stop at ``[DONE]`` is visibly late
    and a hung one is bounded). ``received`` collects the POST bodies.
    """

    def __init__(
        self, *, models=("scripted-model",), models_status=200, status=200, events=(), hold=0.0
    ):
        self.models = list(models)
        self.models_status = models_status
        self.status = status
        self.events = list(events)
        self.hold = hold
        self.received: list[dict] = []
        self.release = threading.Event()
        script = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence the per-request stderr line
                pass

            def do_GET(self):
                body = json.dumps({"object": "list", "data": [{"id": m} for m in script.models]})
                self.send_response(script.models_status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode())

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                script.received.append(json.loads(self.rfile.read(length)))
                self.send_response(script.status)
                kind = "text/event-stream" if script.status == 200 else "application/json"
                self.send_header("Content-Type", kind)
                self.end_headers()
                for event in script.events:
                    self.wfile.write(event)
                    self.wfile.flush()
                script.release.wait(script.hold)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc_info):
        self.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(10)
        assert not self.thread.is_alive()


def sse(payload: dict | str) -> bytes:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return f"data: {text}\n\n".encode()


def text_chunk(text: str) -> dict:
    return {"choices": [{"index": 0, "text": text, "finish_reason": None}], "usage": None}


# --- stream_client against the real server -------------------------------------------------------


def test_stream_client_prints_the_stream(server, ckpt, capsys):
    body = {"prompt": PROMPT, "max_tokens": 8, "temperature": 0.0}
    expected, usage = nonstream_text(server, ckpt, "/v1/completions", body)

    pieces = list(
        stream_client.stream_completion(
            server.url, str(ckpt), PROMPT, max_tokens=8, temperature=0.0
        )
    )
    assert "".join(pieces) == expected
    assert len(pieces) > 1, "the text should arrive in pieces, not as one block"

    code, out, err = run_client(
        capsys,
        "--base-url",
        server.url,
        "--model",
        str(ckpt),
        "--prompt",
        PROMPT,
        "--max-tokens",
        "8",
        "--temperature",
        "0",
    )
    assert code == 0
    assert out == expected + "\n"
    assert "data:" not in out
    match = USAGE_LINE.search(err)
    assert match, f"no usage line on stderr: {err!r}"
    assert (int(match["prompt"]), int(match["completion"]), int(match["total"])) == (
        usage["prompt_tokens"],
        usage["completion_tokens"],
        usage["total_tokens"],
    )


def test_stream_client_chat_mode(server, ckpt, capsys):
    messages = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 6}
    expected, usage = nonstream_text(
        server, ckpt, "/v1/chat/completions", {**messages, "temperature": 0.0}
    )
    common = ["--base-url", server.url, "--chat", "--prompt", PROMPT]
    common += ["--max-tokens", "6", "--temperature", "0"]

    code, out, err = run_client(capsys, *common)
    assert code == 0
    assert out == expected + "\n"
    thinking = USAGE_LINE.search(err)
    assert thinking and int(thinking["prompt"]) == usage["prompt_tokens"]

    # The tiny template adds exactly one token to the generation prompt when enable_thinking is
    # false, so the prompt count moves by one only if the kwarg reached the template.
    code, _, err = run_client(capsys, *common, "--no-thinking")
    assert code == 0
    no_thinking = USAGE_LINE.search(err)
    assert no_thinking and int(no_thinking["prompt"]) == usage["prompt_tokens"] + 1


def test_stream_client_no_thinking_needs_chat(capsys):
    with pytest.raises(SystemExit) as stop:
        stream_client.main(["--no-thinking", "--model", "m"])
    assert stop.value.code == 2
    assert "--chat" in capsys.readouterr().err


def test_stream_client_reports_http_400(server, ckpt, capsys):
    argv = ["--base-url", server.url, "--model", str(ckpt), "--prompt", PROMPT]
    code, out, err = run_client(capsys, *argv, "--max-tokens", "100000")
    assert code == 1
    assert out == ""
    reply = httpx.post(
        server.url + "/v1/completions",
        json={"model": str(ckpt), "prompt": PROMPT, "max_tokens": 100000},
        timeout=60,
    )
    assert reply.status_code == 400
    message = reply.json()["error"]["message"]
    assert "100000" in message and "max_model_len" in message
    assert unnumbered(message) in unnumbered(err)  # each request has its own id in the message
    assert "400" in err

    with pytest.raises(stream_client.StreamError) as caught:
        list(stream_client.stream_completion(server.url, str(ckpt), PROMPT, max_tokens=100000))
    assert caught.value.status == 400
    assert unnumbered(caught.value.message) == unnumbered(message)
    assert isinstance(caught.value, RuntimeError)


def test_stream_client_resolves_model_from_v1_models(capsys):
    events = [sse(text_chunk("hi")), sse("[DONE]")]
    with Scripted(models=("first-id", "second-id"), events=events) as scripted:
        code, out, _ = run_client(capsys, "--base-url", scripted.url, "--prompt", PROMPT)
    assert code == 0
    assert out == "hi\n"
    assert [body["model"] for body in scripted.received] == ["first-id"]


def test_stream_client_reports_an_unreachable_server(capsys):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    code, out, err = run_client(capsys, "--base-url", f"http://127.0.0.1:{port}", "--model", "m")
    assert code == 1
    assert out == ""
    assert f"127.0.0.1:{port}" in err


# --- stream_client against scripted wire cases ---------------------------------------------------


def test_stream_client_reports_error_event(capsys):
    error = {"error": {"message": "the engine broke", "type": "server_error"}}
    events = [sse(text_chunk("par")), sse(error), sse("[DONE]")]
    with Scripted(events=events) as scripted:
        code, out, err = run_client(capsys, "--base-url", scripted.url, "--model", "m")
        with pytest.raises(stream_client.StreamError, match="the engine broke") as caught:
            list(stream_client.stream_completion(scripted.url, "m", PROMPT))
    assert code == 1
    assert out.startswith("par")  # what arrived before the error is shown
    assert "the engine broke" in err
    assert caught.value.message == "the engine broke"


def test_stream_client_reports_a_truncated_stream(capsys):
    with Scripted(events=[sse(text_chunk("par"))]) as scripted:
        code, _, err = run_client(capsys, "--base-url", scripted.url, "--model", "m")
    assert code == 1
    assert "[DONE]" in err


def test_stream_client_stops_at_done(capsys):
    """Bytes after ``[DONE]`` are never read: the scripted server holds the line open with a
    late chunk behind it, and the client must not wait for it nor print it."""
    events = [sse(text_chunk("early")), sse("[DONE]"), sse(text_chunk("LATE"))]
    hold = 5.0
    with Scripted(events=events, hold=hold) as scripted:
        start = time.monotonic()
        code, out, _ = run_client(capsys, "--base-url", scripted.url, "--model", "m")
        elapsed = time.monotonic() - start
    assert code == 0
    assert out == "early\n"
    assert elapsed < hold / 2, f"the client waited {elapsed:.1f}s: it did not stop at [DONE]"


def test_stream_client_reports_a_malformed_url(capsys):
    code, out, err = run_client(capsys, "--base-url", "http://[::1", "--model", "m")
    assert code == 1
    assert out == ""
    assert err.startswith("error:") and "Traceback" not in err


@pytest.mark.parametrize(
    "bad",
    ["[1, 2]", '"text"', "3", '{"choices": [1]}', '{"choices": "x"}', '{"choices": [{}, null]}'],
    ids=["list", "string", "number", "choice-int", "choices-string", "choice-null"],
)
def test_stream_client_reports_a_payload_that_is_not_an_event_object(capsys, bad):
    with Scripted(events=[sse(text_chunk("par")), sse(bad), sse("[DONE]")]) as scripted:
        code, _, err = run_client(capsys, "--base-url", scripted.url, "--model", "m")
        with pytest.raises(stream_client.StreamError, match="malformed event"):
            list(stream_client.stream_completion(scripted.url, "m", PROMPT))
    assert code == 1
    assert "malformed event" in err and "Traceback" not in err


@pytest.mark.parametrize(
    "usage",
    [{"prompt_tokens": 3}, {"prompt_tokens": 3, "completion_tokens": 2}, [1, 2]],
    ids=["one-key", "no-total", "not-an-object"],
)
def test_stream_client_survives_an_incomplete_usage_chunk(capsys, usage):
    final = {"choices": [], "usage": usage}
    with Scripted(events=[sse(text_chunk("hi")), sse(final), sse("[DONE]")]) as scripted:
        code, out, err = run_client(capsys, "--base-url", scripted.url, "--model", "m")
    assert code == 0
    assert out == "hi\n"
    assert "usage: unavailable" in err and "Traceback" not in err


def chat_chunk(delta: object) -> dict:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}], "usage": None}


@pytest.mark.parametrize(
    ("chat", "bad"),
    [
        (False, {"choices": [{"index": 0, "text": 5, "finish_reason": None}]}),
        (False, {"choices": [{"index": 0, "text": ["a"], "finish_reason": None}]}),
        (True, chat_chunk("hi")),
        (True, chat_chunk(["hi"])),
        (True, chat_chunk({"content": 5})),
        (True, chat_chunk({"content": ["hi"]})),
        (True, chat_chunk({"content": [{"type": "text", "text": "hi"}]})),
    ],
    ids=[
        "text-int",
        "text-list",
        "delta-string",
        "delta-list",
        "content-int",
        "content-list",
        "content-parts",
    ],
)
def test_stream_client_reports_wrong_typed_fields_without_a_traceback(capsys, chat, bad):
    argv = ["--model", "m", *(["--chat"] if chat else [])]
    good = chat_chunk({"content": "par"}) if chat else text_chunk("par")
    with Scripted(events=[sse(good), sse(bad), sse("[DONE]")]) as scripted:
        code, out, err = run_client(capsys, "--base-url", scripted.url, *argv)
        with pytest.raises(stream_client.StreamError, match="malformed event"):
            list(stream_client.stream_completion(scripted.url, "m", PROMPT, chat=chat))
    assert code == 1
    assert out.startswith("par")
    assert "malformed event" in err and "Traceback" not in err


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
def test_stream_client_fails_on_a_stream_with_only_a_usage_chunk(capsys, chat):
    """``[DONE]`` after nothing but a usage chunk is not a reply: exit 1, a clear message."""
    usage = {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}
    final = {"choices": [], "usage": usage}
    with Scripted(events=[sse(final), sse("[DONE]")]) as scripted:
        code, out, err = run_client(
            capsys, "--base-url", scripted.url, "--model", "m", *(["--chat"] if chat else [])
        )
        with pytest.raises(stream_client.StreamError, match="without any choice"):
            list(stream_client.stream_completion(scripted.url, "m", PROMPT, chat=chat))
    assert code == 1
    assert out == ""
    assert "without any choice" in err and "Traceback" not in err
    assert "usage:" not in err


def test_stream_client_fails_on_a_stream_that_is_only_done(capsys):
    with Scripted(events=[sse("[DONE]")]) as scripted:
        code, out, err = run_client(capsys, "--base-url", scripted.url, "--model", "m")
    assert code == 1
    assert out == ""
    assert "without any choice" in err


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
def test_stream_client_accepts_an_empty_reply_that_did_send_choice_chunks(capsys, chat):
    """A model that answered with the empty string still sent a finish chunk: exit 0."""
    if chat:
        chunk = chat_chunk({"content": ""})
    else:
        chunk = {"choices": [{"index": 0, "text": "", "finish_reason": "stop"}], "usage": None}
    usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    final = {"choices": [], "usage": usage}
    with Scripted(events=[sse(chunk), sse(final), sse("[DONE]")]) as scripted:
        code, out, err = run_client(
            capsys, "--base-url", scripted.url, "--model", "m", *(["--chat"] if chat else [])
        )
    assert code == 0
    assert out == "\n"
    assert "total_tokens=4" in err


def test_stream_client_accepts_a_role_chunk_and_an_empty_delta(capsys):
    events = [
        chat_chunk({"role": "assistant"}),
        chat_chunk({"content": None}),
        chat_chunk({}),
        chat_chunk(None),
        chat_chunk({"content": "ok"}),
    ]
    with Scripted(events=[*map(sse, events), sse("[DONE]")]) as scripted:
        code, out, _ = run_client(capsys, "--base-url", scripted.url, "--model", "m", "--chat")
    assert code == 0
    assert out == "ok\n"


def test_stream_client_reports_a_read_timeout(capsys, monkeypatch):
    """The client's read bound is ``TIMEOUT``: a server that sends headers then nothing fails fast."""
    monkeypatch.setattr(stream_client, "TIMEOUT", httpx.Timeout(5.0, read=0.5))
    with Scripted(hold=10.0) as scripted:
        start = time.monotonic()
        code, out, err = run_client(capsys, "--base-url", scripted.url, "--model", "m")
        elapsed = time.monotonic() - start
    assert code == 1
    assert out == ""
    assert "cannot talk to" in err
    assert elapsed < 5, f"the read bound was not applied: {elapsed:.1f}s"


@pytest.mark.parametrize("failure", ["unreachable", "http-503", "empty-list"])
def test_stream_client_fails_when_the_default_model_cannot_be_resolved(capsys, failure):
    if failure == "unreachable":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        code, out, err = run_client(capsys, "--base-url", url)
        scripted = None
    else:
        kwargs = {"models_status": 503} if failure == "http-503" else {"models": ()}
        with Scripted(**kwargs) as scripted:
            code, out, err = run_client(capsys, "--base-url", scripted.url)
    assert code == 1
    assert out == ""
    assert err.startswith("error:") and "Traceback" not in err
    if scripted is not None:
        assert scripted.received == [], "no completion request may follow a failed model lookup"


def test_stream_client_ignores_blank_lines_and_comments(capsys):
    events = [b": keep-alive\n\n", b"\n", sse(text_chunk("a")), b"\n\n", sse(text_chunk("b"))]
    with Scripted(events=[*events, sse("[DONE]")]) as scripted:
        code, out, _ = run_client(capsys, "--base-url", scripted.url, "--model", "m")
    assert code == 0
    assert out == "ab\n"


def test_stream_client_request_bodies():
    """What the client puts on the wire, for completions and chat."""
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse(text_chunk("x")) + sse("[DONE]"),
        )

    base = "http://example.test"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        list(
            stream_client.stream_completion(
                base, "m", "p", max_tokens=7, temperature=0.25, client=client
            )
        )
        list(
            stream_client.stream_completion(
                base,
                "m",
                "p",
                chat=True,
                chat_template_kwargs={"enable_thinking": False},
                include_usage=False,
                client=client,
            )
        )
        with pytest.raises(ValueError, match="chat_template_kwargs"):
            list(
                stream_client.stream_completion(
                    base, "m", "p", chat_template_kwargs={"enable_thinking": False}, client=client
                )
            )
    (path, plain), (chat_path, chat) = seen
    assert path == "/v1/completions"
    assert plain == {
        "model": "m",
        "prompt": "p",
        "max_tokens": 7,
        "temperature": 0.25,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert chat_path == "/v1/chat/completions"
    assert chat["messages"] == [{"role": "user", "content": "p"}]
    assert chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert chat["stream"] is True
    assert "stream_options" not in chat


# --- offline_generate ----------------------------------------------------------------------------


def test_offline_generate_runs_on_tiny(ckpt, capsys):
    code = offline_generate.main(["--model", str(ckpt), "--max-tokens", "8"])
    assert code == 0
    out = capsys.readouterr().out

    llm = LLM(str(ckpt))
    params = SamplingParams(temperature=0.0, max_tokens=8)
    texts = llm.generate(offline_generate.PROMPTS, params)
    texts += llm.chat(
        [offline_generate.CHAT],
        params,
        chat_template_kwargs={"enable_thinking": False},
    )
    assert len(texts) == 4
    for prompt in offline_generate.PROMPTS:
        assert prompt in out
    assert offline_generate.CHAT[-1]["content"] in out
    cursor = 0
    for text in texts:  # the outputs are printed, in order
        found = out.find(text, cursor)
        assert found >= 0, f"{text!r} not printed after offset {cursor}"
        cursor = found + len(text)


# --- serve ---------------------------------------------------------------------------------------


@pytest.fixture
def served(monkeypatch):
    """Replace ``nanoserve.server.api.main``; the list holds the environment it was called in."""
    calls: list[dict[str, str | None]] = []

    def fake_main() -> None:
        calls.append({name: os.environ.get(name) for name in ("MODEL_ID", "HOST", "PORT")})

    monkeypatch.setattr("nanoserve.server.api.main", fake_main)
    return calls


def test_serve_sets_env_and_calls_main(served):
    code = serve.main(["--model", "some/model", "--host", "0.0.0.0", "--port", "9123"])
    assert code == 0
    assert served == [{"MODEL_ID": "some/model", "HOST": "0.0.0.0", "PORT": "9123"}]


def test_serve_defaults_come_from_the_environment_then_builtin(served, monkeypatch):
    assert serve.main([]) == 0
    assert served[-1] == {"MODEL_ID": "env-model", "HOST": "127.0.0.9", "PORT": "8123"}

    for name in ("MODEL_ID", "HOST", "PORT"):
        monkeypatch.delenv(name)
    assert serve.main([]) == 0
    assert served[-1] == {"MODEL_ID": "Qwen/Qwen3-0.6B", "HOST": "127.0.0.1", "PORT": "8000"}


def test_serve_has_no_attention_backend_flag(served, capsys, monkeypatch):
    """``--attention-backend`` arrives with S10; until then it is not a flag of serve.py."""
    monkeypatch.setenv("NANOSERVE_ATTENTION_BACKEND", "reference")
    with pytest.raises(SystemExit) as stop:
        serve.main(["--attention-backend", "triton"])
    assert stop.value.code == 2
    assert served == []
    with pytest.raises(SystemExit):
        serve.main(["--help"])
    assert "attention" not in capsys.readouterr().out.lower()
