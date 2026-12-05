"""The OpenAI-compatible app, end to end over httpx's ``ASGITransport`` and a tiny CPU engine.

Every test runs the real lifespan (``app_client``), so the engine thread, the handlers and the
error mapping are the production ones. Expected texts and usage come from a second, identical
engine driven directly (``oracle_run``), never from hard-coded numbers. The tiny engine has
``block_size=3`` and a pool of 40 blocks (120 tokens), the prompts are 11, 17 and 5 tokens long,
request seeds are 31337 and 0, and every request passes an explicit small ``max_tokens``.

``ASGITransport`` hands back a response only when the app finished, so a stream is checked
whole here; disconnects and real sockets are in ``test_server_disconnect.py``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import sys
import threading

import httpx
import pytest
import torch
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

from nanoserve.config import EngineConfig, SamplingParams
from nanoserve.engine import LLM, AsyncEngine, LLMEngine
from nanoserve.engine.llm_engine import EngineStats
from nanoserve.engine.sequence import RequestOutput
from nanoserve.server import api
from tests.engine_helpers import (
    VOCAB_SIZE,
    greedy,
    greedy_run,
    tiny_config,
    write_gate_checkpoint,
)
from tests.server_helpers import (
    CHAT_PATH,
    COMPLETIONS,
    DONE,
    P11,
    app_client,
    comp,
    inject_nan_row,
    oracle_run,
    parse_sse,
    wait_for_event,
    within,
)
from tests.tiny_tokenizer import use_kwarg_chat_template

pytestmark = pytest.mark.asyncio

P17, P5 = "the quick brown f", "small"
CHAT = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "say hi"}]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return write_gate_checkpoint(tmp_path_factory.mktemp("server-qwen"), "qwen3")


@pytest.fixture(scope="module", params=["qwen3", "gemma3"])
def arch_ckpt(request, tmp_path_factory):
    arch = request.param
    return arch, write_gate_checkpoint(tmp_path_factory.mktemp(f"server-{arch}"), arch)


@pytest.fixture
def oracle(ckpt):
    """A second engine over the same checkpoint and config, driven directly."""
    return LLMEngine(tiny_config(ckpt))


def chat(max_tokens: int = 8, **extra) -> dict:
    return {
        "messages": CHAT,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        **extra,
    }


def stream_chunks(response: httpx.Response) -> list[dict]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert all(isinstance(e, dict) for e in events[:-1])
    return events[:-1]


def choice_texts(chunks: list[dict], index: int = 0) -> list[str]:
    return [c["text"] for chunk in chunks for c in chunk["choices"] if c["index"] == index]


def error_of(response: httpx.Response) -> dict:
    assert response.headers["content-type"].startswith("application/json"), response.text
    error = response.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    return error


def spy_step(engine: LLMEngine, *, block_at: int | None = None, fail_at: int | None = None):
    """Make the ``block_at``-th ``step`` wait for ``release``; the ``fail_at``-th one raise.

    Returns ``(entered, release)``, both ``threading.Event``s. Every wait has a timeout.
    """
    real = engine.step
    calls = [0]
    entered, release = threading.Event(), threading.Event()

    def step():
        calls[0] += 1
        if calls[0] == block_at:
            entered.set()
            release.wait(15)
        if calls[0] == fail_at:
            raise RuntimeError("injected step failure")
        return real()

    engine.step = step
    return entered, release


# --- non-stream ---------------------------------------------------------------------------


async def test_health_and_models(ckpt):
    async with app_client(ckpt) as h:
        name = h.app.state.model_name
        assert name == h.engine.config.model
        health = await within(10, h.client.get("/health"))
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok" and body["model"] == name
        assert set(body) == {"status", "model", "kv", "engine", "env"}
        models = await within(10, h.client.get("/v1/models"))
        assert models.status_code == 200
        body = models.json()
        assert body["object"] == "list"
        assert [m["id"] for m in body["data"]] == [name]


async def test_health_reports_kv_engine_env(ckpt):
    stamp = {"stub": True}
    loop_thread = threading.get_ident()
    stats_callers: list[int] = []

    async with app_client(ckpt, env_provider=lambda: stamp) as h:
        real = h.engine.stats

        def spy():
            stats_callers.append(threading.get_ident())
            return real()

        h.engine.stats = spy  # after the lifespan built the AsyncEngine (it took the first one)
        resp = await within(10, h.client.get("/health"))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "ok" and body["model"] == h.app.state.model_name
        assert body["env"] == {"stub": True}
        stats_keys = {f.name for f in dataclasses.fields(EngineStats)}
        assert set(body["kv"]) == stats_keys
        assert body["kv"] == h.async_engine.stats.to_dict()
        assert body["kv"]["kv_blocks_total"] == h.engine.allocator.num_blocks
        assert body["engine"] == h.async_engine.engine_info
        config_keys = {f.name for f in dataclasses.fields(EngineConfig)}
        assert set(body["engine"]) == config_keys | {"kv_budget_bytes"}
        assert body["engine"]["block_size"] == h.engine.config.block_size
        # /health reads the published snapshot; the event loop never calls the engine.
        await within(10, h.client.get("/health"))
        assert loop_thread not in stats_callers


async def test_health_env_computed_once(ckpt):
    calls: list[tuple[int, bool]] = []

    def provider():
        # Runs once, off the event loop, and before the engine thread exists.
        engine_threads = [t for t in threading.enumerate() if t.name == "nanoserve-engine"]
        calls.append((threading.get_ident(), bool(engine_threads)))
        return {"call": len(calls)}

    async with app_client(ckpt, env_provider=provider) as h:
        for _ in range(3):
            resp = await within(10, h.client.get("/health"))
            assert resp.json()["env"] == {"call": 1}
        assert len(calls) == 1
        assert calls[0][0] != threading.get_ident()
        assert calls[0][1] is False


async def test_health_503_body_unchanged(ckpt):
    async with app_client(ckpt, prepare=lambda engine: spy_step(engine, fail_at=1)) as h:
        assert (await h.post(COMPLETIONS, comp(P11, 4))).status_code == 503
        resp = await within(10, h.client.get("/health"))
        assert resp.status_code == 503
        assert resp.json() == {"status": "unavailable"}
    app = api.create_app(env_provider=lambda: {"stub": True})  # lifespan not run
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await within(10, client.get("/health"))
        assert resp.status_code == 503 and resp.json() == {"status": "unavailable"}


async def test_completion_non_stream(ckpt, oracle):
    expected = oracle_run(oracle, P11, greedy(8, ignore_eos=True))
    assert expected.text and expected.finish_reason == "length"
    async with app_client(ckpt) as h:
        resp = await h.post(COMPLETIONS, comp(P11, model=h.app.state.model_name))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["object"] == "text_completion"
        assert body["id"].startswith("cmpl-")
        assert body["model"] == h.app.state.model_name
        assert body["choices"] == [{"index": 0, "text": expected.text, "finish_reason": "length"}]
        assert body["usage"] == {
            "prompt_tokens": expected.prompt_tokens,
            "completion_tokens": 8,
            "total_tokens": expected.prompt_tokens + 8,
        }
        await h.assert_drained()


async def test_chat_non_stream(ckpt, oracle):
    ids = oracle.tokenizer.apply_chat_template(CHAT)
    expected = oracle_run(oracle, ids, greedy(8, ignore_eos=True))
    assert expected.text
    async with app_client(ckpt) as h:
        resp = await h.post(CHAT_PATH, chat())
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["id"].startswith("chatcmpl-")
        assert body["choices"] == [
            {
                "index": 0,
                "message": {"role": "assistant", "content": expected.text},
                "finish_reason": "length",
            }
        ]
        # the template's ids, not a re-encode of the message text
        assert body["usage"]["prompt_tokens"] == len(ids) == expected.prompt_tokens
        assert body["usage"]["completion_tokens"] == 8
        assert body["usage"]["total_tokens"] == len(ids) + 8
        await h.assert_drained()


async def test_list_prompts_one_choice_each(ckpt, oracle):
    prompts = [P11, P17, P5]
    runs = [oracle_run(oracle, p, greedy(6, ignore_eos=True)) for p in prompts]
    assert all(run.text for run in runs)
    async with app_client(ckpt) as h:
        resp = await h.post(COMPLETIONS, comp(prompts, 6))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert [c["index"] for c in body["choices"]] == [0, 1, 2]
        assert [c["text"] for c in body["choices"]] == [run.text for run in runs]
        assert len({run.prompt_tokens for run in runs}) == 3
        assert body["usage"] == {
            "prompt_tokens": sum(run.prompt_tokens for run in runs),
            "completion_tokens": 18,
            "total_tokens": sum(run.prompt_tokens for run in runs) + 18,
        }
        await h.assert_drained()


# --- streaming ----------------------------------------------------------------------------


@pytest.mark.parametrize("prompt", [P11, P17, P5])
async def test_stream_equals_non_stream_text(ckpt, oracle, prompt):
    async with app_client(ckpt) as h:
        plain = (await h.post(COMPLETIONS, comp(prompt, 12))).json()["choices"][0]["text"]
        streamed = stream_chunks(await h.post(COMPLETIONS, comp(prompt, 12, stream=True)))
        assert "".join(choice_texts(streamed)) == plain != ""
        # a stop string taken from the output: it ends the text before it, in both modes
        assert len(plain) >= 4
        stop = plain[2:4]
        cut = plain[: plain.find(stop)]
        expected = oracle_run(oracle, prompt, greedy(12, ignore_eos=True, stop=[stop]))
        assert expected.text == cut and expected.finish_reason == "stop"
        body = comp(prompt, 12, stop=stop)
        non_stream = (await h.post(COMPLETIONS, body)).json()["choices"][0]
        chunks = stream_chunks(await h.post(COMPLETIONS, {**body, "stream": True}))
        assert non_stream["text"] == cut and non_stream["finish_reason"] == "stop"
        assert "".join(choice_texts(chunks)) == cut
        assert stop not in cut
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        await h.assert_drained()


async def test_stop_string_across_chunks(ckpt, oracle):
    """A stop string spans three tokens: the held prefix is never sent as an empty chunk."""
    full = oracle_run(oracle, P11, greedy(8, ignore_eos=True)).text
    stop = full[3:6]
    expected = oracle_run(oracle, P11, greedy(8, ignore_eos=True, stop=[stop]))
    assert expected.finish_reason == "stop" and stop not in expected.text
    # the engine did hold text back at least once (an unfinished output with an empty delta)
    assert any(d == "" and not done for d, done in zip(expected.deltas, expected.finished))
    async with app_client(ckpt) as h:
        chunks = stream_chunks(await h.post(COMPLETIONS, comp(P11, 8, stop=stop, stream=True)))
        texts = choice_texts(chunks)
        assert texts == expected.chunk_texts
        assert all(texts[:-1]), "an unfinished chunk with empty text was sent"
        assert "".join(texts) == expected.text
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert [c["choices"][0]["finish_reason"] for c in chunks[:-1]] == [None] * (len(chunks) - 1)


async def test_stream_event_shape(ckpt, oracle):
    ids = oracle.tokenizer.apply_chat_template(CHAT)
    expected = oracle_run(oracle, ids, greedy(8, ignore_eos=True))
    async with app_client(ckpt) as h:
        resp = await h.post(CHAT_PATH, chat(stream=True))
        chunks = stream_chunks(resp)
        assert resp.text.endswith(f"data: {DONE}\n\n")
        assert len({c["id"] for c in chunks}) == 1 and chunks[0]["id"].startswith("chatcmpl-")
        assert len({c["created"] for c in chunks}) == 1
        assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
        assert {c["model"] for c in chunks} == {h.app.state.model_name}
        assert all("usage" not in c for c in chunks)
        deltas = [c["choices"][0]["delta"] for c in chunks]
        # D10: the role rides on the first chunk, merged with the first text, and only there
        first_text = expected.chunk_texts[0]
        assert first_text
        assert deltas[0] == {"role": "assistant", "content": first_text}
        assert all("role" not in d for d in deltas[1:])
        assert [d.get("content", "") for d in deltas] == expected.chunk_texts
        reasons = [c["choices"][0]["finish_reason"] for c in chunks]
        assert reasons == [None] * (len(chunks) - 1) + ["length"]
        assert all("finish_reason" in c["choices"][0] for c in chunks)

        plain = stream_chunks(await h.post(COMPLETIONS, comp(P11, 8, stream=True)))
        assert {c["object"] for c in plain} == {"text_completion"}
        assert len({c["id"] for c in plain}) == 1 and plain[0]["id"].startswith("cmpl-")
        run = oracle_run(oracle, P11, greedy(8, ignore_eos=True))
        assert choice_texts(plain) == run.chunk_texts
        assert [c["choices"][0]["finish_reason"] for c in plain][-1] == "length"
        await h.assert_drained()


def _probe_stop_token(path, prompt: str = P11, n: int = 8) -> tuple[int, int]:
    """``(token id, its 1-based position)`` of the first new greedy token from position 2 on."""
    engine = LLMEngine(tiny_config(path))
    ids, _ = greedy_run(engine, engine.tokenizer.encode(prompt), n)
    for position in range(2, n):
        if ids[position] not in ids[:position]:
            return ids[position], position + 1
    raise AssertionError(f"every greedy token repeats: {ids}")


@pytest.fixture(scope="module")
def stop_token(ckpt) -> int:
    return _probe_stop_token(ckpt)[0]


@pytest.fixture(scope="module")
def eos_ckpt(ckpt, tmp_path_factory):
    """The same weights and character table, with a greedy token of ``P11`` as the only EOS id.

    ``eos_special=False`` keeps the id an ordinary character, so the prompts encode as before.
    """
    token, _ = _probe_stop_token(ckpt)
    return write_gate_checkpoint(
        tmp_path_factory.mktemp("server-eos"), "qwen3", eos_ids=[token], eos_special=False
    )


def _usage_case(kind: str, ckpt, eos_ckpt, stop_token):
    """``(checkpoint, endpoint, body)`` of one usage case."""
    if kind == "list":
        return ckpt, COMPLETIONS, comp([P11, P17, P5], 5)
    if kind == "chat":
        return ckpt, CHAT_PATH, chat(6)
    if kind == "stop_token":
        body = comp([P11, P5], 8, ignore_eos=False, stop_token_ids=[stop_token])
        return ckpt, COMPLETIONS, body
    return eos_ckpt, COMPLETIONS, comp([P11], 8, ignore_eos=False)


@pytest.mark.parametrize("kind", ["list", "chat", "stop_token", "eos"])
async def test_include_usage_exact(kind, ckpt, eos_ckpt, stop_token):
    path, endpoint, body = _usage_case(kind, ckpt, eos_ckpt, stop_token)
    engine = LLMEngine(tiny_config(path))
    params = SamplingParams(
        max_tokens=body["max_tokens"],
        temperature=0.0,
        ignore_eos=body["ignore_eos"],
        stop_token_ids=body.get("stop_token_ids", []),
    )
    if endpoint == CHAT_PATH:
        prompts = [engine.tokenizer.apply_chat_template(CHAT)]
    else:
        prompts = [engine.tokenizer.encode(p) for p in body["prompt"]]
    runs = [oracle_run(engine, ids, params) for ids in prompts]
    if kind in ("stop_token", "eos"):  # the test is only meaningful if a request ended early
        assert any(r.finish_reason == "stop" and r.completion_tokens < 8 for r in runs)
    usage = {
        "prompt_tokens": sum(r.prompt_tokens for r in runs),
        "completion_tokens": sum(r.completion_tokens for r in runs),
        "total_tokens": sum(r.prompt_tokens + r.completion_tokens for r in runs),
    }
    async with app_client(path) as h:
        with_usage = await h.post(
            endpoint, {**body, "stream": True, "stream_options": {"include_usage": True}}
        )
        chunks = stream_chunks(with_usage)
        last = chunks[-1]
        assert last["choices"] == [] and last["usage"] == usage
        assert len({c["id"] for c in chunks}) == 1
        # every other chunk says "usage": null, and every finish chunk precedes the usage chunk
        assert all(c["usage"] is None for c in chunks[:-1])
        finishes = [
            (position, choice["index"])
            for position, c in enumerate(chunks[:-1])
            for choice in c["choices"]
            if choice["finish_reason"] is not None
        ]
        assert sorted(index for _, index in finishes) == list(range(len(prompts)))
        assert max(position for position, _ in finishes) == len(chunks) - 2
        # without the option there is no usage chunk and no usage key
        plain = stream_chunks(await h.post(endpoint, {**body, "stream": True}))
        assert all("usage" not in c for c in plain)
        assert len(plain) == len(chunks) - 1
        await h.assert_drained()


async def test_seeded_request_repeats(ckpt):
    """Two runs of one seeded request agree, given the same logits row (an idle engine)."""
    body = {"prompt": P17, "max_tokens": 10, "temperature": 1.0, "ignore_eos": True}
    async with app_client(ckpt) as h:

        async def text(seed: int) -> str:
            resp = await h.post(COMPLETIONS, {**body, "seed": seed})
            assert resp.status_code == 200, resp.text
            return resp.json()["choices"][0]["text"]

        first, again, other = await text(31337), await text(31337), await text(0)
        assert first == again
        assert first != other, "a different seed gave the same text, the test cannot fail"


async def test_chat_template_kwargs_reach_the_prompt(tmp_path):
    path = use_kwarg_chat_template(write_gate_checkpoint(tmp_path, "qwen3"))
    engine = LLMEngine(tiny_config(path))
    plain = len(engine.tokenizer.apply_chat_template(CHAT))
    kwargs = {"enable_thinking": False}
    off = len(engine.tokenizer.apply_chat_template(CHAT, chat_template_kwargs=kwargs))
    assert off == plain + 1  # the negative control: the kwarg changes the prompt ids
    async with app_client(path) as h:
        resp = await h.post(CHAT_PATH, chat(4, chat_template_kwargs=kwargs))
        assert resp.status_code == 200, resp.text
        assert resp.json()["usage"]["prompt_tokens"] == off
        resp = await h.post(CHAT_PATH, chat(4))
        assert resp.json()["usage"]["prompt_tokens"] == plain


async def test_default_chat_matches_llm_chat(arch_ckpt):
    arch, path = arch_ckpt
    params = greedy(6, ignore_eos=True)

    def record(engine: LLMEngine, sink: list[list[int]]) -> None:
        real = engine.add_request

        def add_request(*args, **kwargs):
            sink.append(list(kwargs["prompt_token_ids"]))
            return real(*args, **kwargs)

        engine.add_request = add_request

    served: list[list[int]] = []
    async with app_client(path, prepare=lambda e: record(e, served)) as h:
        resp = await h.post(CHAT_PATH, chat(6))
        content = resp.json()["choices"][0]["message"]["content"]
        prompt_tokens = resp.json()["usage"]["prompt_tokens"]
    llm_ids: list[list[int]] = []
    llm = LLM(
        str(path),
        device="cpu",
        dtype=torch.float32,
        block_size=3,
        max_num_seqs=4,
        max_num_batched_tokens=7,
        seed=1234,
        num_kv_blocks=40,
    )
    record(llm.engine, llm_ids)
    texts = llm.chat([CHAT], params)
    assert served == llm_ids and len(served) == 1
    assert prompt_tokens == len(served[0])
    assert content == texts[0] and content != "", arch


# --- client errors ------------------------------------------------------------------------


def _blank_chat_template(path):
    (path / "chat_template.jinja").unlink()
    config_file = path / "tokenizer_config.json"
    config = json.loads(config_file.read_text())
    config.pop("chat_template", None)
    config_file.write_text(json.dumps(config))
    return path


@pytest.fixture(scope="module")
def no_template_ckpt(tmp_path_factory):
    return _blank_chat_template(
        write_gate_checkpoint(tmp_path_factory.mktemp("server-no-template"), "qwen3")
    )


@pytest.fixture(scope="module")
def raising_template_ckpt(tmp_path_factory):
    path = write_gate_checkpoint(tmp_path_factory.mktemp("server-raising-template"), "qwen3")
    (path / "chat_template.jinja").write_text("{{ raise_exception('system prompts are banned') }}")
    return path


def _with_prompt(path: str, body: dict) -> dict:
    """A valid request of the endpoint with ``body`` on top."""
    base = {"prompt": P11} if path == COMPLETIONS else {"messages": CHAT}
    return {**base, "max_tokens": 3, **body}


BAD_REQUESTS = [
    # (id, which checkpoint, endpoint, body, text the message must contain)
    ("empty-messages", "base", CHAT_PATH, {"messages": []}, "messages"),
    (
        "bad-role",
        "base",
        CHAT_PATH,
        {"messages": [{"role": "robot", "content": "x"}]},
        "role",
    ),
    ("temperature", "base", COMPLETIONS, {"temperature": -1.0}, "temperature"),
    ("top-p", "base", COMPLETIONS, {"top_p": 0.0}, "top_p"),
    ("top-k", "base", COMPLETIONS, {"top_k": -2}, "top_k"),
    ("max-tokens", "base", COMPLETIONS, {"max_tokens": 0}, "max_tokens"),
    ("stop-number", "base", COMPLETIONS, {"stop": 5}, "stop"),
    ("stop-empty", "base", COMPLETIONS, {"stop": ""}, "stop"),
    (
        "stop-token-id",
        "base",
        COMPLETIONS,
        {"stop_token_ids": [VOCAB_SIZE]},
        "stop_token_ids",
    ),
    ("empty-prompt-list", "base", COMPLETIONS, {"prompt": []}, "prompt"),
    ("token-id-prompt", "base", COMPLETIONS, {"prompt": [1, 2, 3]}, "prompt"),
    (
        "reserved-template-key",
        "base",
        CHAT_PATH,
        {"chat_template_kwargs": {"tokenize": True}},
        "tokenize",
    ),
    ("no-template", "no_template", CHAT_PATH, {}, "chat template"),
    ("raising-template", "raising", CHAT_PATH, {}, "system prompts are banned"),
]


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize(
    ("which", "path_name", "body", "needle"),
    [pytest.param(*case[1:], id=case[0]) for case in BAD_REQUESTS],
)
async def test_bad_requests_are_400(
    which, path_name, body, needle, stream, ckpt, no_template_ckpt, raising_template_ckpt
):
    checkpoint = {"base": ckpt, "no_template": no_template_ckpt, "raising": raising_template_ckpt}
    request = _with_prompt(path_name, body)
    if stream:
        request["stream"] = True
    async with app_client(checkpoint[which]) as h:
        resp = await h.post(path_name, request)
        assert resp.status_code == 400, resp.text
        error = error_of(resp)  # a JSON body, not an SSE one, and never FastAPI's 422 shape
        assert error["type"] == "invalid_request_error"
        assert needle in error["message"], error
        assert h.async_engine.steps_started == 0  # nothing ran
        await h.assert_drained()
        ok = await h.post(COMPLETIONS, comp(P5, 3))  # the app still serves
        assert ok.status_code == 200 or which != "base"


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("prompt", ["", ["fine", ""]], ids=["string", "list"])
async def test_empty_prompt_message_names_prompt_not_token_ids(ckpt, prompt, stream):
    async with app_client(ckpt) as h:
        resp = await h.post(COMPLETIONS, {"prompt": prompt, "max_tokens": 3, "stream": stream})
        assert resp.status_code == 400, resp.text
        message = error_of(resp)["message"]
        assert "prompt" in message and "prompt_token_ids" not in message, message
        assert h.async_engine.steps_started == 0
        await h.assert_drained()


async def test_validation_error_names_the_field(ckpt):
    """``param`` is the top-level request field of the first located error."""
    cases = [
        (CHAT_PATH, {"messages": [{"role": "robot", "content": "x"}]}, "messages"),
        (COMPLETIONS, {"prompt": [1, 2, 3]}, "prompt"),
        (COMPLETIONS, {"prompt": "hi", "stop": 5}, "stop"),
        (COMPLETIONS, {"prompt": "hi", "n": 2}, "n"),
    ]
    async with app_client(ckpt) as h:
        for path_name, body, param in cases:
            resp = await h.post(path_name, body)
            assert resp.status_code == 400 and error_of(resp)["param"] == param, resp.text


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize(
    ("overrides", "max_tokens", "needle"),
    [
        pytest.param({}, 110, "blocks", id="pool"),
        pytest.param({"max_model_len": 30}, 20, "max_model_len", id="max-model-len"),
    ],
)
async def test_oversize_is_400_even_when_streaming(ckpt, stream, overrides, max_tokens, needle):
    async with app_client(ckpt, **overrides) as h:
        for path_name in (COMPLETIONS, CHAT_PATH):
            body = _with_prompt(path_name, {"max_tokens": max_tokens, "stream": stream})
            if path_name == COMPLETIONS:
                body["prompt"] = P17
            resp = await h.post(path_name, body)
            assert resp.status_code == 400, resp.text
            assert not resp.headers["content-type"].startswith("text/event-stream")
            error = error_of(resp)
            assert error["type"] == "invalid_request_error" and needle in error["message"]
            assert not resp.text.startswith("data:")
        assert h.async_engine.steps_started == 0
        await h.assert_drained()


UNSUPPORTED = [
    ("n", 2, "n"),
    ("best_of", 3, "best_of"),
    ("logprobs", True, "logprobs"),
    ("top_logprobs", 2, "top_logprobs"),
    ("echo", True, "echo"),
    ("suffix", "x", "suffix"),
    ("tools", [{"type": "function"}], "tools"),
    ("tool_choice", "auto", "tool_choice"),
    ("frequency_penalty", 0.5, "frequency_penalty"),
    ("presence_penalty", -0.5, "presence_penalty"),
    ("logit_bias", {"5": 1}, "logit_bias"),
    ("response_format", {"type": "json_object"}, "response_format"),
    ("min_tokens", 2, "min_tokens"),
    ("repetition_penalty", 1.2, "repetition_penalty"),
    ("guided_json", {}, "guided_json"),
    ("structured_outputs", {"json": {"type": "object"}}, "structured_outputs"),
]


@pytest.mark.parametrize("path_name", [COMPLETIONS, CHAT_PATH])
async def test_unsupported_fields_are_rejected(ckpt, path_name):
    async with app_client(ckpt) as h:
        for name, value, param in UNSUPPORTED:
            resp = await h.post(path_name, _with_prompt(path_name, {name: value}))
            assert resp.status_code == 400, (name, resp.text)
            error = error_of(resp)
            assert error["type"] == "invalid_request_error"
            assert error["param"] == param and repr(name) in error["message"], error
        resp = await h.post(path_name, _with_prompt(path_name, {"stream_options": {}}))
        assert resp.status_code == 400 and "stream_options" in error_of(resp)["message"]
        # what an SDK sends by default is accepted
        defaults = {
            "n": 1,
            "logprobs": False,
            "tools": [],
            "frequency_penalty": 0,
            "presence_penalty": 0.0,
            "logit_bias": {},
            "guided_json": None,
            "structured_outputs": None,
            "unknown_vendor_field": 7,
        }
        resp = await h.post(path_name, _with_prompt(path_name, defaults))
        assert resp.status_code == 200, resp.text
        await h.assert_drained()


@pytest.mark.parametrize("path_name", [COMPLETIONS, CHAT_PATH])
async def test_continuous_usage_stats_is_rejected_over_http(ckpt, path_name):
    async with app_client(ckpt) as h:
        options = {"include_usage": True, "continuous_usage_stats": True}
        body = _with_prompt(path_name, {"stream": True, "stream_options": options})
        resp = await h.post(path_name, body)
        assert resp.status_code == 400, resp.text
        assert not resp.headers["content-type"].startswith("text/event-stream")
        error = error_of(resp)
        assert error["param"] == "stream_options.continuous_usage_stats", error
        assert "continuous_usage_stats" in error["message"]
        options["continuous_usage_stats"] = False
        resp = await h.post(path_name, _with_prompt(path_name, {"stream_options": options}))
        assert resp.status_code == 400  # stream_options still needs stream: true
        body["stream_options"] = options
        resp = await h.post(path_name, body)
        assert resp.status_code == 200, resp.text
        await h.assert_drained()


async def test_nan_in_json_is_400(ckpt):
    async with app_client(ckpt) as h:
        raw = b'{"prompt": "hi", "max_tokens": 3, "temperature": NaN}'
        resp = await within(
            10,
            h.client.post(COMPLETIONS, content=raw, headers={"content-type": "application/json"}),
        )
        assert resp.status_code == 400, resp.text
        error = error_of(resp)
        assert error["type"] == "invalid_request_error" and "temperature" in error["message"]
        await h.assert_drained()


async def test_malformed_json_is_400(ckpt):
    async with app_client(ckpt) as h:
        for raw in (b'{"prompt": ', b"", b"[1, 2]"):
            resp = await within(
                10,
                h.client.post(CHAT_PATH, content=raw, headers={"content-type": "application/json"}),
            )
            assert resp.status_code == 400, (raw, resp.text)
            assert error_of(resp)["type"] == "invalid_request_error"


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
async def test_unknown_model_is_404(ckpt, stream):
    async with app_client(ckpt) as h:
        for path_name in (COMPLETIONS, CHAT_PATH):
            body = _with_prompt(path_name, {"model": "not-this-one", "stream": stream})
            resp = await h.post(path_name, body)
            assert resp.status_code == 404, resp.text
            error = error_of(resp)
            assert error["type"] == "invalid_request_error"
            assert error["code"] == "model_not_found" and error["param"] == "model"
            assert "not-this-one" in error["message"]
        assert h.async_engine.steps_started == 0


@pytest.mark.parametrize("path_name", [COMPLETIONS, CHAT_PATH])
async def test_model_null_is_served(ckpt, path_name):
    """``"model": null`` is the same as no model: the one served model answers."""
    async with app_client(ckpt) as h:
        resp = await h.post(path_name, _with_prompt(path_name, {"model": None}))
        assert resp.status_code == 200, resp.text
        assert resp.json()["model"] == h.async_engine.model_name
        await h.assert_drained()


async def test_method_not_allowed_keeps_its_allow_header(ckpt):
    """An HTTP exception's headers survive the OpenAI-shaped error body (a 405 names ``Allow``)."""
    async with app_client(ckpt) as h:
        resp = await within(10, h.client.get(COMPLETIONS))
        assert resp.status_code == 405, resp.text
        assert resp.headers["allow"] == "POST"
        assert error_of(resp)["type"] == "invalid_request_error"
        resp = await within(10, h.client.post("/health", json={}))
        assert resp.status_code == 405 and resp.headers["allow"] == "GET"


# --- lifecycle and the loop -----------------------------------------------------------------


async def test_no_on_event_handlers(ckpt):
    app = api.create_app()
    assert app.router.on_startup == [] and app.router.on_shutdown == []
    assert app.router.lifespan_context.__name__ == "lifespan"
    async with app_client(ckpt) as h:
        assert h.app.router.on_startup == [] and h.app.router.on_shutdown == []
        assert isinstance(h.app.state.async_engine, AsyncEngine)
    assert not h.async_engine.is_alive  # the lifespan closed the engine on shutdown


async def test_import_loads_no_model(monkeypatch):
    """Importing the module (a fresh copy of it) builds no engine and reads no environment."""

    def boom(*args, **kwargs):
        raise AssertionError("the import built an engine")

    monkeypatch.setattr(LLMEngine, "__init__", boom)
    monkeypatch.setattr(AsyncEngine, "__init__", boom)
    monkeypatch.setattr(EngineConfig, "from_env", boom)
    spec = importlib.util.spec_from_file_location("nanoserve_server_api_probe", api.__file__)
    probe = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, probe)  # dataclasses look their module up
    spec.loader.exec_module(probe)
    assert isinstance(probe.app, FastAPI)
    assert not hasattr(probe.app.state, "async_engine")


async def test_event_loop_is_not_blocked_by_a_step(ckpt):
    holder: dict[str, threading.Event] = {}

    def prepare(engine: LLMEngine) -> None:
        holder["entered"], holder["release"] = spy_step(engine, block_at=1)

    async with app_client(ckpt, prepare=prepare) as h:
        slow = asyncio.create_task(h.post(COMPLETIONS, comp(P11, 4)))
        try:
            await wait_for_event(holder["entered"])  # the engine thread is inside step() now
            health = await within(0.5, h.client.get("/health"))
            models = await within(0.5, h.client.get("/v1/models"))
            assert health.status_code == 200 and models.status_code == 200
            assert not slow.done()
        finally:
            holder["release"].set()
        resp = await within(30, slow)
        assert resp.status_code == 200, resp.text
        await h.assert_drained()


async def test_no_engine_is_503():
    app = api.create_app()  # the lifespan is not run, so there is no engine
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await within(10, client.get("/health"))
        assert health.status_code == 503 and health.json() == {"status": "unavailable"}
        for resp in (
            await within(10, client.get("/v1/models")),
            await within(10, client.post(COMPLETIONS, json=comp(P5, 3))),
            await within(10, client.post(CHAT_PATH, json=chat(3, stream=True))),
        ):
            assert resp.status_code == 503, resp.text
            error = error_of(resp)
            assert error["type"] == "server_error" and error["code"] == "engine_unavailable"


async def test_health_503_when_engine_dead(ckpt):
    def prepare(engine: LLMEngine) -> None:
        spy_step(engine, fail_at=1)

    async with app_client(ckpt, prepare=prepare) as h:
        assert (await within(10, h.client.get("/health"))).status_code == 200
        resp = await h.post(COMPLETIONS, comp(P11, 4))
        assert resp.status_code == 503, resp.text
        error = error_of(resp)
        assert error["type"] == "server_error" and error["code"] == "engine_unavailable"
        health = await within(10, h.client.get("/health"))
        assert health.status_code == 503 and health.json() == {"status": "unavailable"}
        again = await h.post(CHAT_PATH, chat(4))
        assert again.status_code == 503 and error_of(again)["code"] == "engine_unavailable"


async def test_models_503_when_engine_dead_or_stopped(ckpt):
    """``/v1/models`` follows ``/health``: 503 once the engine died, and after a clean close."""

    def prepare(engine: LLMEngine) -> None:
        spy_step(engine, fail_at=1)

    async with app_client(ckpt, prepare=prepare) as h:
        assert (await within(10, h.client.get("/v1/models"))).status_code == 200
        dying = await h.post(COMPLETIONS, comp(P11, 4))
        assert dying.status_code == 503, dying.text
        for resp in (
            await within(10, h.client.get("/v1/models")),
            await within(10, h.client.get("/v1/models")),  # and it stays that way
        ):
            assert resp.status_code == 503, resp.text
            error = error_of(resp)
            assert error["type"] == "server_error" and error["code"] == "engine_unavailable"
        assert (await within(10, h.client.get("/health"))).status_code == 503

    async with app_client(ckpt) as h:
        assert (await within(10, h.client.get("/v1/models"))).status_code == 200
        await within(30, h.async_engine.aclose())
        assert not h.async_engine.is_alive
        resp = await within(10, h.client.get("/v1/models"))
        assert resp.status_code == 503, resp.text
        error = error_of(resp)
        assert error["type"] == "server_error" and error["code"] == "engine_unavailable"


async def test_engine_failure_mid_stream_ends_with_error_event(ckpt):
    def prepare(engine: LLMEngine) -> None:
        spy_step(engine, fail_at=4)  # steps 1 and 2 prefill; step 3 emits the first token

    async with app_client(ckpt, prepare=prepare) as h:
        resp = await h.post(COMPLETIONS, comp(P11, 8, stream=True))
        assert resp.status_code == 200  # the stream had started
        events = parse_sse(resp.text)
        assert events[-1] == DONE
        error = events[-2]["error"]
        assert error["type"] == "server_error" and error["code"] == "engine_unavailable"
        chunks = events[:-2]
        assert chunks and all("choices" in c for c in chunks)  # text arrived before the failure
        assert all(c["choices"][0]["finish_reason"] is None for c in chunks)
        later = await h.post(COMPLETIONS, comp(P5, 3))
        assert later.status_code == 503
        assert (await within(10, h.client.get("/health"))).status_code == 503


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
async def test_shutdown_mid_request_is_an_error_not_a_truncated_success(ckpt, stream):
    holder: dict[str, threading.Event] = {}

    def prepare(engine: LLMEngine) -> None:
        holder["entered"], holder["release"] = spy_step(engine, block_at=2)

    async with app_client(ckpt, prepare=prepare) as h:
        running = asyncio.create_task(h.post(COMPLETIONS, comp(P11, 40, stream=stream)))
        await wait_for_event(holder["entered"])
        closing = asyncio.create_task(h.async_engine.aclose())

        async def closed() -> None:  # closed, though the thread is still inside step()
            while h.async_engine.is_alive:
                await asyncio.sleep(0.01)

        await within(5, closed())
        holder["release"].set()
        resp = await within(30, running)
        await within(30, closing)
        if stream:
            events = parse_sse(resp.text)
            assert events[-1] == DONE
            assert events[-2]["error"]["code"] == "engine_unavailable"
        else:
            assert resp.status_code == 503, resp.text
            assert error_of(resp)["code"] == "engine_unavailable"


def _assert_request_failed(error: dict) -> None:
    """The error body of an error finish: it speaks of this request only, never of others."""
    assert error["type"] == "server_error" and error["code"] == "request_failed", error
    assert "this request failed inside the engine" in error["message"], error
    assert "unaffected" not in error["message"], error  # a list prompt's siblings are aborted


async def test_error_finish_non_stream_is_500(ckpt):
    async with app_client(ckpt, prepare=lambda e: inject_nan_row(e, call=1)) as h:
        resp = await h.post(COMPLETIONS, comp(P11, 6))
        assert resp.status_code == 500, resp.text
        _assert_request_failed(error_of(resp))
        await h.assert_drained()
        ok = await h.post(COMPLETIONS, comp(P5, 3))  # the next request is served
        assert ok.status_code == 200, ok.text


async def test_error_finish_stream_has_error_event(ckpt):
    async with app_client(ckpt, prepare=lambda e: inject_nan_row(e, call=1)) as h:
        resp = await h.post(CHAT_PATH, chat(6, stream=True))
        assert resp.status_code == 200
        events = parse_sse(resp.text)
        assert events[-1] == DONE
        _assert_request_failed(events[-2]["error"])
        chunks = events[:-2]
        assert chunks and all(c["choices"][0]["finish_reason"] is None for c in chunks)
        await h.assert_drained()
        ok = await h.post(COMPLETIONS, comp(P5, 3))
        assert ok.status_code == 200, ok.text


LIST_PROMPT = [P11, P17, P5]
# Sampling call 5 is the first one that holds all three requests; its row 1 is index 1.
# Earlier calls hold one or two rows (the prompts prefill in chunks).


async def test_error_finish_in_a_list_prompt_non_stream_is_500(ckpt):
    """NaN on index 1 of 3: the whole call is a 500 and the siblings are aborted, not finished."""
    async with app_client(ckpt, prepare=lambda e: inject_nan_row(e, call=5, row=1)) as h:
        resp = await h.post(COMPLETIONS, comp(LIST_PROMPT, 12))
        assert resp.status_code == 500, resp.text
        _assert_request_failed(error_of(resp))
        await h.assert_drained()  # nothing of the siblings is left running
        ok = await h.post(COMPLETIONS, comp(P5, 3))
        assert ok.status_code == 200, ok.text


async def test_error_finish_in_a_list_prompt_stream_cuts_the_siblings_off(ckpt):
    async with app_client(ckpt, prepare=lambda e: inject_nan_row(e, call=5, row=1)) as h:
        resp = await h.post(COMPLETIONS, comp(LIST_PROMPT, 12, stream=True))
        assert resp.status_code == 200
        events = parse_sse(resp.text)
        assert events[-1] == DONE
        _assert_request_failed(events[-2]["error"])
        chunks = events[:-2]
        # no index was finished: the siblings are cut off, and there is no usage chunk
        assert all(c["choices"] and c["choices"][0]["finish_reason"] is None for c in chunks)
        assert {c["choices"][0]["index"] for c in chunks} == {0, 1, 2}  # all had started
        await h.assert_drained()
        ok = await h.post(COMPLETIONS, comp(P5, 3))
        assert ok.status_code == 200, ok.text


async def test_internal_bug_is_500_not_400(ckpt, monkeypatch):
    """Only client errors are 400: a bare ValueError from a handler's own code is a 500."""

    def buggy(*args, **kwargs):
        raise ValueError("a bug in the server, not the client's fault")

    async with app_client(ckpt, raise_app_exceptions=False) as h:
        with monkeypatch.context() as patch:
            patch.setattr(api, "_completion_specs", buggy)
            resp = await h.post(COMPLETIONS, comp(P11, 3))
            assert resp.status_code == 500, resp.text
            assert error_of(resp)["type"] == "server_error"
            assert "a bug" not in resp.text  # internals are not echoed to the client
        ok = await h.post(COMPLETIONS, comp(P11, 3))
        assert ok.status_code == 200, ok.text
        await h.assert_drained()


@pytest.mark.parametrize("how", ["send-fails-2.4", "disconnect-2.3", "cancelled", "body-raises"])
async def test_group_streaming_response_aborts_and_closes(how):
    """However the response ends it aborts its group exactly once and closes the body iterator.

    ``send-fails-2.4`` is the ASGI 2.4 path (a failed send is ``ClientDisconnect``);
    ``disconnect-2.3`` is the path uvicorn really takes (``receive`` returns
    ``http.disconnect``); ``cancelled`` is an outside ``task.cancel()``; ``body-raises`` is a bug
    in the stream itself.
    """

    class FakeGroup:
        aborted = 0

        def abort(self) -> None:
            self.aborted += 1

    closed = []

    async def body():
        try:
            for i in range(1000):
                if how == "body-raises" and i == 3:
                    raise RuntimeError("the stream broke")
                await asyncio.sleep(0.001)  # a real stream awaits the engine between chunks
                yield f"data: {i}\n\n"
        finally:
            closed.append(True)

    group = FakeGroup()
    response = api.GroupStreamingResponse(group, body())
    sent = []
    third_sent = asyncio.Event()

    async def send(message):
        sent.append(message)
        if len(sent) == 3:
            third_sent.set()
            if how == "send-fails-2.4":
                raise OSError("the client went away")

    async def receive():
        if how == "disconnect-2.3":
            await third_sent.wait()
            return {"type": "http.disconnect"}
        await asyncio.sleep(3600)

    version = "2.4" if how == "send-fails-2.4" else "2.3"
    scope = {"type": "http", "asgi": {"spec_version": version}}
    if how == "send-fails-2.4":
        with pytest.raises(ClientDisconnect):
            await within(10, response(scope, receive, send))
    elif how == "body-raises":
        with pytest.raises(RuntimeError, match="the stream broke"):
            await within(10, response(scope, receive, send))
    elif how == "disconnect-2.3":
        await within(10, response(scope, receive, send))  # returns, no exception
        assert 3 <= len(sent) < 1000
    else:
        task = asyncio.ensure_future(response(scope, receive, send))
        await within(10, third_sent.wait())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await within(10, task)
    assert group.aborted == 1 and closed == [True]
    assert response.media_type == "text/event-stream"


class _EndsEarlyGroup:
    """A group of two requests whose stream ends after index 0 finished and index 1 did not."""

    request_ids = ("fake-0", "fake-1")
    prompt_tokens = (3, 4)

    async def __aiter__(self):
        yield 0, RequestOutput("fake-0", 0, 5, "ab", False, None, 1)
        yield 0, RequestOutput("fake-0", 0, 6, "c", True, "length", 2)
        yield 1, RequestOutput("fake-1", 1, 7, "xy", False, None, 1)


async def test_stream_that_ends_with_an_unfinished_index_is_an_error_event():
    """Streaming and non-streaming agree: an index that never finished is a failure, not a success.

    The stream used to end normally, with a usage chunk, over a truncated answer, where the
    non-stream path raised. Now both fail the same way (a 500-class ``internal_error``).
    """

    def make_chunk(index: int, text: str, reason: str | None) -> str:
        return json.dumps({"index": index, "text": text, "finish_reason": reason})

    def make_usage(usage) -> str:
        return json.dumps({"usage": usage.model_dump()})

    raw = [event async for event in api._event_stream(_EndsEarlyGroup(), make_chunk, make_usage)]
    events = parse_sse("".join(raw))
    assert events[-1] == DONE
    assert events[-2]["error"]["code"] == "internal_error", events
    assert not any("usage" in e for e in events if isinstance(e, dict)), events  # no usage chunk
    with pytest.raises(RuntimeError, match="before every request finished"):
        await api._gather(_EndsEarlyGroup())
