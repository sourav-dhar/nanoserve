"""The server over the real Qwen3-0.6B on MPS (S08, Task 6): the roadmap gate of the server.

Real-model tests carry ``parity`` and ``mps`` and run with ``make test-server``; a missing
checkpoint is a setup ERROR with the command, never a skip (the check is ``checkpoint`` of
``test_golden.py``). One engine serves the whole module (a module-scoped fixture, so the weights
load once), built from the engine fields recorded in the golden file so it is the engine the
golden tests use. Only the ``prompt_text`` of the golden cases is used, not their stored ids or
counts: those were recorded with every case batched together, and BF16 on MPS depends on the
batch composition. Every comparison here is between runs of one request alone.

The oracle is the SAME engine object the server wraps, in two phases of one test: first the
server runs its requests (the ``AsyncEngine`` thread owns the engine) and the app is closed
(the thread is joined, the engine is idle and drained), then the test drives the idle engine
itself, request by request, the way the engine runs a request on its own (``add_request`` and
``step`` until idle, through ``oracle_run``). A second engine would cost another copy of the BF16
weights on the device (about 1.2 GB: 0.6e9 parameters x 2 bytes, arithmetic from the parameter
count as in FACTS.md section 4, not a measurement) and a second load for no gain: a fresh engine
and a reused one run the same greedy request the same way, because a drained engine keeps no
state of the last request.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

import httpx
import pytest

from nanoserve.engine import LLMEngine
from nanoserve.server.api import create_app
from nanoserve.tokenizer import Tokenizer
from tests.engine_helpers import assert_drained, greedy
from tests.golden_helpers import QWEN, checkpoint, engine_config, read_golden
from tests.server_helpers import (
    CHAT_PATH,
    COMPLETIONS,
    DONE,
    AppHandle,
    oracle_run,
    parse_sse,
    within,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.parity, pytest.mark.mps]

MAX_TOKENS = 16
QUESTION = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
THINK = "<think>"


@pytest.fixture(scope="module")
def golden() -> dict:
    return read_golden(QWEN, "mps")


@pytest.fixture(scope="module")
def engine(golden) -> LLMEngine:
    """The one engine of the module: Qwen3-0.6B, BF16, on MPS, as recorded in the golden file."""
    engine = LLMEngine(engine_config(QWEN, "mps", golden))
    assert engine.config.device == "mps"
    assert {w.device.type for w in engine.model.weights.values()} == {"mps"}
    return engine


@pytest.fixture(scope="module")
def prompts(golden) -> dict[str, str]:
    """The ``prompt_text`` of each golden text case, by case name."""
    return {case["name"]: case["prompt_text"] for case in golden["cases"] if "prompt_text" in case}


@contextlib.asynccontextmanager
async def served(engine: LLMEngine) -> AsyncIterator[AppHandle]:
    """The app over ``engine`` with its lifespan; on exit the engine thread is joined."""
    app = create_app(engine=engine)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test", timeout=120) as client,
    ):
        yield AppHandle(app, client, engine)
    # the thread has exited: safe to look at the engine
    assert_drained(engine, pool=engine.config.num_kv_blocks)


def completion(prompt: str, **extra) -> dict:
    return {"prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0.0, **extra}


def streamed(response: httpx.Response) -> list[dict]:
    """The JSON chunks of a finished stream (the ``[DONE]`` marker is checked and dropped)."""
    assert response.status_code == 200, response.text
    events = parse_sse(response.text)
    assert events[-1] == DONE and all(isinstance(e, dict) for e in events[:-1])
    return events[:-1]


async def test_server_text_equals_engine_run(engine, prompts):
    """Stream and non-stream text equal the engine's own run of the same request, alone.

    Mutants that fail it: a stream that drops its last chunk or a non-stream that cuts the text,
    a usage that counts the prompt twice or leaves out the last token.
    """
    texts = [prompts["short-1"], prompts["short-2"]]
    tokenizer = Tokenizer(checkpoint(QWEN))
    seen = []
    async with served(engine) as h:
        for prompt in texts:  # one request at a time: the same batch composition as the oracle
            plain = await h.post(COMPLETIONS, completion(prompt))
            assert plain.status_code == 200, plain.text
            body = plain.json()
            chunks = streamed(await h.post(COMPLETIONS, completion(prompt, stream=True)))
            seen.append(
                (
                    body["choices"][0],
                    body["usage"],
                    "".join(c["choices"][0]["text"] for c in chunks),
                    chunks[-1]["choices"][0]["finish_reason"],
                )
            )
    for prompt, (choice, usage, stream_text, stream_reason) in zip(texts, seen, strict=True):
        run = oracle_run(engine, prompt, greedy(MAX_TOKENS))  # the idle engine, driven directly
        assert run.text and len(run.deltas) == run.completion_tokens  # one output per token
        assert choice["text"] == run.text, "non-stream differs from the engine's run"
        assert stream_text == run.text, "stream differs from the engine's run"
        assert choice["finish_reason"] == stream_reason == run.finish_reason
        assert usage == {
            "prompt_tokens": len(tokenizer.encode(prompt)),
            "completion_tokens": run.completion_tokens,
            "total_tokens": len(tokenizer.encode(prompt)) + run.completion_tokens,
        }


async def test_chat_with_enable_thinking_false_answers_directly(engine):
    """``chat_template_kwargs={"enable_thinking": false}`` removes the reply's ``<think>``.

    The control, the same messages with the default kwargs, does start with ``<think>``, so the
    absence in the first reply is the kwarg's doing and not luck. The prompt of the first is
    longer: the template appended an empty think block. Mutants that fail it: the server passing
    ``chat_template_kwargs`` nowhere (both replies think), or always (the control does not).
    """
    body = {"messages": QUESTION, "max_tokens": 24, "temperature": 0.0}
    async with served(engine) as h:
        direct = await h.post(
            CHAT_PATH, {**body, "chat_template_kwargs": {"enable_thinking": False}}
        )
        control = await h.post(CHAT_PATH, body)
    assert direct.status_code == 200 and control.status_code == 200, (direct.text, control.text)
    answer = direct.json()["choices"][0]["message"]["content"]
    thinking = control.json()["choices"][0]["message"]["content"]
    assert thinking.lstrip().startswith(THINK), f"the control does not think: {thinking!r}"
    assert THINK not in answer and answer.strip(), f"enable_thinking=false still thinks: {answer!r}"
    assert direct.json()["usage"]["prompt_tokens"] > control.json()["usage"]["prompt_tokens"], (
        "the template did not add the empty think block"
    )


async def test_concurrent_requests_all_finish(engine, prompts, monkeypatch):
    """Four streams at once all end with a ``finish_reason`` and ``[DONE]`` and free the pool.

    A spy on ``step`` checks that the requests really shared a step (otherwise the four streams
    could have run one after the other and the test would say nothing about concurrency).
    """
    widest = [0]
    real_step = engine.step

    def step():
        outputs = real_step()
        widest[0] = max(widest[0], len({o.request_id for o in outputs}))
        return outputs

    monkeypatch.setattr(engine, "step", step)
    bodies = [
        completion(prompts[name], max_tokens=8, stream=True)
        for name in ("short-1", "short-2", "short-3", "short-1")
    ]
    stream_ids: list[str] = []
    async with served(engine) as h:
        responses = await within(
            120, asyncio.gather(*(h.client.post(COMPLETIONS, json=body) for body in bodies))
        )
        for response in responses:
            chunks = streamed(response)
            ids = {c["id"] for c in chunks}
            assert len(ids) == 1, f"one stream, several ids: {ids}"
            stream_ids.append(ids.pop())
            reasons = [c["choices"][0]["finish_reason"] for c in chunks]
            assert reasons[-1] in ("length", "stop"), reasons
            assert all(reason is None for reason in reasons[:-1])
            assert "".join(c["choices"][0]["text"] for c in chunks)
            assert response.text.endswith(f"data: {DONE}\n\n")
    assert len(set(stream_ids)) == len(bodies), f"streams share an id: {stream_ids}"
    assert widest[0] >= 2, "the four requests never ran in one step"
