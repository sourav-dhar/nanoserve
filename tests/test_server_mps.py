"""The server over a tiny model on MPS (S08, Task 6): the device really is MPS, and it works.

The tiny checkpoint is the one of the other server tests, served by an engine built with
``device="mps"`` passed explicitly (``dtype=None`` resolves to ``default_dtype("mps")``, BF16
where the probe passes). Every test asserts that the engine's device and its weights are on
MPS, so a silent fallback to CPU cannot make them pass.

BF16 logits on MPS depend on the batch composition. So no test compares a request run next to
others with one run alone: each compares a request run ALONE through the server with the same
request run ALONE on a second, identical engine (``oracle_run``), and the server tests
never send two requests at once. The marker is ``mps`` (not ``parity``), so ``make test-mps``
picks the file up.
"""

from __future__ import annotations

import pytest

from nanoserve.engine import LLMEngine
from tests.engine_helpers import greedy, tiny_config, write_gate_checkpoint
from tests.server_helpers import (
    COMPLETIONS,
    DONE,
    P11,
    AbortSpy,
    StepGate,
    app_client,
    comp,
    oracle_run,
    parse_sse,
    poll,
    wait_until_idle,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.mps]

MPS = {"device": "mps", "dtype": None}
GATE_STEP = 4
LONG = 100


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return write_gate_checkpoint(tmp_path_factory.mktemp("server-mps"), "qwen3")


def assert_on_mps(engine: LLMEngine) -> None:
    assert engine.config.device == "mps"
    assert {w.device.type for w in engine.model.weights.values()} == {"mps"}
    assert engine.model.weights["model.embed_tokens.weight"].dtype == engine.config.dtype


async def test_mps_stream_equals_non_stream_and_usage_is_exact(ckpt):
    """Stream and non-stream text equal the engine's run; usage equals its token counts.

    The oracle is a second engine with the same config, run alone; each server request also runs
    alone (BF16 on MPS depends on the batch, so only same-composition runs are comparable).
    A request that ends on an EOS token is not used: ``ignore_eos`` makes it run 12 tokens.
    """
    oracle = LLMEngine(tiny_config(ckpt, **MPS))
    assert_on_mps(oracle)
    expected = oracle_run(oracle, P11, greedy(12, ignore_eos=True))
    assert expected.text and expected.completion_tokens == 12
    async with app_client(ckpt, **MPS) as h:
        assert_on_mps(h.engine)
        plain = await h.post(COMPLETIONS, comp(P11, 12))
        assert plain.status_code == 200, plain.text
        body = plain.json()
        assert body["choices"][0]["text"] == expected.text
        assert body["usage"] == {
            "prompt_tokens": expected.prompt_tokens,
            "completion_tokens": expected.completion_tokens,
            "total_tokens": expected.prompt_tokens + expected.completion_tokens,
        }
        streamed = await h.post(COMPLETIONS, comp(P11, 12, stream=True))
        assert streamed.status_code == 200, streamed.text
        events = parse_sse(streamed.text)
        assert events[-1] == DONE
        chunks = [e for e in events[:-1] if isinstance(e, dict)]
        text = "".join(c["choices"][0]["text"] for c in chunks)
        assert text == body["choices"][0]["text"] == expected.text
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        await h.assert_drained()


async def test_mps_disconnect_frees_blocks(ckpt):
    """A client that leaves after three chunks gets its request aborted and its blocks freed.

    The engine thread is held in its 4th step (a ``StepGate``) until the client has gone, so the
    100-token request cannot finish first; the pool must then be whole again.
    """
    gates: list[StepGate] = []
    async with app_client(
        ckpt,
        raise_app_exceptions=False,
        prepare=lambda engine: gates.append(StepGate(engine, at=GATE_STEP)),
        **MPS,
    ) as h:
        assert_on_mps(h.engine)
        gate = gates[0]
        spy = AbortSpy(h.async_engine)
        body = comp("small", LONG, stream=True)
        async with h.call(COMPLETIONS, body, disconnect_after_body_messages=3) as call:
            assert await call.wait_done() is None
            assert call.status == 200
            await poll(lambda: gate.reached.is_set(), 20, "the held step")
            gate.release.set()
            await poll(lambda: len(spy.calls) == 1, 20, "the applied abort")
            _, aborted, _, _ = spy.calls[0]
            assert aborted is True  # the request was live when the abort was applied
        await wait_until_idle(h.async_engine)
        outputs = gate.outputs
        assert outputs and not any(o.finished for o in outputs)
        assert len(outputs) < LONG
        await h.assert_drained()
        # the whole pool is free again
        assert h.engine.allocator.num_free_blocks == h.engine.config.num_kv_blocks
