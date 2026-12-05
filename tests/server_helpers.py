"""Helpers for the server and async-engine tests (kept out of ``conftest.py``).

``within`` bounds every await of a test, ``tiny_async_engine`` builds the tiny CPU engine on its
own thread, ``wait_for_event`` waits for a ``threading.Event`` without blocking the loop, and
``inject_nan_row`` plants a NaN logits row (the idea of ``Spy`` in ``test_engine_pressure.py``).
"""

from __future__ import annotations

import asyncio
import pathlib
import threading
from collections.abc import Awaitable

import pytest

from nanoserve.engine.async_engine import AsyncEngine
from nanoserve.engine.llm_engine import LLMEngine
from tests.engine_helpers import tiny_config


async def within[T](seconds: float, awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` for at most ``seconds``; a timeout fails the test with a clear message."""
    scope = asyncio.timeout(seconds)
    try:
        async with scope:
            return await awaitable
    except TimeoutError:
        if scope.expired():
            pytest.fail(f"timed out after {seconds}s waiting for {awaitable!r}", pytrace=False)
        raise  # the awaited code's own TimeoutError, not ours


async def wait_for_event(event: threading.Event, seconds: float = 10.0) -> None:
    """Wait for a ``threading.Event`` off the loop; fail the test if it is not set in time."""
    was_set = await within(seconds + 2, asyncio.to_thread(event.wait, seconds))
    assert was_set, f"threading.Event not set within {seconds}s"


def tiny_async_engine(path: pathlib.Path, **config_overrides) -> AsyncEngine:
    """The tiny CPU engine of ``tiny_config(path, **config_overrides)``, wrapped and started.

    The test closes it (``await async_engine.aclose()``).
    """
    async_engine = AsyncEngine(LLMEngine(tiny_config(path, **config_overrides)))
    async_engine.start()
    return async_engine


def inject_nan_row(engine: LLMEngine, call: int, row: int = 0) -> None:
    """Make row ``row`` of the logits of the ``call``-th sampling step (from 0) NaN.

    The sampler then fails that row's request with ``finish_reason == "error"`` and samples the
    others. Patch before the first request is submitted.
    """
    real = engine.model.compute_logits
    calls = [0]

    def compute_logits(hidden, index):
        logits = real(hidden, index)
        if logits.shape[0] == 0:
            return logits
        this_call = calls[0]
        calls[0] += 1
        if this_call == call and row < logits.shape[0]:
            logits = logits.clone()
            logits[row, 3] = float("nan")
        return logits

    engine.model.compute_logits = compute_logits
