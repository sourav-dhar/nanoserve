"""Timers for the three serving metrics the harness reports: throughput, TTFT, and ITL.

The engine records raw event timestamps per request, and the benchmark code turns them
into metrics. Keeping the timing primitive small and in one place means the engine and
the harness measure the same way.

Every timestamp is a monotonic clock reading in seconds. A monotonic clock has an
arbitrary zero that differs between processes and machines, so readings from two processes
are never compared. The engine side owns ``RequestTiming``: ``arrival`` is stamped by the
engine process when it receives the request, and every other time in the same record comes
from that same process's clock. Each request carries its own arrival and event times, so
out-of-order streaming stays correct. A harness that sends requests from another process
keeps its own send and receive timestamps, and does not subtract them from engine times.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Self


def now() -> float:
    """Monotonic seconds, unaffected by system clock adjustments during a run."""
    return time.monotonic()


@dataclass
class RequestTiming:
    """The event times of one request, from arrival to finish.

    - ``arrival``: when the engine process received the request, read from the engine's
      own clock. A harness-side send time belongs in the harness's own timestamps, not here.
      TTFT is the gap from here to ``first_token``.
    - ``first_token``: when the first output token was produced.
    - ``token_times``: the time of every output token, in order. Successive gaps are the
      inter-token latencies (ITL).
    - ``finish``: when the request completed (EOS, stop string, or the token limit).
    """

    # The lambda looks `now` up at call time, so a patched clock reaches the default.
    arrival: float = field(default_factory=lambda: now())
    first_token: float | None = None
    token_times: list[float] = field(default_factory=list)
    finish: float | None = None

    def record_token(self, t: float | None = None) -> None:
        t = now() if t is None else t
        if self.first_token is None:
            self.first_token = t
        self.token_times.append(t)

    def record_finish(self, t: float | None = None) -> None:
        self.finish = now() if t is None else t

    @property
    def ttft(self) -> float | None:
        """Time to first token in seconds, or None before the first token."""
        if self.first_token is None:
            return None
        return self.first_token - self.arrival

    @property
    def itls(self) -> list[float]:
        """Inter-token latencies in seconds, one per gap between output tokens."""
        return [
            self.token_times[i] - self.token_times[i - 1] for i in range(1, len(self.token_times))
        ]

    @property
    def num_output_tokens(self) -> int:
        return len(self.token_times)

    @property
    def latency(self) -> float | None:
        """End-to-end latency, arrival to finish, in seconds, or None before the finish."""
        if self.finish is None:
            return None
        return self.finish - self.arrival


class StepTimer:
    """A context manager that times one engine step.

    The following code measures the cost of a single step::

        with StepTimer() as t:
            engine.step()
        step_seconds = t.elapsed

    ``elapsed`` is set on exit, including when the body raises.
    """

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> Self:
        self._start = now()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = now() - self._start
