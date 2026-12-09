"""Deterministic virtual clock plus a wall-clock implementation.

Timers are the only source of time, so the whole cluster simulation can be
driven deterministically without real ``sleep`` calls.
"""

from __future__ import annotations

import heapq
import itertools
import time
from typing import Callable


class VirtualClock:
    def __init__(self) -> None:
        self._now = 0.0
        self._events: list[tuple[float, int, Callable[[], None]]] = []
        self._counter = itertools.count()

    def now(self) -> float:
        return self._now

    def schedule(self, delay: float, callback: Callable[[], None]) -> int:
        if delay < 0:
            raise ValueError("timer delay must be non-negative")
        token = next(self._counter)
        heapq.heappush(self._events, (self._now + delay, token, callback))
        return token

    def periodic(
        self, interval: float, callback: Callable[[], None]
    ) -> Callable[[], None]:
        state = {"cancelled": False}

        def tick() -> None:
            if state["cancelled"]:
                return
            callback()
            if not state["cancelled"]:
                self.schedule(interval, tick)

        self.schedule(interval, tick)

        def cancel() -> None:
            state["cancelled"] = True

        return cancel

    def advance(self, seconds: float) -> None:
        deadline = self._now + seconds
        while self._events and self._events[0][0] <= deadline:
            when, _token, callback = heapq.heappop(self._events)
            self._now = when
            callback()
        self._now = deadline

    def run_until(self, deadline: float) -> None:
        self.advance(max(0.0, deadline - self._now))


class WallClock:
    def now(self) -> float:
        return time.monotonic()

    def schedule(self, delay: float, callback: Callable[[], None]) -> int:
        # The latency micro-benchmark runs synchronously and never needs
        # timers; keep a minimal implementation for interface parity.
        raise NotImplementedError("wall clock timers are not used in the harness")
