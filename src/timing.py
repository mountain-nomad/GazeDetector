"""Мелкие утилиты времени: счётчик FPS по скользящему окну."""

from __future__ import annotations

import time
from collections import deque


class FpsMeter:
    """FPS по скользящему окну `window_s`.

    `tick()` — отметить обработанный кадр. `fps()` падает до 0, если тиков не было дольше окна
    (например, источник отключился).
    """

    def __init__(self, window_s: float = 1.0) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        self._window_s = window_s
        self._ticks: deque[float] = deque()

    def tick(self, t: float | None = None) -> None:
        now = time.monotonic() if t is None else t
        self._ticks.append(now)
        self._prune(now)

    def fps(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        self._prune(t)
        if len(self._ticks) < 2:
            return 0.0
        span = self._ticks[-1] - self._ticks[0]
        return (len(self._ticks) - 1) / span if span > 0 else 0.0

    def _prune(self, now: float) -> None:
        while self._ticks and now - self._ticks[0] > self._window_s:
            self._ticks.popleft()
