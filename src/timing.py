"""Мелкие утилиты времени: счётчик FPS по скользящему окну, монитор разрывов потока кадров (этап 8)."""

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


class FrameGapMonitor:
    """Разрыв потока кадров (этап 8): кадров нет дольше `gap_s` → «потерян», следующий кадр → «восстановлен».

    Главный цикл live-источника по нему закрывает секундное окно при обрыве (`SecondAggregator.flush`),
    не дожидаясь первого кадра следующей секунды. До первого кадра разрыва нет (старт — не обрыв).
    """

    def __init__(self, gap_s: float) -> None:
        if gap_s <= 0:
            raise ValueError("gap_s must be > 0")
        self._gap_s = gap_s
        self._last: float | None = None
        self._lost_since: float | None = None
        """Время последнего кадра перед потерей; None — не потерян."""
        self.losses = 0

    @property
    def lost(self) -> bool:
        return self._lost_since is not None

    def on_frame(self, now: float) -> float | None:
        """Отметить кадр. Источник считался потерянным → длительность разрыва, сек; иначе None."""
        gap = now - self._lost_since if self._lost_since is not None else None
        self._lost_since = None
        self._last = now
        return gap

    def poll(self, now: float) -> bool:
        """True один раз на разрыв: когда кадров нет дольше `gap_s`."""
        if self._last is None or self._lost_since is not None or now - self._last <= self._gap_s:
            return False
        self._lost_since = self._last
        self.losses += 1
        return True

    def silence_s(self, now: float) -> float:
        """Сколько секунд нет кадров (0 до первого кадра)."""
        return now - self._last if self._last is not None else 0.0
