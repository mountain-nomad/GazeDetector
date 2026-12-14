"""Фильтры сглаживания во времени (этап 3; этап 4 переиспользует для вектора взгляда G).

One Euro filter (Casiez, Roussel, Vogel, CHI 2012): экспоненциальное сглаживание с частотой среза,
растущей со скоростью сигнала — мало дрожания в покое и малая задержка при движении.
"""

from __future__ import annotations

import math
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

T = TypeVar("T", float, NDArray[np.float64])


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Сглаживание скаляра или numpy-вектора по времени `t` (сек, монотонное).

    `min_cutoff` (Гц) — срез в покое: меньше → глаже, но больше задержка. `beta` — насколько срез растёт со
    скоростью: больше → меньше задержка на быстрых движениях. `d_cutoff` — срез для оценки скорости.
    Повторный или убывающий `t` не обновляет фильтр (возвращается последнее значение).
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: float | NDArray[np.float64] | None = None
        self._dx: float | NDArray[np.float64] = 0.0
        self._t: float | None = None

    @property
    def last_t(self) -> float | None:
        return self._t

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._t = None

    def __call__(self, x: T, t: float) -> T:
        if self._x is None or self._t is None:
            self._x = x.copy() if isinstance(x, np.ndarray) else x
            self._dx = np.zeros_like(x) if isinstance(x, np.ndarray) else 0.0
            self._t = t
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x.copy() if isinstance(self._x, np.ndarray) else self._x  # type: ignore[return-value]
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = self._dx + a_d * (dx - self._dx)
        speed = float(np.linalg.norm(self._dx)) if isinstance(self._dx, np.ndarray) else abs(self._dx)
        a = _alpha(self.min_cutoff + self.beta * speed, dt)
        self._x = self._x + a * (x - self._x)
        self._t = t
        return self._x.copy() if isinstance(self._x, np.ndarray) else self._x  # type: ignore[return-value]
