"""Вывод результата (этап 7, FR-8): лог по секундам и события смены цели.

    SecondResult → EventDispatcher.publish → каждому стоку on_second (+ on_change при смене цели)

Стоки (протокол `EventSink`):
- `CsvLogSink` — CSV `output.log_path`, одна строка в секунду:
  `time,target,theta_deg,confidence,fps,second,n_frames`. Колонки из PLAN — первые; `second` — ключ окна
  (unix-секунды live / секунды от начала файла) для сверки с разметкой `recordings/*.labels.csv`;
  `n_frames` — кадров в окне. Файл дописывается, заголовок — у нового (пустого) файла; после каждой строки
  `flush`.
- `ConsoleSink` — строка в лог раз в секунду (`19:30:01  ROBOT  theta 4.2  conf 0.83 ...`, как в PLAN §1).
- `CallbackSink` — обычные функции в роли стока: точка расширения для робота (позже WebSocket/MQTT).

Время: live — `wall_ts = time.time()` → местное время; файл — секунды от начала файла → `HH:MM:SS`.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from src.contracts import EventSink, SecondResult, TargetChangeEvent

log = logging.getLogger(__name__)

CSV_COLUMNS: tuple[str, ...] = ("time", "target", "theta_deg", "confidence", "fps", "second", "n_frames")
"""Колонки PLAN (`time, target, theta_deg, confidence, fps`) первыми; `second`, `n_frames` — сверх них."""


def format_time(second: int, relative: bool) -> str:
    """Начало секундного окна для людей: файл (`relative`) — `HH:MM:SS` от начала, live — местное время."""
    if relative:
        sign = "-" if second < 0 else ""
        h, rem = divmod(abs(second), 3600)
        m, s = divmod(rem, 60)
        return f"{sign}{h:02d}:{m:02d}:{s:02d}"
    return datetime.fromtimestamp(second).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_theta(theta: float | None) -> str:
    return f"{theta:.1f}" if theta is not None else ""


# --------------------------------------------------------------------------- стоки


class CsvLogSink:
    """CSV-лог по секундам (FR-8)."""

    def __init__(self, path: str | Path, *, relative_time: bool) -> None:
        self.path = Path(path)
        self._relative = relative_time
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rotate_if_other_header()
        self._file: TextIO | None = self.path.open("a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        if self._file.tell() == 0:
            self._writer.writerow(CSV_COLUMNS)
            self._file.flush()

    def _rotate_if_other_header(self) -> None:
        """Файл с другим заголовком (старая версия колонок) → переименовать в `<имя>.<mtime>.csv`.

        Иначе дописанные строки оказались бы под чужими колонками.
        """
        if not self.path.is_file() or self.path.stat().st_size == 0:
            return
        with self.path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), None)
        if header == list(CSV_COLUMNS):
            return
        stamp = datetime.fromtimestamp(self.path.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
        old = self.path.with_name(f"{self.path.stem}.{stamp}{self.path.suffix}")
        self.path.rename(old)
        log.warning("log %s has other columns %s, moved to %s", self.path, header, old)

    def on_second(self, result: SecondResult) -> None:
        if self._file is None:
            return
        self._writer.writerow(
            (
                format_time(result.second, self._relative),
                result.target,
                _fmt_theta(result.theta_deg),
                f"{result.confidence:.2f}",
                f"{result.fps:.1f}",
                result.second,
                result.n_frames,
            )
        )
        self._file.flush()

    def on_change(self, event: TargetChangeEvent) -> None:
        """События в CSV не пишутся: смена видна по соседним строкам."""

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class ConsoleSink:
    """Строка в лог на каждую секунду."""

    def __init__(self, *, relative_time: bool, logger: logging.Logger | None = None) -> None:
        self._relative = relative_time
        self._log = logger or log

    def on_second(self, result: SecondResult) -> None:
        # ASCII: «θ» в лог не пишем — перенаправленный вывод на Windows (cp1252) его не закодирует
        theta = f"theta {result.theta_deg:5.1f}" if result.theta_deg is not None else "theta     -"
        self._log.info(
            "%s  %-8s  %s  conf %.2f  fps %4.1f  n %d",
            format_time(result.second, self._relative),
            result.target,
            theta,
            result.confidence,
            result.fps,
            result.n_frames,
        )

    def on_change(self, event: TargetChangeEvent) -> None:
        """Смены цели — через `CallbackSink` (`output.events.callback`)."""


class CallbackSink:
    """Функции-обработчики в роли стока; любая может быть None."""

    def __init__(
        self,
        on_second: Callable[[SecondResult], None] | None = None,
        on_change: Callable[[TargetChangeEvent], None] | None = None,
    ) -> None:
        self._on_second = on_second
        self._on_change = on_change

    def on_second(self, result: SecondResult) -> None:
        if self._on_second is not None:
            self._on_second(result)

    def on_change(self, event: TargetChangeEvent) -> None:
        if self._on_change is not None:
            self._on_change(event)


# --------------------------------------------------------------------------- рассылка


class EventDispatcher:
    """Рассылает секундные результаты стокам и порождает `TargetChangeEvent` при смене цели.

    Первая секунда события не даёт (сменять нечего). Ошибка стока не мешает остальным и главному циклу:
    первая ошибка стока пишется с traceback, следующие только считаются (`errors`).
    """

    def __init__(self, sinks: Sequence[EventSink]) -> None:
        self._sinks = tuple(sinks)
        self._prev: str | None = None
        self._failed: set[int] = set()
        self.errors = 0
        self.n_seconds = 0
        self.n_changes = 0
        self.target_counts: Counter[str] = Counter()
        self.last_result: SecondResult | None = None
        self.last_event: TargetChangeEvent | None = None

    @property
    def sinks(self) -> tuple[EventSink, ...]:
        return self._sinks

    def publish(self, result: SecondResult) -> TargetChangeEvent | None:
        self.n_seconds += 1
        self.target_counts[result.target] += 1
        self.last_result = result
        for sink in self._sinks:
            self._call(sink, "on_second", result)
        event: TargetChangeEvent | None = None
        if self._prev is not None and result.target != self._prev:
            event = TargetChangeEvent(
                second=result.second,
                previous=self._prev,
                current=result.target,
                theta_deg=result.theta_deg,
                confidence=result.confidence,
            )
            self.n_changes += 1
            self.last_event = event
            for sink in self._sinks:
                self._call(sink, "on_change", event)
        self._prev = result.target
        return event

    def close(self) -> None:
        for sink in self._sinks:
            close = getattr(sink, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    log.exception("events: closing %s failed", type(sink).__name__)

    def _call(self, sink: EventSink, method: str, arg: SecondResult | TargetChangeEvent) -> None:
        try:
            getattr(sink, method)(arg)
        except Exception:
            self.errors += 1
            if id(sink) not in self._failed:
                self._failed.add(id(sink))
                log.exception(
                    "events: %s.%s failed (further errors are only counted)", type(sink).__name__, method
                )
