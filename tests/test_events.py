"""Этап 7: стоки вывода — CSV-лог по секундам, консоль, callback; устойчивость рассылки к ошибкам."""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

import pytest

from src.contracts import ROBOT, SecondResult, TargetChangeEvent
from src.events import CSV_COLUMNS, CallbackSink, ConsoleSink, CsvLogSink, EventDispatcher, format_time


def result(second: int, target: str = ROBOT, theta: float | None = 4.25) -> SecondResult:
    return SecondResult(
        second=second, target=target, theta_deg=theta, confidence=0.8333, fps=29.84, n_frames=30
    )


def test_format_time_relative_and_live() -> None:
    assert format_time(0, relative=True) == "00:00:00"
    assert format_time(3725, relative=True) == "01:02:05"
    ts = 1767000000
    assert format_time(ts, relative=False) == datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def read_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def test_csv_rows_and_header_once_on_append(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "gaze_log.csv"  # каталога ещё нет
    sink = CsvLogSink(path, relative_time=True)
    sink.on_second(result(0))
    sink.on_second(result(1, "NONE", theta=None))
    sink.on_change(
        TargetChangeEvent(second=1, previous=ROBOT, current="NONE", theta_deg=None, confidence=1.0)
    )
    sink.close()
    sink = CsvLogSink(path, relative_time=True)  # второй запуск дописывает
    sink.on_second(result(5, "BALL", theta=11.0))
    sink.close()
    rows = read_rows(path)
    assert rows[0] == list(CSV_COLUMNS)
    assert rows[0][:5] == ["time", "target", "theta_deg", "confidence", "fps"]  # колонки PLAN первыми
    assert rows[1:] == [
        ["00:00:00", "ROBOT", "4.2", "0.83", "29.8", "0", "30"],
        ["00:00:01", "NONE", "", "0.83", "29.8", "1", "30"],
        ["00:00:05", "BALL", "11.0", "0.83", "29.8", "5", "30"],
    ]


def test_csv_is_flushed_every_row(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    sink = CsvLogSink(path, relative_time=False)
    sink.on_second(result(1767000000))
    assert len(read_rows(path)) == 2  # видно до close — лог переживает падение
    sink.close()
    sink.close()  # повторный close безопасен
    sink.on_second(result(1767000001))  # после close — молча ничего


def test_console_sink_logs_each_second(caplog: pytest.LogCaptureFixture) -> None:
    sink = ConsoleSink(relative_time=True)
    with caplog.at_level(logging.INFO, logger="src.events"):
        sink.on_second(result(7))
        sink.on_second(result(8, "NONE", theta=None))
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 2
    assert lines[0].startswith("00:00:07  ROBOT") and "conf 0.83" in lines[0]
    assert "NONE" in lines[1]


def test_callback_sink() -> None:
    seconds: list[SecondResult] = []
    events: list[TargetChangeEvent] = []
    CallbackSink(on_second=seconds.append, on_change=events.append).on_second(result(1))
    disp = EventDispatcher([CallbackSink(on_change=events.append), CallbackSink()])
    disp.publish(result(1, ROBOT))
    disp.publish(result(2, "BALL"))
    assert len(seconds) == 1
    assert [(e.previous, e.current) for e in events] == [(ROBOT, "BALL")]


class FailingSink:
    def on_second(self, result: SecondResult) -> None:
        raise RuntimeError("socket closed")

    def on_change(self, event: TargetChangeEvent) -> None:
        raise RuntimeError("socket closed")


def test_failing_sink_does_not_block_others(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    seconds: list[SecondResult] = []
    events: list[TargetChangeEvent] = []
    csv_sink = CsvLogSink(tmp_path / "log.csv", relative_time=True)
    disp = EventDispatcher(
        [FailingSink(), csv_sink, CallbackSink(on_second=seconds.append, on_change=events.append)]
    )
    with caplog.at_level(logging.ERROR, logger="src.events"):
        for i, t in enumerate([ROBOT, "BALL", "BALL"]):
            disp.publish(result(i, t))
    assert len(seconds) == 3 and len(events) == 1
    assert disp.errors == 4  # 3 × on_second + 1 × on_change
    assert len([r for r in caplog.records if r.levelno >= logging.ERROR]) == 1  # traceback только один раз
    disp.close()
    assert len(read_rows(tmp_path / "log.csv")) == 4


def test_csv_with_other_header_is_rotated(tmp_path: Path) -> None:
    path = tmp_path / "gaze_log.csv"
    path.write_text("time,second,target\n2026-01-01 00:00:00,1,ROBOT\n", encoding="utf-8")
    sink = CsvLogSink(path, relative_time=True)
    sink.close()
    rotated = [p for p in tmp_path.iterdir() if p.name != "gaze_log.csv"]
    assert len(rotated) == 1 and rotated[0].read_text(encoding="utf-8").startswith("time,second,target")
    assert path.read_text(encoding="utf-8").splitlines() == [",".join(CSV_COLUMNS)]
    # тот же заголовок — файл дописывается, без переименования
    CsvLogSink(path, relative_time=True).close()
    assert len(list(tmp_path.iterdir())) == 2
