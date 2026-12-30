"""Тесты источника кадров на синтетическом видео (не запись людей; создаётся во временной папке).

Этап 8: сторож live-источника на подставном `VideoCapture`, у которого `read()` зависает.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import ReconnectConfig, SourceConfig, load_config
from src.contracts import Frame
from src.timing import FpsMeter
from src.video_source import OpenCVVideoSource, make_source_id

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
N_FRAMES = 30
W, H = 64, 48


def write_video(path: Path, n: int = N_FRAMES, fps: float = 30.0) -> None:
    """MJPG-видео; яркость кадра i = 8·i (номер кадра восстанавливается приблизительно)."""
    tmp = path.with_name("_tmp_" + path.name)
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    assert writer.isOpened()
    for i in range(n):
        writer.write(np.full((H, W, 3), min(8 * i, 255), dtype=np.uint8))
    writer.release()
    os.replace(tmp, path)  # атомарно: источник не увидит недописанный файл


def file_cfg(path: Path, *, realtime: bool, initial: float = 0.05, max_delay: float = 0.1) -> SourceConfig:
    base = load_config(REPO_CONFIG).source
    return replace(
        base,
        type="file",
        file_path=str(path),
        realtime_file_playback=realtime,
        reconnect=ReconnectConfig(initial_delay_s=initial, max_delay_s=max_delay, read_timeout_s=1.0),
    )


def drain(src: OpenCVVideoSource, *, deadline_s: float = 10.0, sleep_s: float = 0.0) -> list[Frame]:
    frames: list[Frame] = []
    t_end = time.monotonic() + deadline_s
    while time.monotonic() < t_end:
        frame = src.read_latest(timeout=0.5)
        if frame is not None:
            frames.append(frame)
            if sleep_s:
                time.sleep(sleep_s)
        elif src.finished:
            break
    return frames


def test_offline_file_delivers_every_frame(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    write_video(video)
    with OpenCVVideoSource(file_cfg(video, realtime=False)) as src:
        frames = drain(src, sleep_s=0.005)
        assert src.finished
        assert src.read_latest(timeout=1.0) is None
        assert not src.is_connected
    assert len(frames) == N_FRAMES
    assert [f.idx for f in frames] == list(range(N_FRAMES))
    ts = [f.ts for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
    assert ts[0] == pytest.approx(0.0, abs=1e-3)
    assert ts[-1] == pytest.approx((N_FRAMES - 1) / 30.0, abs=0.01)  # медиа-время
    assert all(f.wall_ts == f.ts for f in frames)  # файл: секунды от начала
    brightness = [float(f.image.mean()) for f in frames]
    assert all(abs(b - 8 * i) < 4 for i, b in enumerate(brightness))  # порядок кадров сохранён
    assert frames[0].image.shape == (H, W, 3)
    assert src.frame_size == (W, H)
    assert src.dropped == 0
    assert frames[0].source_id == "file:clip.avi"


def test_realtime_file_drops_frames_for_slow_consumer(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    write_video(video, fps=60.0)  # 0.5 с проигрывания
    with OpenCVVideoSource(file_cfg(video, realtime=True)) as src:
        t0 = time.monotonic()
        frames = drain(src, sleep_s=0.1)
        elapsed = time.monotonic() - t0
    assert 0 < len(frames) < N_FRAMES
    assert src.dropped > 0
    idx = [f.idx for f in frames]
    assert idx == sorted(set(idx))
    assert elapsed >= 0.4  # темп медиа-времени, а не «как можно быстрее»


def test_missing_file_reconnects_when_it_appears(tmp_path: Path) -> None:
    video = tmp_path / "late.avi"
    with OpenCVVideoSource(file_cfg(video, realtime=False)) as src:
        time.sleep(0.3)
        assert not src.is_connected
        assert not src.finished
        assert src.read_latest(timeout=0.05) is None
        assert src.failed_attempts >= 2
        write_video(video)
        first = src.read_latest(timeout=5.0)
        assert first is not None and first.idx == 0
        assert src.is_connected
        rest = drain(src)
    assert 1 + len(rest) == N_FRAMES


def test_stop_interrupts_backoff(tmp_path: Path) -> None:
    src = OpenCVVideoSource(file_cfg(tmp_path / "nope.avi", realtime=False, initial=30.0, max_delay=30.0))
    src.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    src.stop()
    assert time.monotonic() - t0 < 1.0
    assert src._thread is not None and not src._thread.is_alive()
    src.stop()  # идемпотентно
    assert src.read_latest(timeout=1.0) is None
    with pytest.raises(RuntimeError):
        src.start()


def test_source_id_hides_credentials() -> None:
    base = load_config(REPO_CONFIG).source
    assert make_source_id(replace(base, type="webcam", webcam_index=1)) == "webcam:1"
    url_cfg = replace(base, type="url", url="rtsp://user:secret@10.0.0.5:554/live")
    assert make_source_id(url_cfg) == "url:10.0.0.5:554/live"


def test_fps_meter() -> None:
    m = FpsMeter(window_s=1.0)
    assert m.fps(0.0) == 0.0
    for i in range(31):
        m.tick(10.0 + i / 30)
    assert m.fps(11.0) == pytest.approx(30.0, rel=0.05)
    assert m.fps(13.0) == 0.0  # тиков не было дольше окна


# --------------------------------------------------------------------------- этап 8: сторож


class FakeCap:
    """Подставной `cv2.VideoCapture`: `n_ok` кадров (None — без конца), затем `read()` висит до `hang`."""

    def __init__(self, n_ok: int | None, hang: threading.Event | None = None) -> None:
        self.n_ok = n_ok
        self.hang = hang
        self.reads = 0
        self.released_in: str | None = None

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.n_ok is not None and self.reads >= self.n_ok:
            assert self.hang is not None
            self.hang.wait()  # как зависший драйвер: ни кадра, ни ошибки
            return False, None
        self.reads += 1
        time.sleep(0.01)
        return True, np.zeros((H, W, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released_in = threading.current_thread().name


class ScriptedSource(OpenCVVideoSource):
    """`_open` отдаёт заготовленные капы по очереди; None — неудачное открытие."""

    def __init__(self, cfg: SourceConfig, caps: list[FakeCap | None]) -> None:
        super().__init__(cfg)
        self.caps = caps

    def _open(self) -> FakeCap | None:  # type: ignore[override]
        return self.caps.pop(0) if self.caps else None


def wait_until(cond: Callable[[], bool], timeout: float = 3.0) -> bool:
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def test_watchdog_reopens_hung_live_source() -> None:
    base = load_config(REPO_CONFIG).source
    cfg = replace(
        base,
        type="url",
        url="rtsp://camera.local/live",
        reconnect=ReconnectConfig(initial_delay_s=0.4, max_delay_s=0.4, read_timeout_s=0.3),
    )
    release = threading.Event()
    hung = FakeCap(n_ok=10, hang=release)
    good = FakeCap(n_ok=None)
    src = ScriptedSource(cfg, [hung, None, good])  # None: первое переоткрытие не удалось → видно «потерян»
    src.start()
    try:
        assert wait_until(lambda: hung.reads == 10 and src.is_connected)
        t_hang = time.monotonic()
        # Кадров нет дольше read_timeout_s → потерян (а не CONNECTED с замёрзшей картинкой).
        assert wait_until(lambda: not src.is_connected, timeout=2.0)
        assert time.monotonic() - t_hang >= 0.25
        assert src.stalls == 1
        # Новый поток захвата: неудачное открытие, backoff, затем снова кадры — без рестарта.
        assert wait_until(lambda: src.is_connected and good.reads > 5)
        assert src.reconnects == 1
        assert src.failed_attempts == 1
        while src.read_latest(timeout=0.0) is not None:
            pass
        assert src.read_latest(timeout=1.0) is not None
        # Зависший read() вернулся: брошенный поток сам освобождает свой кап и не трогает статус.
        release.set()
        assert wait_until(lambda: hung.released_in is not None)
        assert hung.released_in is not None and hung.released_in.endswith("#1")
        assert src.is_connected
        assert src.read_latest(timeout=1.0) is not None
        assert src.stalls == 1
    finally:
        release.set()
        src.stop()
    assert good.released_in is not None and good.released_in.endswith("#2")


def test_file_source_has_no_watchdog(tmp_path: Path) -> None:
    video = tmp_path / "v.avi"
    write_video(video)
    with OpenCVVideoSource(file_cfg(video, realtime=False)) as src:
        assert src._watchdog is None
        assert len(drain(src)) == N_FRAMES
