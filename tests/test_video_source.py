"""Тесты источника кадров на синтетическом видео (не запись людей; создаётся во временной папке)."""

from __future__ import annotations

import os
import time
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
