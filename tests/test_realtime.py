"""Этап 8: главный цикл `run()` в реальном времени — без mediapipe/ultralytics, лицо/поза/взгляд подставные.

- медленный детектор (sleep) не роняет FPS главного цикла — падает только частота объектов;
- обрыв live-источника закрывает секундное окно по таймеру, строк за время обрыва нет;
- `--offline`: два прогона одного файла дают одинаковую последовательность целей в CSV;
- `FrameGapMonitor`.
"""

from __future__ import annotations

import csv
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import AppConfig, load_config
from src.contracts import (
    CameraIntrinsics,
    Detection,
    FaceLandmarks,
    Frame,
    GazeObs,
    HeadPose,
    SecondResult,
    TrackedObject,
    Vec3,
)
from src.events import CallbackSink, CsvLogSink, EventDispatcher
from src.geometry import normalize
from src.main import run
from src.object_pipeline import ObjectPipeline
from src.object_tracker import ByteTracker
from src.timing import FrameGapMonitor
from src.video_source import OpenCVVideoSource
from tests.test_video_source import file_cfg, write_video

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
E = np.array([0.0, 0.0, 0.6])
"""Глаза человека — 0.6 м перед камерой."""
ROBOT = np.zeros(3)
BALL_T = np.array([0.25, 0.1, 0.6])
"""Центр мяча, м: от E ровно 90° от направления на робота."""
AWAY = np.array([0.7, -0.7, 0.6])
"""Точка в стороне от всех целей."""
BALL_BOX = (2.0, 2.0, 14.0, 14.0)
FACE_BOX = (30.0, 2.0, 60.0, 40.0)


@pytest.fixture(scope="module")
def cfg() -> AppConfig:
    return load_config(REPO_CONFIG)


# --------------------------------------------------------------------------- подставные модули


class StubFace:
    """`FaceLandmarkDetector`: лицо в каждом кадре, без моргания."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s

    def process(self, frame: Frame) -> FaceLandmarks:
        if self.delay_s:
            time.sleep(self.delay_s)
        return FaceLandmarks(
            frame_idx=frame.idx,
            ts=frame.ts,
            landmarks_px=np.zeros((478, 3), dtype=np.float32),
            bbox_px=FACE_BOX,
            blink_left=0.0,
            blink_right=0.0,
            is_blink=False,
        )

    def close(self) -> None:
        pass


class StubPose:
    """`HeadPoseEstimator`: голова в E, лицо к камере."""

    def estimate(self, face: FaceLandmarks, cam: CameraIntrinsics) -> HeadPose:
        return HeadPose(
            frame_idx=face.frame_idx,
            ts=face.ts,
            R=np.diag([1.0, -1.0, -1.0]),
            t=E,
            eye_center=E,
            forward=normalize(-E),
            depth_source="iris",
        )


class ScriptedGaze:
    """`GazeEstimator`: G из E в точку `look_at(ts)`."""

    def __init__(self, look_at: Callable[[float], Vec3]) -> None:
        self.look_at = look_at

    def estimate(self, face: FaceLandmarks, pose: HeadPose, cam: CameraIntrinsics) -> GazeObs:
        G = normalize(self.look_at(face.ts) - pose.eye_center)
        return GazeObs(
            frame_idx=face.frame_idx, ts=face.ts, E=pose.eye_center, G=G, confidence=1.0, is_blink=False
        )


class BallDetector:
    """`ObjectDetector`: мяч в одном и том же месте; `sleep` вместо модели."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[int] = []
        self.threads: set[str] = set()

    def detect(self, frame: Frame) -> list[Detection]:
        self.calls.append(frame.idx)
        self.threads.add(threading.current_thread().name)
        if self.delay_s:
            time.sleep(self.delay_s)
        return [Detection(bbox_px=BALL_BOX, label="ball", score=0.9)]


class FixedDepth:
    """`DepthEstimator`: мяч в BALL_T."""

    def estimate(
        self,
        frame: Frame,
        objects: Sequence[TrackedObject],
        cam: CameraIntrinsics,
        face_anchor: HeadPose | None,
    ) -> list[TrackedObject]:
        return [replace(o, center_3d=BALL_T.copy(), radius_m=0.1, depth_source="size_prior") for o in objects]


class FakeLiveSource:
    """Live-источник по расписанию: `segments` — [(длительность, с, есть ли кадры)], кадры `fps` Гц.

    Как слот «последний кадр»: медленный потребитель пропускает кадры. После расписания — `finished`.
    """

    def __init__(self, segments: Sequence[tuple[float, bool]], fps: float = 30.0) -> None:
        self.segments = tuple(segments)
        self.fps = fps
        self.source_id = "fake:0"
        self.frame_size: tuple[int, int] | None = (64, 48)
        self.reconnects = 0
        self.stalls = 0
        self.t0 = 0.0
        self._last_k = -1
        self._img = np.zeros((48, 64, 3), dtype=np.uint8)

    @property
    def total_s(self) -> float:
        return sum(d for d, _ in self.segments)

    def _delivering(self, t: float) -> bool:
        acc = 0.0
        for duration, on in self.segments:
            acc += duration
            if t < acc:
                return on
        return False

    def start(self) -> None:
        self.t0 = time.monotonic()

    def stop(self) -> None:
        pass

    @property
    def is_connected(self) -> bool:
        return self._delivering(time.monotonic() - self.t0)

    @property
    def finished(self) -> bool:
        return time.monotonic() - self.t0 >= self.total_s

    def read_latest(self, timeout: float | None = None) -> Frame | None:
        deadline = time.monotonic() + (timeout or 0.0)
        while True:
            now = time.monotonic()
            t = now - self.t0
            k = int(t * self.fps)
            if k > self._last_k and self._delivering(t):
                self._last_k = k
                return Frame(image=self._img, ts=now, wall_ts=time.time(), idx=k, source_id=self.source_id)
            next_at = self.t0 + (k + 1) / self.fps
            if next_at > deadline:
                time.sleep(max(0.0, deadline - now))
                return None
            time.sleep(max(0.0, next_at - now))


def make_pipeline(cfg: AppConfig, detector: BallDetector, *, synchronous: bool = False) -> ObjectPipeline:
    tracker = ByteTracker(cfg.objects.tracker, high_conf=cfg.objects.detector.conf)
    return ObjectPipeline(detector, tracker, cfg.objects, depth=FixedDepth(), synchronous=synchronous)


# --------------------------------------------------------------------------- медленный детектор


def test_slow_detector_does_not_slow_down_face_loop(cfg: AppConfig) -> None:
    """Детектор 0.5 с на вызов в потоке объектов: главный цикл держит темп источника, объекты ~2 Гц."""
    source = FakeLiveSource([(2.5, True)], fps=30.0)
    detector = BallDetector(delay_s=0.5)
    objects = make_pipeline(cfg, detector)
    source.start()
    objects.start()
    try:
        stats = run(
            cfg,
            source,
            StubFace(delay_s=0.005),
            StubPose(),
            ScriptedGaze(lambda ts: ROBOT),
            display=False,
            objects=objects,
            live=True,
        )
    finally:
        objects.stop()
    assert stats.frames >= 0.85 * 30 * 2.5
    assert stats.avg_fps >= 25.0
    assert 2 <= objects.runs <= 6  # 0.5 с на шаг → ≤ 2 Гц вместо 5
    assert detector.threads == {"objects"}
    assert stats.latency_ms and float(np.percentile(stats.latency_ms, 95)) < 100.0
    assert stats.snap_age_s and max(stats.snap_age_s) >= 0.4  # медленный детектор виден по возрасту снапшота


# --------------------------------------------------------------------------- обрыв источника


def test_source_loss_closes_second_window_by_timer(cfg: AppConfig) -> None:
    window_s = 0.25
    cfg = replace(cfg, decision=replace(cfg.decision, window_s=window_s))
    on1, off, on2 = 0.7, 0.8, 0.6
    source = FakeLiveSource([(on1, True), (off, False), (on2, True)])
    published: list[tuple[float, SecondResult]] = []
    events = EventDispatcher([CallbackSink(on_second=lambda r: published.append((time.monotonic(), r)))])
    source.start()
    stats = run(
        cfg,
        source,
        StubFace(),
        StubPose(),
        ScriptedGaze(lambda ts: ROBOT),
        display=False,
        events=events,
        live=True,
    )
    t_off, t_on = source.t0 + on1, source.t0 + on1 + off
    during = [(t, r) for t, r in published if t_off < t < t_on]
    assert len(during) == 1  # окно закрыто по таймеру, не первым кадром после обрыва
    t_flush, row = during[0]
    assert t_flush - t_off >= window_s * 0.8 and t_flush - t_off < window_s + 0.3
    assert row.target == "ROBOT" and row.n_frames > 0
    assert any(t > t_on for t, _ in published)  # после восстановления строки снова идут
    assert stats.source_losses == 1


def test_file_source_has_no_timer_flush(cfg: AppConfig, tmp_path: Path) -> None:
    """У файла таймера нет: медленная обработка (здесь — лицо 20 мс) не делит секунды."""
    video = tmp_path / "v.avi"
    write_video(video, n=45)
    source = OpenCVVideoSource(file_cfg(video, realtime=False))
    rows: list[SecondResult] = []
    source.start()
    try:
        stats = run(
            cfg,
            source,
            StubFace(delay_s=0.02),
            StubPose(),
            ScriptedGaze(lambda ts: ROBOT),
            display=False,
            events=EventDispatcher([CallbackSink(on_second=rows.append)]),
            relative_time=True,
            live=False,
        )
    finally:
        source.stop()
    assert [(r.second, r.n_frames) for r in rows] == [(0, 30), (1, 15)]
    assert not stats.latency_ms and stats.source_losses == 0


# --------------------------------------------------------------------------- --offline: детерминизм


def offline_run(cfg: AppConfig, video: Path, log_path: Path) -> tuple[list[tuple[str, str]], BallDetector]:
    """Один прогон, как `python -m src.main --source video --offline --no-display --csv log_path`."""

    def look_at(ts: float) -> Vec3:  # секунда 0 — робот, 1 — мяч, 2 — мимо всего
        return ROBOT if ts < 1.0 else BALL_T if ts < 2.0 else AWAY

    source = OpenCVVideoSource(file_cfg(video, realtime=False))
    detector = BallDetector()
    objects = make_pipeline(cfg, detector, synchronous=True)
    events = EventDispatcher([CsvLogSink(log_path, relative_time=True)])
    source.start()
    objects.start()
    try:
        run(
            cfg,
            source,
            StubFace(),
            StubPose(),
            ScriptedGaze(look_at),
            display=False,
            objects=objects,
            events=events,
            relative_time=True,
            live=False,
        )
    finally:
        objects.stop()
        source.stop()
        events.close()
    with log_path.open(encoding="utf-8", newline="") as f:
        rows = [(r["second"], r["target"]) for r in csv.DictReader(f)]
    return rows, detector


def test_offline_runs_are_deterministic(cfg: AppConfig, tmp_path: Path) -> None:
    video = tmp_path / "rec.avi"
    write_video(video, n=90)  # 3 с по 30 Гц
    first, det1 = offline_run(cfg, video, tmp_path / "run1.csv")
    second, det2 = offline_run(cfg, video, tmp_path / "run2.csv")
    assert first == second == [("0", "ROBOT"), ("1", "BALL"), ("2", "NONE")]
    rate = cfg.objects.detector.rate_hz
    assert det1.calls == det2.calls
    assert len(det1.calls) == math.ceil(3.0 * rate)  # по сетке медиа-времени, не по wall-clock
    assert det1.threads == {threading.current_thread().name}  # без потока объектов


# --------------------------------------------------------------------------- FrameGapMonitor


def test_frame_gap_monitor() -> None:
    m = FrameGapMonitor(gap_s=1.0)
    assert not m.poll(100.0)  # до первого кадра обрыва нет
    assert m.on_frame(0.0) is None
    assert not m.poll(0.9)
    assert m.silence_s(0.9) == pytest.approx(0.9)
    assert m.poll(1.2) and m.lost
    assert not m.poll(5.0)  # один раз на разрыв
    assert m.on_frame(6.0) == pytest.approx(6.0)  # разрыв от последнего кадра до восстановления
    assert not m.lost and m.losses == 1
    assert m.on_frame(6.1) is None
    assert m.poll(7.5) and m.losses == 2
    with pytest.raises(ValueError):
        FrameGapMonitor(0.0)
