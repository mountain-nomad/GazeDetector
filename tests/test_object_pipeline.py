"""Этап 5: поток объектов с фейковым медленным детектором. Без ultralytics."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import ObjectsConfig, load_config
from src.contracts import BBox, Detection, Frame, TrackedObject
from src.object_pipeline import ObjectPipeline
from src.object_tracker import ByteTracker

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
_IMG = np.zeros((720, 1280, 3), dtype=np.uint8)
BALL: BBox = (100.0, 100.0, 160.0, 160.0)
FACE: BBox = (600.0, 100.0, 760.0, 300.0)


@pytest.fixture(scope="module")
def objects_cfg() -> ObjectsConfig:
    return load_config(REPO_CONFIG).objects


def frame(i: int) -> Frame:
    return Frame(image=_IMG, ts=time.monotonic(), wall_ts=time.time(), idx=i, source_id="test")


class SlowDetector:
    """Фейковый детектор: мяч + ложный «toy» на лице; `sleep` вместо модели."""

    def __init__(self, delay_s: float = 0.15, fail_on: set[int] | None = None) -> None:
        self.delay_s = delay_s
        self.fail_on = fail_on or set()
        self.calls: list[int] = []
        self.thread_names: set[str] = set()

    def detect(self, frame: Frame) -> list[Detection]:
        self.calls.append(frame.idx)
        self.thread_names.add(threading.current_thread().name)
        time.sleep(self.delay_s)
        if len(self.calls) in self.fail_on:
            raise RuntimeError("boom")
        return [
            Detection(bbox_px=BALL, label="ball", score=0.8),
            Detection(bbox_px=(605.0, 105.0, 755.0, 295.0), label="toy", score=0.9),
        ]


class RecordingTracker:
    def __init__(self, inner: ByteTracker) -> None:
        self.inner = inner
        self.seen: list[Sequence[Detection]] = []

    def update(self, detections: Sequence[Detection], frame: Frame) -> list[TrackedObject]:
        self.seen.append(list(detections))
        return self.inner.update(detections, frame)


def make(cfg: ObjectsConfig, det: SlowDetector) -> tuple[ObjectPipeline, RecordingTracker]:
    tracker = RecordingTracker(ByteTracker(cfg.tracker, high_conf=cfg.detector.conf))
    return ObjectPipeline(det, tracker, cfg), tracker


def test_run_once_filters_face_then_tracks(objects_cfg: ObjectsConfig) -> None:
    pipe, tracker = make(objects_cfg, SlowDetector(delay_s=0.0))
    pipe.run_once(frame(0), FACE)
    snap = pipe.run_once(frame(1), FACE)
    assert all(d.label == "ball" for d in tracker.seen[-1])  # toy на лице отброшен до трекера
    assert [(o.label, o.track_id) for o in snap.objects] == [("ball", 1)]
    assert snap.frame_idx == 1
    assert pipe.latest() is snap


def test_without_face_box_nothing_is_filtered(objects_cfg: ObjectsConfig) -> None:
    pipe, tracker = make(objects_cfg, SlowDetector(delay_s=0.0))
    pipe.run_once(frame(0), None)
    assert {d.label for d in tracker.seen[-1]} == {"ball", "toy"}


def test_submit_never_blocks_and_rate_is_limited(objects_cfg: ObjectsConfig) -> None:
    cfg = replace(objects_cfg, detector=replace(objects_cfg.detector, rate_hz=5.0))
    det = SlowDetector(delay_s=0.15)
    pipe, _ = make(cfg, det)
    pipe.start()
    try:
        worst = 0.0
        t_end = time.monotonic() + 1.6
        i = 0
        while time.monotonic() < t_end:  # «главный поток» 30 Гц
            t0 = time.perf_counter()
            pipe.submit(frame(i), FACE)
            worst = max(worst, time.perf_counter() - t0)
            i += 1
            time.sleep(1 / 30)
    finally:
        pipe.stop()
    assert worst < 0.005, f"submit blocked for {worst * 1000:.1f} ms"
    assert 5 <= pipe.runs <= 10, pipe.runs  # ≤ rate_hz·1.6 с + 1
    assert det.thread_names == {"objects"}
    assert pipe.skipped > 0
    # детектор брал свежие кадры, а не каждый подряд
    assert len(det.calls) < i / 2
    snap = pipe.latest()
    assert snap is not None and [o.label for o in snap.objects] == ["ball"]


def test_detector_error_does_not_kill_thread(objects_cfg: ObjectsConfig) -> None:
    cfg = replace(objects_cfg, detector=replace(objects_cfg.detector, rate_hz=50.0))
    det = SlowDetector(delay_s=0.0, fail_on={1})
    pipe, _ = make(cfg, det)
    pipe.start()
    try:
        t_end = time.monotonic() + 1.6  # пауза после ошибки — 1 с
        i = 0
        while time.monotonic() < t_end:
            pipe.submit(frame(i), None)
            i += 1
            time.sleep(0.01)
    finally:
        pipe.stop()
    assert pipe.errors == 1
    assert pipe.runs >= 2


def test_stop_without_frames_returns_quickly(objects_cfg: ObjectsConfig) -> None:
    pipe, _ = make(objects_cfg, SlowDetector())
    pipe.start()
    t0 = time.monotonic()
    pipe.stop()
    assert time.monotonic() - t0 < 1.0
    assert pipe.latest() is None
