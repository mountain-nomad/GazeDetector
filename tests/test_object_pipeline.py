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
from src.contracts import BBox, CameraIntrinsics, Detection, Frame, HeadPose, TrackedObject
from src.depth_estimator import MonoDepthEstimator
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


# --------------------------------------------------------------------------- этап 6: глубина в конвейере


class RecordingDepth:
    """Обёртка над MonoDepthEstimator: запоминает, что пришло в estimate (поток, cam, поза)."""

    def __init__(self, inner: MonoDepthEstimator) -> None:
        self.inner = inner
        self.calls: list[tuple[int, CameraIntrinsics, HeadPose | None, str]] = []

    def estimate(
        self,
        frame: Frame,
        objects: Sequence[TrackedObject],
        cam: CameraIntrinsics,
        face_anchor: HeadPose | None,
    ) -> list[TrackedObject]:
        self.calls.append((frame.idx, cam, face_anchor, threading.current_thread().name))
        return self.inner.estimate(frame, objects, cam, face_anchor)


def make_with_depth(cfg: ObjectsConfig, det: SlowDetector) -> tuple[ObjectPipeline, RecordingDepth]:
    full = load_config(REPO_CONFIG)
    depth = RecordingDepth(MonoDepthEstimator(replace(full.depth, method="size_prior"), cfg.prompts))
    tracker = ByteTracker(cfg.tracker, high_conf=cfg.detector.conf)
    return ObjectPipeline(det, tracker, cfg, depth=depth), depth


CAM = CameraIntrinsics(fx=900.0, fy=900.0, cx=640.0, cy=360.0, width=1280, height=720)
POSE = HeadPose(
    frame_idx=0,
    ts=0.0,
    R=np.diag([1.0, -1.0, -1.0]),
    t=np.array([0.0, 0.0, 0.6]),
    eye_center=np.array([0.0, 0.0, 0.6]),
    forward=np.array([0.0, 0.0, -1.0]),
    depth_source="fused",
)


def test_run_once_fills_3d_for_all_objects(objects_cfg: ObjectsConfig) -> None:
    pipe, depth = make_with_depth(objects_cfg, SlowDetector(delay_s=0.0))
    pipe.run_once(frame(0), FACE, cam=CAM, face_anchor=POSE)
    snap = pipe.run_once(frame(1), FACE, cam=CAM, face_anchor=POSE)
    assert snap.objects
    for o in snap.objects:
        assert o.center_3d is not None and o.center_3d.shape == (3,) and o.center_3d[2] > 0
        assert o.radius_m is not None and o.radius_m > 0
        assert o.depth_source == "size_prior"
    ball = snap.objects[0]  # бокс 60 px, мяч 0.20 м → Z = 900·0.2/60 = 3.0 м
    assert ball.center_3d is not None and ball.center_3d[2] == pytest.approx(3.0, rel=0.01)
    assert depth.calls[-1][2] is POSE and depth.calls[-1][1] is CAM
    avg, p95 = pipe.depth_ms_stats()
    assert p95 >= avg >= 0.0 and len(pipe.depth_ms) == 2


def test_without_cam_depth_is_skipped(objects_cfg: ObjectsConfig) -> None:
    pipe, depth = make_with_depth(objects_cfg, SlowDetector(delay_s=0.0))
    pipe.run_once(frame(0), FACE)
    snap = pipe.run_once(frame(1), FACE)
    assert not depth.calls
    assert all(o.center_3d is None for o in snap.objects)


def test_thread_passes_pose_of_the_same_frame(objects_cfg: ObjectsConfig) -> None:
    cfg = replace(objects_cfg, detector=replace(objects_cfg.detector, rate_hz=20.0))
    pipe, depth = make_with_depth(cfg, SlowDetector(delay_s=0.0))
    poses: dict[int, HeadPose] = {}
    pipe.start()
    try:
        t_end = time.monotonic() + 0.6
        i = 0
        while time.monotonic() < t_end:
            poses[i] = replace(POSE, frame_idx=i)
            pipe.submit(frame(i), FACE, cam=CAM, face_anchor=poses[i])
            i += 1
            time.sleep(1 / 30)
    finally:
        pipe.stop()
    assert depth.calls
    for idx, cam, pose, thread in depth.calls:
        assert thread == "objects" and cam is CAM
        assert pose is poses[idx]  # поза того же кадра, что и картинка
    snap = pipe.latest()
    assert snap is not None and all(o.center_3d is not None for o in snap.objects)


# ---------------------------------------------------------------- этап 8: синхронный режим (--offline)


def test_synchronous_mode_runs_on_media_time_grid(objects_cfg: ObjectsConfig) -> None:
    """Без потока и wall-clock: шаг на первом кадре каждой ячейки floor(ts · rate_hz), в вызывающем потоке."""
    det = SlowDetector(delay_s=0.0)
    pipe, depth = make_with_depth(objects_cfg, det)
    pipe = ObjectPipeline(det, pipe.tracker, objects_cfg, depth=depth, synchronous=True)
    pipe.start()
    assert pipe.synchronous and pipe._thread is None
    rate = objects_cfg.detector.rate_hz
    for i in range(60):  # 2 с по 30 Гц, медиа-время с 0
        f = Frame(image=_IMG, ts=i / 30.0, wall_ts=i / 30.0, idx=i, source_id="file")
        pipe.submit(f, FACE, cam=CAM, face_anchor=POSE)
        snap = pipe.latest()
        assert snap is not None and snap.ts <= f.ts  # снапшот готов сразу, не из будущего
    expected = sorted({min(i for i in range(60) if int(i / 30.0 * rate) == c) for c in range(int(2 * rate))})
    assert det.calls == expected
    assert len(det.calls) == int(2 * rate)
    assert det.thread_names == {threading.current_thread().name}
    assert {c[3] for c in depth.calls} == {threading.current_thread().name}
    pipe.stop()


def test_synchronous_mode_survives_detector_error(objects_cfg: ObjectsConfig) -> None:
    det = SlowDetector(delay_s=0.0, fail_on={1})
    pipe = ObjectPipeline(
        det,
        ByteTracker(objects_cfg.tracker, high_conf=objects_cfg.detector.conf),
        objects_cfg,
        synchronous=True,
    )
    for i in range(12):
        pipe.submit(Frame(image=_IMG, ts=i / 10.0, wall_ts=i / 10.0, idx=i, source_id="file"), FACE)
    assert pipe.errors == 1 and pipe.runs == len(det.calls) - 1
