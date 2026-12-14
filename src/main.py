"""Точка входа Gazer.

    python -m src.main                          # источник из config.yaml (по умолчанию вебкамера)
    python -m src.main --source 1               # вебкамера с индексом 1
    python -m src.main --source video.mp4       # файл
    python -m src.main --source rtsp://host/x   # поток
    python -m src.main --no-display             # без окна (проверки); выход по Ctrl+C или концу файла

Этап 1 — каркас: источник → FPS → оверлей → окно. Этап 2 — лицо (MediaPipe) в `run()`.
Этап 3 — поза головы и точка E после лица. Этапы 4–8 добавляют обработку туда же.
`cv2.imshow` / `cv2.waitKey` — только здесь, в главном потоке (требование macOS).
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.config import AppConfig, ConfigError, intrinsics_for, load_config, resolve_source
from src.contracts import CameraIntrinsics, FaceLandmarkDetector, FaceLandmarks, HeadPose, HeadPoseEstimator
from src.face_landmarks import MediaPipeFaceDetector
from src.geometry import angle_between_deg, head_angles_deg
from src.head_pose import PnPHeadPoseEstimator
from src.overlay import HudInfo, Overlay
from src.timing import FpsMeter
from src.video_source import OpenCVVideoSource

log = logging.getLogger("gazer")

WINDOW_NAME = "Gazer"
_READ_TIMEOUT_S = 0.05
_STATUS_LOG_EVERY_S = 5.0
_KEY_QUIT = {ord("q"), ord("Q"), 27}  # q / Esc
_FACE_MS_KEEP = 18_000  # p95 времени process — по последним ~10 мин при 30 FPS
_EMA_ALPHA = 0.1  # сглаживание времени process для HUD


@dataclass(slots=True)
class RunStats:
    frames: int = 0
    elapsed_s: float = 0.0
    face_found: int = 0
    face_ms_total: float = 0.0
    face_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    pose_found: int = 0
    pose_ms_total: float = 0.0
    pose_z: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    face_cam_deg: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))

    @property
    def avg_fps(self) -> float:
        return self.frames / self.elapsed_s if self.elapsed_s > 0 else 0.0

    def add_face(self, ms: float, found: bool) -> None:
        self.face_ms_total += ms
        self.face_ms.append(ms)
        self.face_found += int(found)

    @property
    def face_ms_avg(self) -> float:
        return self.face_ms_total / self.frames if self.frames else 0.0

    @property
    def face_ms_p95(self) -> float:
        return float(np.percentile(self.face_ms, 95)) if self.face_ms else 0.0

    @property
    def face_ratio(self) -> float:
        return self.face_found / self.frames if self.frames else 0.0

    def add_pose(self, ms: float, pose: HeadPose | None) -> None:
        self.pose_ms_total += ms
        if pose is not None:
            self.pose_found += 1
            self.pose_z.append(float(pose.eye_center[2]))
            self.face_cam_deg.append(face_to_camera_deg(pose))

    @property
    def pose_ms_avg(self) -> float:
        return self.pose_ms_total / self.face_found if self.face_found else 0.0


def face_to_camera_deg(pose: HeadPose) -> float:
    """Угол между направлением лица и направлением на камеру (−E). Смотрит в камеру → ~0."""
    return angle_between_deg(pose.forward, -pose.eye_center)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.main", description="Gazer: real-time gaze target detection"
    )
    p.add_argument("--source", help="webcam index, video file path or stream URL (overrides config source)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml (default: %(default)s)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def run(
    cfg: AppConfig,
    source: OpenCVVideoSource,
    face_detector: FaceLandmarkDetector,
    head_pose: HeadPoseEstimator,
    *,
    display: bool,
) -> RunStats:
    """Главный цикл. Возвращает статистику; источник должен быть запущен."""
    overlay = Overlay(cfg.output)
    fps_meter = FpsMeter()
    stats = RunStats()
    fallback_size = (cfg.source.width, cfg.source.height)
    cam: CameraIntrinsics | None = None
    window_shown = False
    face_ms_ema: float | None = None
    last_pose: HeadPose | None = None
    t_start = time.monotonic()
    next_status_log = t_start + _STATUS_LOG_EVERY_S

    try:
        while True:
            frame = source.read_latest(timeout=_READ_TIMEOUT_S)
            now = time.monotonic()
            canvas = None
            if frame is not None:
                stats.frames += 1
                fps_meter.tick(now)
                h, w = frame.image.shape[:2]
                fallback_size = (w, h)
                if cam is None or (cam.width, cam.height) != (w, h):
                    cam = intrinsics_for(cfg.camera, w, h)
                    log.info(
                        "camera intrinsics for %dx%d: fx=%.1f fy=%.1f cx=%.1f cy=%.1f (%s)",
                        w,
                        h,
                        cam.fx,
                        cam.fy,
                        cam.cx,
                        cam.cy,
                        "calibration" if cfg.camera.intrinsics is not None else "hfov",
                    )
                # Этап 2: лицо. Этапы 3–8 (поза → взгляд → решение) встраиваются после него.
                t0 = time.perf_counter()
                face = face_detector.process(frame)
                face_ms = (time.perf_counter() - t0) * 1000.0
                stats.add_face(face_ms, face is not None)
                face_ms_ema = (
                    face_ms if face_ms_ema is None else face_ms_ema + _EMA_ALPHA * (face_ms - face_ms_ema)
                )
                # Этап 3: поза головы и точка E.
                pose: HeadPose | None = None
                if face is not None:
                    t0 = time.perf_counter()
                    pose = head_pose.estimate(face, cam)
                    stats.add_pose((time.perf_counter() - t0) * 1000.0, pose)
                last_pose = pose
                if display:
                    lines = (*_face_lines(face, face_ms_ema, face_detector), *_pose_lines(pose, head_pose))
                    hud = _hud(source, fps_meter, now, lines)
                    canvas = overlay.render(frame.image, hud, face=face, pose=pose, cam=cam)
            elif source.finished:
                log.info("source finished")
                break
            elif display and not source.is_connected:
                canvas = overlay.render(None, _hud(source, fps_meter, now), fallback_size)

            if display:
                if canvas is not None:
                    cv2.imshow(WINDOW_NAME, canvas)
                    window_shown = True
                key = cv2.waitKey(1) & 0xFF
                if key in _KEY_QUIT:
                    log.info("quit by key")
                    break
                if window_shown and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    log.info("window closed")
                    break
            elif now >= next_status_log:
                next_status_log = now + _STATUS_LOG_EVERY_S
                log.info(
                    "status: %s, fps=%.1f, frames=%d, face=%.0f%%, face process=%.1f ms | %s",
                    "connected" if source.is_connected else "RECONNECTING",
                    fps_meter.fps(now),
                    stats.frames,
                    100.0 * stats.face_ratio,
                    face_ms_ema or 0.0,
                    " | ".join(_pose_lines(last_pose, head_pose)),
                )
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        stats.elapsed_s = time.monotonic() - t_start
        if display:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
    return stats


def _hud(source: OpenCVVideoSource, fps_meter: FpsMeter, now: float, extra: tuple[str, ...] = ()) -> HudInfo:
    return HudInfo(
        fps=fps_meter.fps(now),
        connected=source.is_connected,
        source_id=source.source_id,
        frame_size=source.frame_size,
        extra_lines=extra,
    )


def _face_lines(
    face: FaceLandmarks | None, face_ms: float | None, detector: FaceLandmarkDetector | None = None
) -> tuple[str, ...]:
    ms = f"{face_ms:5.1f} ms" if face_ms is not None else "-"
    roi = getattr(detector, "roi", None)
    roi_s = f"  roi {roi[2]}x{roi[3]}+{roi[0]}+{roi[1]}" if roi is not None else ""
    if face is None:
        return (f"NO FACE   {ms}{roi_s}",)
    blink = "  BLINK" if face.is_blink else ""
    return (f"FACE ok   {ms}{roi_s}", f"blink L {face.blink_left:.2f} R {face.blink_right:.2f}{blink}")


def _pose_lines(pose: HeadPose | None, estimator: HeadPoseEstimator | None = None) -> tuple[str, ...]:
    if pose is None:
        return ("POSE -",)
    yaw, pitch, roll = head_angles_deg(pose.R)
    dbg = getattr(estimator, "last_debug", None)
    parts = ""
    if dbg is not None:

        def z(v: float | None) -> str:
            return f"{v:.2f}" if v is not None else "-"

        parts = f"  (iris {z(dbg.z_iris)} ipd {z(dbg.z_ipd)} pnp {z(dbg.z_pnp)})"
    E = pose.eye_center
    return (
        f"Z {E[2]:.2f} m {pose.depth_source}{parts}",
        f"E ({E[0]:+.2f}, {E[1]:+.2f}, {E[2]:.2f})  face->cam {face_to_camera_deg(pose):4.1f} deg",
        f"head yaw {yaw:+5.1f} pitch {pitch:+5.1f} roll {roll:+5.1f}",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config)
        src_cfg = resolve_source(cfg.source, args.source)
    except ConfigError as e:
        log.error("config error: %s", e)
        return 2

    try:
        face_detector = MediaPipeFaceDetector(cfg.face)
    except (OSError, RuntimeError, ValueError) as e:
        log.error("face detector: %s", e)
        return 2

    head_pose = PnPHeadPoseEstimator(cfg.face, cfg.head_pose)
    source = OpenCVVideoSource(src_cfg)
    log.info("source: %s (type=%s)", source.source_id, src_cfg.type)
    source.start()
    try:
        stats = run(cfg, source, face_detector, head_pose, display=not args.no_display)
    finally:
        source.stop()
        face_detector.close()
    log.info(
        "done: frames=%d, elapsed=%.1fs, avg fps=%.1f, reconnects=%d, failed opens=%d, dropped=%d",
        stats.frames,
        stats.elapsed_s,
        stats.avg_fps,
        source.reconnects,
        source.failed_attempts,
        source.dropped,
    )
    log.info(
        "face: found %d/%d frames (%.0f%%), process avg=%.1f ms p95=%.1f ms (capacity ~%.0f FPS)",
        stats.face_found,
        stats.frames,
        100.0 * stats.face_ratio,
        stats.face_ms_avg,
        stats.face_ms_p95,
        1000.0 / stats.face_ms_avg if stats.face_ms_avg > 0 else 0.0,
    )
    if stats.pose_z:
        z = np.array(stats.pose_z)
        ang = np.array(stats.face_cam_deg)
        log.info(
            "pose: found %d/%d faces, estimate avg=%.2f ms; Z median=%.3f m (p5=%.3f p95=%.3f); "
            "face->cam median=%.1f deg",
            stats.pose_found,
            stats.face_found,
            stats.pose_ms_avg,
            float(np.median(z)),
            float(np.percentile(z, 5)),
            float(np.percentile(z, 95)),
            float(np.median(ang)),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
