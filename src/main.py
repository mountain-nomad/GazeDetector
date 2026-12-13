"""Точка входа Gazer.

    python -m src.main                          # источник из config.yaml (по умолчанию вебкамера)
    python -m src.main --source 1               # вебкамера с индексом 1
    python -m src.main --source video.mp4       # файл
    python -m src.main --source rtsp://host/x   # поток
    python -m src.main --no-display             # без окна (проверки); выход по Ctrl+C или концу файла

Этап 1 — каркас: источник → FPS → оверлей → окно. Этапы 2–8 добавляют обработку в `run()`.
`cv2.imshow` / `cv2.waitKey` — только здесь, в главном потоке (требование macOS).
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import cv2

from src.config import AppConfig, ConfigError, intrinsics_for, load_config, resolve_source
from src.contracts import CameraIntrinsics
from src.overlay import HudInfo, Overlay
from src.timing import FpsMeter
from src.video_source import OpenCVVideoSource

log = logging.getLogger("gazer")

WINDOW_NAME = "Gazer"
_READ_TIMEOUT_S = 0.05
_STATUS_LOG_EVERY_S = 5.0
_KEY_QUIT = {ord("q"), ord("Q"), 27}  # q / Esc


@dataclass(slots=True)
class RunStats:
    frames: int = 0
    elapsed_s: float = 0.0

    @property
    def avg_fps(self) -> float:
        return self.frames / self.elapsed_s if self.elapsed_s > 0 else 0.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.main", description="Gazer: real-time gaze target detection"
    )
    p.add_argument("--source", help="webcam index, video file path or stream URL (overrides config source)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml (default: %(default)s)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def run(cfg: AppConfig, source: OpenCVVideoSource, *, display: bool) -> RunStats:
    """Главный цикл. Возвращает статистику; источник должен быть запущен."""
    overlay = Overlay(cfg.output)
    fps_meter = FpsMeter()
    stats = RunStats()
    fallback_size = (cfg.source.width, cfg.source.height)
    cam: CameraIntrinsics | None = None
    window_shown = False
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
                # Этапы 2–8: обработка кадра (лицо → поза → взгляд → решение) встраивается здесь.
                if display:
                    canvas = overlay.render(frame.image, _hud(source, fps_meter, now))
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
                    "status: %s, fps=%.1f, frames=%d",
                    "connected" if source.is_connected else "RECONNECTING",
                    fps_meter.fps(now),
                    stats.frames,
                )
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        stats.elapsed_s = time.monotonic() - t_start
        if display:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
    return stats


def _hud(source: OpenCVVideoSource, fps_meter: FpsMeter, now: float) -> HudInfo:
    return HudInfo(
        fps=fps_meter.fps(now),
        connected=source.is_connected,
        source_id=source.source_id,
        frame_size=source.frame_size,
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

    source = OpenCVVideoSource(src_cfg)
    log.info("source: %s (type=%s)", source.source_id, src_cfg.type)
    source.start()
    try:
        stats = run(cfg, source, display=not args.no_display)
    finally:
        source.stop()
    log.info(
        "done: frames=%d, elapsed=%.1fs, avg fps=%.1f, reconnects=%d, failed opens=%d, dropped=%d",
        stats.frames,
        stats.elapsed_s,
        stats.avg_fps,
        source.reconnects,
        source.failed_attempts,
        source.dropped,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
