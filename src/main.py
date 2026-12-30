"""Точка входа Gazer.

    python -m src.main                          # источник из config.yaml (по умолчанию вебкамера)
    python -m src.main --source 1               # вебкамера с индексом 1
    python -m src.main --source video.mp4       # файл
    python -m src.main --source rtsp://host/x   # поток
    python -m src.main --no-display             # без окна (проверки); выход по Ctrl+C или концу файла
    python -m src.main --no-objects             # без детектора объектов (замер FPS лица без него)
    python -m src.main --source rec.mp4 --offline --no-display --csv logs/rec.csv
                                                # оффлайн (evaluate): каждый кадр, объекты синхронно
Клавиши окна: q / Esc — выход, h — подробный HUD.

Этап 1 — каркас: источник → FPS → оверлей → окно. Этап 2 — лицо (MediaPipe) в `run()`.
Этап 3 — поза головы и точка E после лица. Этап 4 — взгляд G после позы. Этап 5 — объекты в своём потоке
(`ObjectPipeline`): главный цикл отдаёт ему кадр с боксом лица и читает последний снапшот, не ожидая
детектор. Этап 6 — глубина объектов в том же потоке; кадр отдаётся после позы головы, поза этого кадра —
якорь масштаба. Этап 7 — решение по кадру (`GazeDecisionEngine`), секундное окно
(`MajorityWindowAggregator`), лог CSV, строка в консоли раз в секунду и события смены цели
(`EventDispatcher`).
Этап 8 — сборка в реальном времени: задержка `now − Frame.ts` в момент решения (live) и возраст снапшота
объектов, итог `realtime:` при выходе; при обрыве live-источника секундное окно закрывается по таймеру
(`FrameGapMonitor`), сторож зависшего источника — в `OpenCVVideoSource`; векторы C/V и выбранная цель на
оверлее; компактный HUD (`h` — подробный); `--offline` — детерминированный прогон файла (объекты синхронно
по сетке медиа-времени, `ObjectPipeline(synchronous=True)`).

Потоки: захват (`OpenCVVideoSource`) · главный: лицо → поза → взгляд → решение → оверлей · объекты
(`ObjectPipeline`): детектор → трекер → глубина. Главный поток объекты не ждёт.
`cv2.imshow` / `cv2.waitKey` — только здесь, в главном потоке (требование macOS).
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import cv2
import numpy as np

from src.config import AppConfig, ConfigError, intrinsics_for, load_config, resolve_source
from src.contracts import (
    CameraIntrinsics,
    DepthEstimator,
    EventSink,
    FaceLandmarkDetector,
    FaceLandmarks,
    FrameDecision,
    GazeEstimator,
    GazeObs,
    HeadPose,
    HeadPoseEstimator,
    ObjectsSnapshot,
    SecondResult,
    TargetChangeEvent,
    TrackedObject,
    Vec3,
    VideoSource,
)
from src.decision_engine import (
    DecisionDebug,
    GazeDecisionEngine,
    MajorityWindowAggregator,
    TargetDebug,
    snapshot_is_fresh,
)
from src.events import CallbackSink, ConsoleSink, CsvLogSink, EventDispatcher, format_time
from src.gaze_estimator import (
    GazeCalibration,
    GeometricGazeEstimator,
    load_gaze_calibration,
    signed_gaze_error_deg,
)
from src.geometry import angle_between_deg, head_angles_deg
from src.head_pose import PnPHeadPoseEstimator
from src.object_pipeline import ObjectPipeline
from src.object_tracker import ByteTracker
from src.overlay import DecisionVis, HudInfo, Overlay
from src.timing import FpsMeter, FrameGapMonitor
from src.video_source import OpenCVVideoSource

log = logging.getLogger("gazer")

WINDOW_NAME = "Gazer"
_READ_TIMEOUT_S = 0.05
_STATUS_LOG_EVERY_S = 5.0
_KEY_QUIT = {ord("q"), ord("Q"), 27}  # q / Esc
_KEY_HUD = {ord("h"), ord("H")}  # подробный HUD вкл/выкл
_FACE_MS_KEEP = 18_000  # p95 времени process — по последним ~10 мин при 30 FPS
_EMA_ALPHA = 0.1  # сглаживание времени process и задержки для HUD


class RunSource(VideoSource, Protocol):
    """Что главный цикл берёт у источника: протокол `VideoSource` + подписи для HUD (`OpenCVVideoSource`)."""

    frame_size: tuple[int, int] | None

    @property
    def source_id(self) -> str: ...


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
    gaze_n: int = 0
    gaze_ms_total: float = 0.0
    gaze_blinks: int = 0
    gaze_cam_deg: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    """angle(G, −C) по кадрам без моргания."""
    gaze_err_yaw: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    """Ошибка на робота по yaw со знаком (> 0 — G правее робота по плечу человека), кадры без моргания."""
    gaze_err_pitch: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    """Ошибка на робота по pitch со знаком (> 0 — G ниже робота), кадры без моргания."""
    latency_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    """Этап 8: задержка захват → решение `now − Frame.ts`, мс (только live)."""
    snap_age_s: deque[float] = field(default_factory=lambda: deque(maxlen=_FACE_MS_KEEP))
    """Этап 8: возраст снапшота объектов `frame.ts − snapshot.ts` в момент решения, сек."""
    frames_by_second: Counter[int] = field(default_factory=Counter)
    """Этап 8: кадров главного цикла по секундам от старта — FPS лица по секундам."""
    source_losses: int = 0
    """Этап 8: разрывов live-источника дольше секундного окна."""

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

    def add_gaze(self, ms: float, gaze: GazeObs, robot: Vec3) -> None:
        self.gaze_n += 1
        self.gaze_ms_total += ms
        if gaze.is_blink:
            self.gaze_blinks += 1
        else:
            self.gaze_cam_deg.append(gaze_to_robot_deg(gaze, robot))
            err_yaw, err_pitch = gaze_error_to_robot_deg(gaze, robot)
            self.gaze_err_yaw.append(err_yaw)
            self.gaze_err_pitch.append(err_pitch)

    @property
    def gaze_ms_avg(self) -> float:
        return self.gaze_ms_total / self.gaze_n if self.gaze_n else 0.0

    def per_second_fps(self) -> np.ndarray:
        """Кадров за каждую секунду работы (без первой и последней — они неполные; секунды без кадров нет)."""
        keys = sorted(self.frames_by_second)
        if len(keys) > 2:
            keys = keys[1:-1]
        return np.array([self.frames_by_second[k] for k in keys], dtype=np.float64)


def face_to_camera_deg(pose: HeadPose) -> float:
    """Угол между направлением лица и направлением на камеру (−E). Смотрит в камеру → ~0."""
    return angle_between_deg(pose.forward, -pose.eye_center)


def gaze_to_robot_deg(gaze: GazeObs, robot: Vec3) -> float:
    """angle(G, −C), C = E − T_robot: смотрит на робота (камеру при offset 0) → ~0."""
    return angle_between_deg(gaze.G, robot - gaze.E)


def gaze_error_to_robot_deg(gaze: GazeObs, robot: Vec3) -> tuple[float, float]:
    """Ошибка (yaw, pitch) G относительно −C со знаком: yaw > 0 — к правому плечу, pitch > 0 — ниже."""
    return signed_gaze_error_deg(gaze.G, robot - gaze.E)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.main", description="Gazer: real-time gaze target detection"
    )
    p.add_argument("--source", help="webcam index, video file path or stream URL (overrides config source)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml (default: %(default)s)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    p.add_argument("--no-objects", action="store_true", help="disable object detection (face FPS baseline)")
    p.add_argument(
        "--offline",
        action="store_true",
        help="video file only: process every frame deterministically, objects synchronously (evaluate)",
    )
    p.add_argument("--csv", help="per-second decision log path (overrides output.log_path)")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def run(
    cfg: AppConfig,
    source: RunSource,
    face_detector: FaceLandmarkDetector,
    head_pose: HeadPoseEstimator,
    gaze_estimator: GazeEstimator,
    *,
    display: bool,
    objects: ObjectPipeline | None = None,
    events: EventDispatcher | None = None,
    relative_time: bool = False,
    live: bool = True,
) -> RunStats:
    """Главный цикл. Возвращает статистику; источник должен быть запущен.

    `events` — куда отдавать секундные результаты (лог, консоль, callback); None — решение только в HUD.
    `relative_time` — время в HUD как у файла (`HH:MM:SS` от начала), иначе местное.
    `live` — live-источник (вебкамера/URL): задержка `now − Frame.ts` и закрытие секундного окна по таймеру
    при обрыве. У файла `Frame.ts` — медиа-время: задержки нет, таймера нет (прогон детерминирован).
    """
    overlay = Overlay(cfg.output)
    engine = GazeDecisionEngine(cfg.robot, cfg.decision, cfg.objects.stale_after_s)
    aggregator = MajorityWindowAggregator(cfg.decision)
    events = events if events is not None else EventDispatcher(())
    last_decision: FrameDecision | None = None
    fps_meter = FpsMeter()
    stats = RunStats()
    gap = FrameGapMonitor(cfg.decision.window_s) if live else None
    fallback_size = (cfg.source.width, cfg.source.height)
    cam: CameraIntrinsics | None = None
    window_shown = False
    verbose_hud = False
    face_ms_ema: float | None = None
    latency_ms_ema: float | None = None
    snap_age: float | None = None
    last_pose: HeadPose | None = None
    last_gaze: GazeObs | None = None
    robot = np.array(cfg.robot.offset_m, dtype=np.float64)
    t_start = time.monotonic()
    next_status_log = t_start + _STATUS_LOG_EVERY_S

    try:
        while True:
            frame = source.read_latest(timeout=_READ_TIMEOUT_S)
            now = time.monotonic()
            canvas = None
            if frame is not None:
                if gap is not None:
                    gap_s = gap.on_frame(now)
                    if gap_s is not None:
                        log.info("source restored after %.1f s without frames", gap_s)
                stats.frames += 1
                stats.frames_by_second[int(now - t_start)] += 1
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
                face_ms_ema = _ema(face_ms_ema, face_ms)
                # Этап 3: поза головы и точка E.
                pose: HeadPose | None = None
                if face is not None:
                    t0 = time.perf_counter()
                    pose = head_pose.estimate(face, cam)
                    stats.add_pose((time.perf_counter() - t0) * 1000.0, pose)
                last_pose = pose
                # Этапы 5–6: кадр, бокс лица, intrinsics и поза этого кадра (якорь масштаба глубины) — потоку
                # объектов (не блокирует); снапшот — последний готовый.
                if objects is not None:
                    objects.submit(
                        frame, face.bbox_px if face is not None else None, cam=cam, face_anchor=pose
                    )
                # Этап 4: взгляд G (intrinsics кадра передаются явно — протокол их не содержит).
                gaze: GazeObs | None = None
                if face is not None and pose is not None:
                    t0 = time.perf_counter()
                    gaze = gaze_estimator.estimate(face, pose, cam=cam)
                    stats.add_gaze((time.perf_counter() - t0) * 1000.0, gaze, robot)
                last_gaze = gaze
                # Этап 7: цель кадра → секундное окно → лог/события (окно закрывает первый кадр следующего).
                snap = objects.latest() if objects is not None else None
                decision = engine.decide(frame, gaze, snap)
                last_decision = decision
                result = aggregator.push(decision, fps_meter.fps(now))
                if result is not None:
                    events.publish(result)
                # Этап 8: задержка в момент решения — от захвата кадра (live) — и возраст снапшота объектов
                # (вторая составляющая: решение видит объекты кадра детектора).
                if live:
                    latency_ms = (time.monotonic() - frame.ts) * 1000.0
                    stats.latency_ms.append(latency_ms)
                    latency_ms_ema = _ema(latency_ms_ema, latency_ms)
                snap_age = frame.ts - snap.ts if snap is not None else None
                if snap_age is not None:
                    stats.snap_age_s.append(snap_age)
                if display:
                    stale = snap is not None and not snapshot_is_fresh(
                        snap, frame.ts, cfg.objects.stale_after_s
                    )
                    lines = (
                        _realtime_line(objects, now, latency_ms_ema, snap_age, live),
                        *_decision_lines(
                            decision,
                            engine.last_debug,
                            events.last_result,
                            relative_time,
                            detailed=verbose_hud,
                        ),
                    )
                    if verbose_hud:
                        lines = (
                            *lines,
                            *_face_lines(face, face_ms_ema, face_detector),
                            *_pose_lines(pose, head_pose),
                            *_gaze_lines(gaze, robot, gaze_estimator),
                            *_object_lines(objects, snap, frame.ts, now),
                            _source_line(source),
                        )
                    lines = (*lines, "h: less" if verbose_hud else "h: details")
                    hud = _hud(source, fps_meter, now, lines, events.last_result)
                    dbg = getattr(gaze_estimator, "last_debug", None) if gaze is not None else None
                    eye_rays = tuple((e.iris_3d, e.dir_cam) for e in dbg.eyes) if dbg is not None else ()
                    canvas = overlay.render(
                        frame.image,
                        hud,
                        face=face,
                        pose=pose,
                        cam=cam,
                        gaze=gaze,
                        eye_rays=eye_rays,
                        objects=snap.objects if snap is not None else (),
                        objects_stale=stale,
                        decision=_decision_vis(decision, engine.last_debug, robot),
                    )
            elif source.finished:
                log.info("source finished")
                break
            else:
                # Этап 8: кадров нет дольше окна (обрыв/зависание live-источника) — закрыть секунду сейчас, не
                # ждать первого кадра следующей. Пока кадров нет, строк в лог нет: это не NO_FACE.
                if gap is not None and gap.poll(now):
                    stats.source_losses += 1
                    result = aggregator.flush()
                    log.warning(
                        "source lost: no frames for %.1f s (%s)%s",
                        gap.silence_s(now),
                        "connected" if source.is_connected else "disconnected",
                        "; second window closed" if result is not None else "",
                    )
                    if result is not None:
                        events.publish(result)
                if display and not source.is_connected:
                    canvas = overlay.render(None, _hud(source, fps_meter, now), fallback_size)

            if display:
                if canvas is not None:
                    cv2.imshow(WINDOW_NAME, canvas)
                    window_shown = True
                key = cv2.waitKey(1) & 0xFF
                if key in _KEY_QUIT:
                    log.info("quit by key")
                    break
                if key in _KEY_HUD:
                    verbose_hud = not verbose_hud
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
                    " | ".join(
                        (
                            _realtime_line(objects, now, latency_ms_ema, snap_age, live),
                            *_decision_lines(
                                last_decision, engine.last_debug, events.last_result, relative_time
                            ),
                            *_pose_lines(last_pose, head_pose),
                            *_gaze_lines(last_gaze, robot),
                            *_object_lines(objects, objects.latest() if objects else None, None, now),
                        )
                    ),
                )
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        # Последняя (возможно неполная) секунда тоже в лог; по n_frames видно, что она короче.
        result = aggregator.flush()
        if result is not None:
            events.publish(result)
        stats.elapsed_s = time.monotonic() - t_start
        if display:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
    return stats


def _ema(prev: float | None, x: float) -> float:
    return x if prev is None else prev + _EMA_ALPHA * (x - prev)


def _hud(
    source: RunSource,
    fps_meter: FpsMeter,
    now: float,
    extra: tuple[str, ...] = (),
    last_second: SecondResult | None = None,
) -> HudInfo:
    """`last_second` — последний секундный результат: его цель крупно на оверлее (этап 7)."""
    return HudInfo(
        fps=fps_meter.fps(now),
        connected=source.is_connected,
        source_id=source.source_id,
        frame_size=source.frame_size,
        extra_lines=extra,
        target=last_second.target if last_second is not None else None,
    )


def _decision_lines(
    decision: FrameDecision | None,
    dbg: DecisionDebug | None,
    last_second: SecondResult | None,
    relative_time: bool,
    *,
    detailed: bool = True,
) -> tuple[str, ...]:
    """HUD решения: цель кадра (θ/порог), θ/порог всех целей (* — засчитана; при `detailed`), последний
    секундный результат.

    Только ASCII: шрифты Hershey в cv2.putText не рисуют «θ».
    """
    if decision is None:
        return ("TARGET -",)
    blink = "  BLINK (no vote)" if decision.state == "blink" else ""
    targets = dbg.targets if dbg is not None else ()
    chosen = _chosen_target(decision, dbg)
    theta = f"  theta {chosen.theta_deg:.1f}/{chosen.thr_deg:.1f}" if chosen is not None else ""
    lines = [f"TARGET {_chosen_key(decision)}{theta}{blink}"]
    if detailed and targets:
        parts = " ".join(f"{t.key} {t.theta_deg:.1f}/{t.thr_deg:.1f}{'*' if t.hit else ''}" for t in targets)
        stale_snap = dbg is not None and dbg.snapshot_age_s is not None and not dbg.objects_fresh
        stale = "  objs stale" if stale_snap else ""
        lines.append(f"theta/thr: {parts}{stale}")
    if last_second is not None:
        th = f" theta {last_second.theta_deg:.1f}" if last_second.theta_deg is not None else ""
        lines.append(
            f"SECOND {format_time(last_second.second, relative_time)} {last_second.target}"
            f" conf {last_second.confidence:.2f}{th}"
        )
    return tuple(lines)


def _chosen_key(decision: FrameDecision) -> str:
    """'BALL#3' для объекта, иначе имя цели (ROBOT / NONE / NO_FACE)."""
    return f"{decision.target}#{decision.track_id}" if decision.track_id is not None else decision.target


def _chosen_target(decision: FrameDecision, dbg: DecisionDebug | None) -> TargetDebug | None:
    """Выбранная цель кадра из `last_debug` (T, |V|, θ, порог); None для NONE / NO_FACE."""
    if decision.theta_deg is None or dbg is None:
        return None
    key = _chosen_key(decision)
    return next((t for t in dbg.targets if t.key == key), None)


def _decision_vis(decision: FrameDecision, dbg: DecisionDebug | None, robot: Vec3) -> DecisionVis:
    """Векторы решения для оверлея (этап 8): C — к роботу всегда, V — к выбранному объекту."""
    chosen = _chosen_target(decision, dbg)
    if chosen is None:
        return DecisionVis(robot_pos=robot)
    return DecisionVis(
        robot_pos=robot,
        chosen_pos=chosen.T,
        chosen_track_id=chosen.track_id,
        theta_deg=chosen.theta_deg,
        thr_deg=chosen.thr_deg,
    )


def _realtime_line(
    objects: ObjectPipeline | None, now: float, latency_ms: float | None, snap_age_s: float | None, live: bool
) -> str:
    """`OBJ 5.0 Hz  latency 23 ms  objs age 0.12 s`: частота объектов и две составляющие задержки решения."""
    obj = f"OBJ {objects.rate_hz(now):4.1f} Hz" if objects is not None else "OBJ off"
    if not live:
        lat = "latency n/a (file)"
    else:
        lat = f"latency {latency_ms:3.0f} ms" if latency_ms is not None else "latency -"
    age = f"  objs age {snap_age_s:.2f} s" if snap_age_s is not None else ""
    return f"{obj}  {lat}{age}"


def _source_line(source: RunSource) -> str:
    """Подробный HUD: переподключения, зависания (сторож), выброшенные кадры источника."""
    return "source: reconnects {}  stalls {}  dropped {}".format(
        getattr(source, "reconnects", 0), getattr(source, "stalls", 0), getattr(source, "dropped", 0)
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


def _gaze_lines(gaze: GazeObs | None, robot: Vec3, estimator: GazeEstimator | None = None) -> tuple[str, ...]:
    if gaze is None:
        return ("GAZE -",)
    blink = "  BLINK (held)" if gaze.is_blink else ""
    dbg = getattr(estimator, "last_debug", None)
    eyes = ""
    if dbg is not None and dbg.eyes:
        eyes = (
            "  ("
            + " ".join(f"{e.name[0].upper()} {e.yaw_deg:+.0f}/{e.pitch_deg:+.0f}" for e in dbg.eyes)
            + ")"
        )
    return (
        f"eye yaw {gaze.eye_yaw_deg:+5.1f} pitch {gaze.eye_pitch_deg:+5.1f}{eyes}",
        f"gaze->robot {gaze_to_robot_deg(gaze, robot):4.1f} deg  "
        "err yaw {:+5.1f} pitch {:+5.1f}  conf {:.2f}{}".format(
            *gaze_error_to_robot_deg(gaze, robot), gaze.confidence, blink
        ),
    )


def _object_lines(
    objects: ObjectPipeline | None, snap: ObjectsSnapshot | None, frame_ts: float | None, now: float
) -> tuple[str, ...]:
    """HUD/статус объектов: частота, время детектора, число объектов, возраст снапшота, устройство."""
    if objects is None:
        return ()
    device = getattr(objects.detector, "device", "?")
    head = f"OBJ {objects.rate_hz(now):4.1f} Hz  det {objects.last_detect_ms:5.1f} ms  dev {device}"
    depth = _depth_line(objects)
    if snap is None:
        return (f"{head}  (waiting)", *depth)
    age = f"  age {frame_ts - snap.ts:.2f} s" if frame_ts is not None else ""
    names = " ".join(f"{o.label}#{o.track_id}{_z_tag(o)}" for o in snap.objects)
    return (f"{head}  n={len(snap.objects)}{age}", *depth, f"objects: {names}" if names else "objects: -")


_SOURCE_TAG = {"size_prior": "s", "monocular": "m", "fused": "f"}


def _z_tag(o: TrackedObject) -> str:
    """` 0.82m(f)` — Z центра и источник (s: size prior, m: monocular, f: fused)."""
    if o.center_3d is None:
        return ""
    return f" {o.center_3d[2]:.2f}m({_SOURCE_TAG.get(o.depth_source or '', '?')})"


def _depth_line(objects: ObjectPipeline) -> tuple[str, ...]:
    """HUD глубины: время шага, метод, фит масштаба d = a/Z + b, якоря, по трекам Z size/mono."""
    depth = objects.depth
    if depth is None:
        return ()
    dbg = getattr(depth, "last_debug", None)
    method, device = getattr(depth, "method", "?"), getattr(depth, "device", "-")
    head = f"DEPTH {objects.last_depth_ms:5.1f} ms  {method}  dev {device}"
    if dbg is None:
        return (head,)
    fit = f"a={dbg.fit.a:.3g} b={dbg.fit.b:+.3g}" if dbg.fit is not None else "fit -"
    face = f"  face d={dbg.face_d:.3g} Z={dbg.face_z:.2f}" if dbg.face_d is not None and dbg.face_z else ""
    model = f"model {dbg.model_ms:.0f} ms  " if dbg.model_ran else ""

    def z(v: float | None) -> str:
        return f"{v:.2f}" if v is not None else "-"

    tracks = " ".join(f"#{t.track_id} s{z(t.z_size)}/m{z(t.z_mono)}" for t in dbg.tracks if t.fresh)
    return (
        f"{head}  {model}{fit} anchors={dbg.n_anchors}{face}",
        f"depth: {tracks}" if tracks else "depth: -",
    )


def _make_objects(cfg: AppConfig, *, synchronous: bool = False) -> ObjectPipeline:
    """Детектор (YOLO-World, ленивый импорт ultralytics) + ByteTrack + глубина (этап 6) + поток.

    `synchronous` — без потока, шаг по сетке медиа-времени в главном цикле (`--offline`, этап 8).
    """
    from src.object_detector import YoloWorldDetector

    detector = YoloWorldDetector(cfg.objects)
    tracker = ByteTracker(cfg.objects.tracker, high_conf=cfg.objects.detector.conf)
    return ObjectPipeline(detector, tracker, cfg.objects, depth=_make_depth(cfg), synchronous=synchronous)


def _make_depth(cfg: AppConfig) -> DepthEstimator:
    """Size prior всегда; Depth Anything V2 (ленивый импорт transformers) — если method != size_prior."""
    from src.depth_estimator import DepthAnythingModel, MonoDepthEstimator

    model = DepthAnythingModel(cfg.depth) if cfg.depth.method != "size_prior" else None
    return MonoDepthEstimator(cfg.depth, cfg.objects.prompts, model)


def _make_gaze_estimator(cfg: AppConfig) -> GeometricGazeEstimator:
    calibration = GazeCalibration.from_config(cfg.gaze)
    if cfg.gaze.calibration_file is not None:
        calibration = load_gaze_calibration(cfg.gaze.calibration_file, calibration)
    est = GeometricGazeEstimator(
        cfg.gaze, cfg.face, reset_after_s=cfg.head_pose.reset_after_s, calibration=calibration
    )
    log.info(
        "gaze: eyeball center offset (head frame) %s m from %s",
        tuple(round(v, 4) for v in est.eyeball_center_offset_m),
        "calibration file" if calibration.eyeball_center_offset_m is not None else "config",
    )
    return est


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config)
        src_cfg = resolve_source(cfg.source, args.source)
        if args.csv is not None:
            if not args.csv.strip():
                raise ConfigError("--csv: must not be empty")
            cfg = replace(cfg, output=replace(cfg.output, log_path=args.csv))
        if args.offline:
            if src_cfg.type != "file":
                raise ConfigError("--offline: needs a video file source (--source path.mp4)")
            src_cfg = replace(src_cfg, realtime_file_playback=False)
    except ConfigError as e:
        log.error("config error: %s", e)
        return 2

    try:
        # Ленивый импорт (как ultralytics): тесты главного цикла идут без mediapipe.
        from src.face_landmarks import MediaPipeFaceDetector

        face_detector = MediaPipeFaceDetector(cfg.face)
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.error("face detector: %s", e)
        return 2

    head_pose = PnPHeadPoseEstimator(cfg.face, cfg.head_pose)
    try:
        gaze_estimator = _make_gaze_estimator(cfg)
    except ValueError as e:
        log.error("gaze estimator: %s", e)
        face_detector.close()
        return 2
    objects: ObjectPipeline | None = None
    if not args.no_objects:
        try:
            objects = _make_objects(cfg, synchronous=args.offline)
        except Exception as e:  # ImportError (нет ultralytics), сбой загрузки модели и т.п.
            log.error(
                "object detector / depth: %s: %s (run with --no-objects to skip, or set depth.method: "
                "size_prior)",
                type(e).__name__,
                e,
            )
            face_detector.close()
            return 2
    live = src_cfg.type != "file"
    relative_time = not live
    if args.offline:
        log.info(
            "offline: every frame of the file, objects synchronously on a %.1f Hz media-time grid",
            cfg.objects.detector.rate_hz,
        )
    try:
        events = _make_events(cfg, relative_time=relative_time)
    except OSError as e:
        log.error("output log %s: %s", cfg.output.log_path, e)
        face_detector.close()
        return 2
    source = OpenCVVideoSource(src_cfg)
    log.info("source: %s (type=%s)", source.source_id, src_cfg.type)
    source.start()
    if objects is not None:
        objects.start()
    try:
        stats = run(
            cfg,
            source,
            face_detector,
            head_pose,
            gaze_estimator,
            display=not args.no_display,
            objects=objects,
            events=events,
            relative_time=relative_time,
            live=live,
        )
    finally:
        if objects is not None:
            objects.stop()
        source.stop()
        face_detector.close()
        events.close()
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
    if stats.gaze_n:
        g = np.array(stats.gaze_cam_deg) if stats.gaze_cam_deg else np.array([np.nan])
        ey = np.array(stats.gaze_err_yaw) if stats.gaze_err_yaw else np.array([np.nan])
        ep = np.array(stats.gaze_err_pitch) if stats.gaze_err_pitch else np.array([np.nan])
        log.info(
            "gaze: %d frames, estimate avg=%.2f ms, blink %.0f%%; gaze->robot median=%.1f deg "
            "(p25=%.1f p75=%.1f p95=%.1f); err yaw median=%+.1f (p25=%+.1f p75=%+.1f), "
            "err pitch median=%+.1f (p25=%+.1f p75=%+.1f) deg [yaw>0: right shoulder, pitch>0: below]",
            stats.gaze_n,
            stats.gaze_ms_avg,
            100.0 * stats.gaze_blinks / stats.gaze_n,
            float(np.median(g)),
            float(np.percentile(g, 25)),
            float(np.percentile(g, 75)),
            float(np.percentile(g, 95)),
            float(np.median(ey)),
            float(np.percentile(ey, 25)),
            float(np.percentile(ey, 75)),
            float(np.median(ep)),
            float(np.percentile(ep, 25)),
            float(np.percentile(ep, 75)),
        )
    if objects is not None:
        _log_objects_summary(objects)
    _log_decision_summary(events, cfg.output.log_path)
    _log_realtime_summary(stats, objects, source, live)
    return 0


def _make_events(cfg: AppConfig, *, relative_time: bool) -> EventDispatcher:
    """Лог CSV + строка в консоли раз в секунду; `output.events.callback` — события смены цели в callback."""
    sinks: list[EventSink] = [
        CsvLogSink(cfg.output.log_path, relative_time=relative_time),
        ConsoleSink(relative_time=relative_time),
    ]
    if cfg.output.events.callback:

        def on_change(event: TargetChangeEvent) -> None:
            theta = f"theta {event.theta_deg:.1f}" if event.theta_deg is not None else "theta -"
            log.info(
                "EVENT %s %s -> %s (%s, conf %.2f)",
                format_time(event.second, relative_time),
                event.previous,
                event.current,
                theta,
                event.confidence,
            )

        sinks.append(CallbackSink(on_change=on_change))
    log.info("decision log: %s", cfg.output.log_path)
    return EventDispatcher(sinks)


def _log_realtime_summary(
    stats: RunStats, objects: ObjectPipeline | None, source: RunSource, live: bool
) -> None:
    """Итог этапа 8: FPS лица по секундам, частота объектов, задержка решения и возраст снапшота объектов."""
    fps = stats.per_second_fps()
    face = f"face fps avg {stats.avg_fps:.1f}"
    if fps.size:
        face += (
            f" (per-second median {np.median(fps):.0f}, p10 {np.percentile(fps, 10):.0f}, "
            f"min {fps.min():.0f}, {fps.size} s)"
        )
    if objects is None:
        obj = "objects off"
    elif objects.synchronous:
        obj = f"objects {objects.runs} runs (synchronous, media-time grid)"
    else:
        obj = f"objects avg {objects.avg_rate_hz:.1f} Hz ({objects.runs} runs)"
    if not live:
        lat = "latency n/a (file: media time)"
    elif stats.latency_ms:
        a = np.array(stats.latency_ms)
        lat = (
            f"latency capture->decision p50 {np.median(a):.0f} ms p95 {np.percentile(a, 95):.0f} ms "
            f"max {a.max():.0f} ms (n={a.size})"
        )
    else:
        lat = "latency -"
    if stats.snap_age_s:
        g = np.array(stats.snap_age_s)
        age = f"objects snapshot age p50 {np.median(g):.2f} s p95 {np.percentile(g, 95):.2f} s"
    else:
        age = "objects snapshot age -"
    log.info(
        "realtime: %s; %s; %s; %s; source losses %d, capture stalls %d, reconnects %d",
        face,
        obj,
        lat,
        age,
        stats.source_losses,
        getattr(source, "stalls", 0),
        getattr(source, "reconnects", 0),
    )


def _log_decision_summary(events: EventDispatcher, log_path: str) -> None:
    counts = ", ".join(f"{name} {n}" for name, n in events.target_counts.most_common()) or "-"
    log.info(
        "decision: %d s (%s); changes %d; sink errors %d; log %s",
        events.n_seconds,
        counts,
        events.n_changes,
        events.errors,
        log_path,
    )


def _log_objects_summary(objects: ObjectPipeline) -> None:
    avg_ms, p95_ms = objects.detect_ms_stats()
    tracker = objects.tracker
    longest = getattr(tracker, "longest_track_s", 0.0)
    log.info(
        "objects: %d runs, avg %.1f Hz, detect avg=%.1f ms p95=%.1f ms, errors=%d; tracks created=%d, "
        "longest track %.1f s (%s)",
        objects.runs,
        objects.avg_rate_hz,
        avg_ms,
        p95_ms,
        objects.errors,
        getattr(tracker, "tracks_created", 0),
        longest,
        getattr(tracker, "longest_track_desc", "") or "-",
    )
    depth = objects.depth
    if depth is None:
        return
    d_avg, d_p95 = objects.depth_ms_stats()
    m_avg, m_p95 = depth.model_ms_stats() if hasattr(depth, "model_ms_stats") else (0.0, 0.0)
    log.info(
        "depth: method=%s dev=%s, step avg=%.1f ms p95=%.1f ms; model runs=%d avg=%.1f ms p95=%.1f ms, "
        "errors=%d; detect+depth step avg=%.1f ms",
        getattr(depth, "method", "?"),
        getattr(depth, "device", "-"),
        d_avg,
        d_p95,
        getattr(depth, "model_runs", 0),
        m_avg,
        m_p95,
        getattr(depth, "model_errors", 0),
        float(np.mean(objects.step_ms)) if objects.step_ms else 0.0,
    )

    def z(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "-"

    for t in getattr(depth, "track_summary", list)():
        log.info(
            "depth track %s: n=%d Z median=%.3f m (size prior %s, monocular %s) sources %s",
            t.key,
            t.n,
            t.z_median,
            z(t.z_size_median),
            z(t.z_mono_median),
            t.sources,
        )


if __name__ == "__main__":
    raise SystemExit(main())
