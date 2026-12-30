"""Поток объектов (этап 5; этап 8 встраивает его в общую архитектуру).

    detect → filter_face_overlap → tracker.update → depth.estimate (этап 6) → ObjectsSnapshot

Главный поток не ждёт детектор: `submit(frame, face_bbox, cam=..., face_anchor=...)` за O(1) кладёт кадр в
слот «последний кадр»
(старый непрочитанный перезаписывается), поток объектов берёт его не чаще `objects.detector.rate_hz` и
публикует последний `ObjectsSnapshot`; `latest()` только читает его под блокировкой. Кадры читает только
главный поток (`VideoSource.read_latest` отдаёт кадр одному потребителю), поэтому он и передаёт их сюда —
вместе с боксом лица, intrinsics и позой головы **этого же кадра** (поза — якорь масштаба глубины). Снапшот
публикуется уже с `center_3d`/`radius_m`.

`run_once` — тот же шаг синхронно (тесты). `synchronous=True` (оффлайн-режим этапа 8, `--offline`): потока
нет, `submit` сам вызывает `run_once` на кадрах, где медиа-время пересекло сетку `1/rate_hz`
(`floor(frame.ts · rate_hz)` сменился) — без wall-clock, поэтому прогон файла детерминирован.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.config import ObjectsConfig
from src.contracts import (
    BBox,
    CameraIntrinsics,
    DepthEstimator,
    Frame,
    HeadPose,
    ObjectDetector,
    ObjectsSnapshot,
    ObjectTracker,
)
from src.object_tracker import filter_face_overlap
from src.timing import FpsMeter

log = logging.getLogger(__name__)

_JOIN_TIMEOUT_S = 3.0
_ERROR_PAUSE_S = 1.0
_MS_KEEP = 3000
"""Сколько последних замеров времени детектора хранить для p95."""


@dataclass(frozen=True, slots=True, eq=False)
class ObjectsInput:
    """Что главный поток отдаёт потоку объектов: кадр и данные о лице того же кадра."""

    frame: Frame
    face_bbox: BBox | None
    cam: CameraIntrinsics | None = None
    """Intrinsics кадра; None — глубина не считается."""
    face_anchor: HeadPose | None = None
    """Поза головы этого кадра (метрическая Z лица) — якорь масштаба монокулярной глубины."""


class ObjectPipeline:
    """Объектный конвейер в своём потоке."""

    def __init__(
        self,
        detector: ObjectDetector,
        tracker: ObjectTracker,
        cfg: ObjectsConfig,
        depth: DepthEstimator | None = None,
        *,
        synchronous: bool = False,
    ) -> None:
        self._detector = detector
        self._tracker = tracker
        self._depth = depth
        self._warned_no_cam = False
        self._cfg = cfg
        self._period_s = 1.0 / cfg.detector.rate_hz
        self._sync = synchronous
        self._last_cell: int | None = None
        """Синхронный режим: ячейка сетки `floor(ts · rate_hz)` последнего запуска."""

        self._cond = threading.Condition()
        self._pending: ObjectsInput | None = None
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._snap_lock = threading.Lock()
        self._snapshot: ObjectsSnapshot | None = None

        # Статистика (пишет поток объектов; чтение из главного — для HUD и итогов, без строгой синхронизации).
        self._fps = FpsMeter(window_s=2.0)
        self._fps_lock = threading.Lock()
        self.runs = 0
        self.errors = 0
        self.skipped = 0
        """Кадров, перезаписанных в слоте до того, как поток их взял (норма: детектор 5 Гц, кадры 30 Гц)."""
        self.detect_ms: deque[float] = deque(maxlen=_MS_KEEP)
        self.step_ms: deque[float] = deque(maxlen=_MS_KEEP)
        self.depth_ms: deque[float] = deque(maxlen=_MS_KEEP)
        self.last_detect_ms = 0.0
        self.last_depth_ms = 0.0
        self._t_first: float | None = None
        self._t_last: float | None = None

    # ------------------------------------------------------------------ API главного потока

    @property
    def synchronous(self) -> bool:
        return self._sync

    def start(self) -> None:
        if self._sync or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="objects", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(_JOIN_TIMEOUT_S)
            if thread.is_alive():
                log.warning("objects thread did not stop in %.1fs", _JOIN_TIMEOUT_S)

    @property
    def detector(self) -> ObjectDetector:
        return self._detector

    @property
    def tracker(self) -> ObjectTracker:
        return self._tracker

    @property
    def depth(self) -> DepthEstimator | None:
        return self._depth

    def submit(
        self,
        frame: Frame,
        face_bbox: BBox | None,
        *,
        cam: CameraIntrinsics | None = None,
        face_anchor: HeadPose | None = None,
    ) -> None:
        """Отдать кадр (с боксом лица, intrinsics и позой головы того же кадра) потоку объектов.

        Не блокирует. В синхронном режиме — шаг конвейера здесь же, если кадр открыл новую ячейку сетки.
        """
        if self._sync:
            cell = math.floor(frame.ts * self._cfg.detector.rate_hz)
            if cell != self._last_cell:
                self._last_cell = cell
                self._step(ObjectsInput(frame, face_bbox, cam, face_anchor))
            return
        item = ObjectsInput(frame, face_bbox, cam, face_anchor)
        with self._cond:
            if self._pending is not None:
                self.skipped += 1
            self._pending = item
            self._cond.notify()

    def latest(self) -> ObjectsSnapshot | None:
        """Последний опубликованный снапшот (None, пока детектор не отработал ни разу)."""
        with self._snap_lock:
            return self._snapshot

    def rate_hz(self, now: float | None = None) -> float:
        """Текущая частота объектного конвейера (скользящее окно)."""
        with self._fps_lock:
            return self._fps.fps(now)

    @property
    def avg_rate_hz(self) -> float:
        """Средняя частота от первого до последнего запуска."""
        if self._t_first is None or self._t_last is None or self.runs < 2:
            return 0.0
        span = self._t_last - self._t_first
        return (self.runs - 1) / span if span > 0 else 0.0

    def detect_ms_stats(self) -> tuple[float, float]:
        """(avg, p95) времени детектора, мс."""
        if not self.detect_ms:
            return 0.0, 0.0
        a = np.array(self.detect_ms)
        return float(a.mean()), float(np.percentile(a, 95))

    def depth_ms_stats(self) -> tuple[float, float]:
        """(avg, p95) времени шага глубины (модель + size prior), мс."""
        if not self.depth_ms:
            return 0.0, 0.0
        a = np.array(self.depth_ms)
        return float(a.mean()), float(np.percentile(a, 95))

    # ------------------------------------------------------------------ шаг конвейера

    def run_once(
        self,
        frame: Frame,
        face_bbox: BBox | None,
        *,
        cam: CameraIntrinsics | None = None,
        face_anchor: HeadPose | None = None,
    ) -> ObjectsSnapshot:
        """detect → фильтр лица → трекер → глубина → публикация. Синхронно, в вызывающем потоке."""
        t0 = time.perf_counter()
        dets = self._detector.detect(frame)
        t1 = time.perf_counter()
        dets = filter_face_overlap(dets, face_bbox, self._cfg.ignore_face_overlap_iou)
        objects = self._tracker.update(dets, frame)
        if self._depth is not None:
            if cam is not None:
                td = time.perf_counter()
                objects = self._depth.estimate(frame, objects, cam, face_anchor)
                self.last_depth_ms = (time.perf_counter() - td) * 1000.0
                self.depth_ms.append(self.last_depth_ms)
            elif not self._warned_no_cam:
                self._warned_no_cam = True
                log.warning("objects: no camera intrinsics submitted, depth is skipped")
        snap = ObjectsSnapshot(frame_idx=frame.idx, ts=frame.ts, objects=tuple(objects))
        with self._snap_lock:
            self._snapshot = snap
        t2 = time.perf_counter()

        now = time.monotonic()
        self.runs += 1
        self.last_detect_ms = (t1 - t0) * 1000.0
        self.detect_ms.append(self.last_detect_ms)
        self.step_ms.append((t2 - t0) * 1000.0)
        if self._t_first is None:
            self._t_first = now
        self._t_last = now
        with self._fps_lock:
            self._fps.tick(now)
        return snap

    # ------------------------------------------------------------------ поток

    def _take(self, timeout: float) -> ObjectsInput | None:
        with self._cond:
            self._cond.wait_for(lambda: self._pending is not None or self._stop_evt.is_set(), timeout)
            item, self._pending = self._pending, None
            return item

    def _run(self) -> None:
        next_start = 0.0
        while not self._stop_evt.is_set():
            # Запуски по сетке с шагом 1/rate_hz; кадр берётся после паузы — самый свежий. Шаг считается от
            # запланированного, а не фактического старта: ожидание кадра (до 1/fps камеры) не копится и
            # частота не проседает ниже rate_hz. Отстали больше чем на шаг (медленный детектор, простой
            # без кадров) — сетка заново от текущего старта, без пачки запусков подряд.
            delay = next_start - time.monotonic()
            if delay > 0 and self._stop_evt.wait(delay):
                break
            item = self._take(timeout=0.5)
            if item is None:
                continue
            started = time.monotonic()
            next_start += self._period_s
            if next_start <= started:
                next_start = started + self._period_s
            if not self._step(item):
                self._stop_evt.wait(_ERROR_PAUSE_S)

    def _step(self, item: ObjectsInput) -> bool:
        """`run_once` без исключений наружу (поток объектов и главный цикл не должны падать)."""
        try:
            self.run_once(item.frame, item.face_bbox, cam=item.cam, face_anchor=item.face_anchor)
        except Exception:
            self.errors += 1
            log.exception("objects: pipeline step failed (%d errors)", self.errors)
            return False
        return True
