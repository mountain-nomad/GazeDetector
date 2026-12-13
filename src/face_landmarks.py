"""Этап 2: лицо, глаза, радужки, моргание (FR-2) на MediaPipe FaceLandmarker (Tasks API).

    with MediaPipeFaceDetector(cfg.face) as det:
        face = det.process(frame)   # FaceLandmarks | None

- Режим VIDEO: timestamps строго возрастают (`next_ts_ms`), поэтому одинаковый `Frame.ts` или сброс
  времени файла не роняют детектор.
- Точки — в пикселях исходного (незеркального) кадра, shape (478, 3); z — относительная глубина MediaPipe
  в масштабе x (× ширина кадра).
- Из нескольких лиц возвращается ближнее — с наибольшей диагональю bbox точек лица.
- Дальние лица. Внутренний детектор MediaPipe сжимает весь кадр до 128×128 и на 1280×720 не находит лица
  уже с ~1 м (ширина лица < ~130 px), хотя найденное лицо дальше уверенно ведёт. Поэтому `RoiSelector`:
  нет лица → по очереди полный кадр и увеличенные фрагменты (`face.roi.search_zoom`, от центра к краям);
  лицо найдено во фрагменте → фрагмент стабилен (перецентрируется у края), большое лицо → полный кадр;
  раз в `face.roi.full_check_s` полный кадр проверяется на лицо ближе (крупнее в `nearer_face_ratio` раз) —
  тогда фрагмент переносится на него.
- Моргание по blendshapes `eyeBlinkLeft/Right`: среднее двух глаз > `face.blink_threshold`.
"""

from __future__ import annotations

import logging
import math
import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from numpy.typing import NDArray

from src.config import FaceConfig, FaceRoiConfig
from src.contracts import BBox, FaceLandmarks, Frame

log = logging.getLogger(__name__)

N_LANDMARKS = 478

# Топология модели MediaPipe (не конфиг). Left/right — глаза ЧЕЛОВЕКА: на незеркальном кадре левый глаз
# человека находится справа, x(LEFT_IRIS_CENTER) > x(RIGHT_IRIS_CENTER). Сверено с
# mediapipe.tasks.python.vision.FaceLandmarksConnections (mediapipe 1.4.0).
RIGHT_EYE: tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LEFT_EYE: tuple[int, ...] = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
RIGHT_IRIS_CENTER = 468
RIGHT_IRIS: tuple[int, ...] = (469, 470, 471, 472)
LEFT_IRIS_CENTER = 473
LEFT_IRIS: tuple[int, ...] = (474, 475, 476, 477)

BLINK_LEFT_KEY = "eyeBlinkLeft"
BLINK_RIGHT_KEY = "eyeBlinkRight"

_DOWNLOAD_TIMEOUT_S = 60.0

LandmarksPx = NDArray[np.float32]
Roi = tuple[int, int, int, int]
"""(x0, y0, width, height) фрагмента кадра в пикселях."""


# --------------------------------------------------------------------------- чистые функции


def landmarks_to_px(
    norm: NDArray[np.floating], width: int, height: int, offset: tuple[int, int] = (0, 0)
) -> LandmarksPx:
    """Нормированные точки MediaPipe (N, 3) на входе width×height → пиксели кадра.

    x·w + x0, y·h + y0, z·w (z в масштабе x). `offset` = (x0, y0) фрагмента, если вход — фрагмент кадра.
    """
    arr = np.asarray(norm, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected (N, 3) landmarks, got shape {arr.shape}")
    scale = np.array([width, height, width], dtype=np.float32)
    shift = np.array([offset[0], offset[1], 0.0], dtype=np.float32)
    return arr * scale + shift


def bbox_from_landmarks(px: LandmarksPx, width: int, height: int) -> BBox:
    """(x1, y1, x2, y2) по точкам лица, обрезанный по кадру."""
    x1, y1 = np.min(px[:, :2], axis=0)
    x2, y2 = np.max(px[:, :2], axis=0)
    w, h = float(width), float(height)
    return (
        float(np.clip(x1, 0.0, w)),
        float(np.clip(y1, 0.0, h)),
        float(np.clip(x2, 0.0, w)),
        float(np.clip(y2, 0.0, h)),
    )


def face_size_px(px: LandmarksPx) -> float:
    """Диагональ bbox точек лица — мера близости (устойчивее к повороту головы, чем межзрачковое)."""
    span = np.max(px[:, :2], axis=0) - np.min(px[:, :2], axis=0)
    return float(np.hypot(span[0], span[1]))


def select_nearest(faces_px: Sequence[LandmarksPx]) -> int:
    """Индекс ближнего лица — с наибольшим `face_size_px`."""
    if not faces_px:
        raise ValueError("no faces to select from")
    return max(range(len(faces_px)), key=lambda i: face_size_px(faces_px[i]))


def blink_state(blendshapes: Mapping[str, float], threshold: float) -> tuple[float, float, bool]:
    """(left, right, is_blink). Моргание — среднее двух глаз выше порога; нет ключа → 0.

    Среднее, а не max: подмигивание одним глазом и прищур при взгляде вниз реже дают ложное моргание.
    """
    left = float(blendshapes.get(BLINK_LEFT_KEY, 0.0))
    right = float(blendshapes.get(BLINK_RIGHT_KEY, 0.0))
    return left, right, (left + right) / 2.0 > threshold


def next_ts_ms(ts: float, last_ts_ms: int | None) -> int:
    """Timestamp для VIDEO-режима: мс от `Frame.ts`, строго больше предыдущего."""
    ts_ms = int(ts * 1000.0)
    return ts_ms if last_ts_ms is None else max(ts_ms, last_ts_ms + 1)


def search_rois(width: int, height: int, zoom: float) -> list[Roi]:
    """Фрагменты W/zoom × H/zoom с перекрытием ≥50%, покрывающие кадр, от центра к краям.

    zoom ≤ 1 → пустой список (только полный кадр).
    """
    if zoom <= 1.0:
        return []
    cw, ch = max(1, round(width / zoom)), max(1, round(height / zoom))

    def starts(total: int, size: int) -> list[int]:
        if size >= total:
            return [0]
        n = math.ceil((total - size) / (size / 2)) + 1
        return sorted({round(i * (total - size) / (n - 1)) for i in range(n)})

    rois = [(x, y, cw, ch) for y in starts(height, ch) for x in starts(width, cw)]
    rois.sort(key=lambda r: (r[0] + r[2] / 2 - width / 2) ** 2 + (r[1] + r[3] / 2 - height / 2) ** 2)
    return rois


class RoiSelector:
    """Какой фрагмент кадра подавать в MediaPipe (чистая логика, без модели).

    - Поиск (лица нет): фрагменты и полный кадр через один: roi1, full, roi2, full, … — близкое лицо
      находится за ≤2 кадра, дальнее — за один цикл. Порядок фрагментов: от центра кадра, а после потери
      лица — сначала фрагмент, где оно велось, затем по удалённости от его последнего положения.
    - Ведение во фрагменте: фрагмент не меняется (трекеру MediaPipe нужен стабильный вход), пока лицо не
      подошло к краю ближе `edge_margin` (перецентрировать) или не стало больше `max_face_fraction`
      фрагмента (вернуться на полный кадр). На полном кадре лицо ведётся без изменений.
    """

    def __init__(self, cfg: FaceRoiConfig) -> None:
        self._cfg = cfg
        self._size: tuple[int, int] = (0, 0)
        self._rois: list[Roi] = []
        self._roi: Roi = (0, 0, 0, 0)
        self._order: list[Roi] = []
        self._search_step = 0
        self._last_center: tuple[float, float] | None = None

    def current(self, width: int, height: int) -> Roi:
        """Фрагмент для кадра width×height (при смене размера кадра — сброс на полный кадр)."""
        if (width, height) != self._size:
            self._size = (width, height)
            self._rois = search_rois(width, height, self._cfg.search_zoom)
            self._order = list(self._rois)
            self._last_center = None
            self.force_full()
        return self._roi

    @property
    def is_full(self) -> bool:
        return self._roi == (0, 0, *self._size)

    def force_full(self) -> None:
        self._roi = (0, 0, *self._size)
        self._search_step = 0

    def focus(self, bbox: BBox) -> None:
        """Перенести фрагмент на лицо `bbox` (найдено вне текущего фрагмента); крупное лицо → полный кадр."""
        self._search_step = 0
        self._last_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        if not self._rois:
            self.force_full()
            return
        _, _, cw, ch = self._rois[0]
        frac = self._cfg.max_face_fraction
        if bbox[2] - bbox[0] > frac * cw or bbox[3] - bbox[1] > frac * ch:
            self.force_full()
            return
        self._roi = self._centered(bbox, cw, ch)

    def update(self, bbox: BBox | None) -> None:
        """Результат кадра: bbox лица в координатах кадра или None (лица нет)."""
        if bbox is None:
            if self._search_step == 0:
                self._order = self._search_order()
            self._search_step += 1
            k = self._search_step
            if k % 2 == 0 or not self._order:
                self._roi = (0, 0, *self._size)
            else:
                self._roi = self._order[(k // 2) % len(self._order)]
            return
        self._search_step = 0
        self._last_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        if self.is_full:
            return
        x0, y0, cw, ch = self._roi
        x1, y1, x2, y2 = bbox
        frac = self._cfg.max_face_fraction
        if x2 - x1 > frac * cw or y2 - y1 > frac * ch:
            self.force_full()
            return
        mx, my = self._cfg.edge_margin * cw, self._cfg.edge_margin * ch
        if x1 < x0 + mx or x2 > x0 + cw - mx or y1 < y0 + my or y2 > y0 + ch - my:
            self._roi = self._centered(bbox, cw, ch)

    def _centered(self, bbox: BBox, cw: int, ch: int) -> Roi:
        """Фрагмент cw×ch с центром в центре bbox, прижатый к границам кадра."""
        w, h = self._size
        nx = int(np.clip(round((bbox[0] + bbox[2]) / 2 - cw / 2), 0, w - cw))
        ny = int(np.clip(round((bbox[1] + bbox[3]) / 2 - ch / 2), 0, h - ch))
        return (nx, ny, cw, ch)

    def _search_order(self) -> list[Roi]:
        """Порядок фрагментов для нового поиска (вызывается в момент потери лица)."""
        if self._last_center is None or not self._rois:
            return list(self._rois)
        cx, cy = self._last_center
        order = sorted(self._rois, key=lambda r: (r[0] + r[2] / 2 - cx) ** 2 + (r[1] + r[3] / 2 - cy) ** 2)
        if not self.is_full:  # фрагмент, где лицо велось (может быть перецентрированным) — первым
            if self._roi in order:
                order.remove(self._roi)
            order.insert(0, self._roi)
        return order


def ensure_model(path: str | Path, url: str) -> Path:
    """Путь к модели; если файла нет — скачать из `url` (пустой url → FileNotFoundError)."""
    p = Path(path)
    if p.is_file():
        return p
    if not url.strip():
        raise FileNotFoundError(
            f"face model not found: {p} (set face.model_url in config.yaml or download it manually)"
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    log.info("downloading face model %s -> %s", url, p)
    try:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp, tmp.open("wb") as f:
            while chunk := resp.read(1 << 16):
                f.write(chunk)
        os.replace(tmp, p)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise FileNotFoundError(f"face model not found: {p}; download from {url} failed: {e}") from e
    log.info("face model saved: %s (%.1f MB)", p, p.stat().st_size / 1e6)
    return p


# --------------------------------------------------------------------------- детектор


class MediaPipeFaceDetector:
    """Реализует протокол `FaceLandmarkDetector`. Вызывать из одного потока."""

    def __init__(self, cfg: FaceConfig) -> None:
        self._cfg = cfg
        model = str(ensure_model(cfg.model_path, cfg.model_url))
        self._landmarker: vision.FaceLandmarker | None = vision.FaceLandmarker.create_from_options(
            self._options(model, vision.RunningMode.VIDEO, blendshapes=True)
        )
        # Поиск лица ближе на полном кадре, пока лицо ведётся во фрагменте (IMAGE: не мешает трекеру).
        self._checker: vision.FaceLandmarker | None = None
        if cfg.roi.search_zoom > 1.0:
            self._checker = vision.FaceLandmarker.create_from_options(
                self._options(model, vision.RunningMode.IMAGE, blendshapes=False)
            )
        self._roi = RoiSelector(cfg.roi)
        self._last_ts_ms: int | None = None
        self._last_check_ts: float | None = None
        self._last_roi: Roi | None = None

    def _options(
        self, model: str, mode: vision.RunningMode, *, blendshapes: bool
    ) -> vision.FaceLandmarkerOptions:
        return vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=mode,
            num_faces=self._cfg.max_faces,
            min_face_detection_confidence=self._cfg.min_detection_confidence,
            min_face_presence_confidence=self._cfg.min_presence_confidence,
            min_tracking_confidence=self._cfg.min_tracking_confidence,
            output_face_blendshapes=blendshapes,
            output_facial_transformation_matrixes=False,
        )

    @property
    def roi(self) -> Roi | None:
        """Фрагмент последнего кадра (x0, y0, w, h); для HUD и отладки."""
        return self._last_roi

    def process(self, frame: Frame) -> FaceLandmarks | None:
        if self._landmarker is None:
            raise RuntimeError("MediaPipeFaceDetector is closed")
        h, w = frame.image.shape[:2]
        x0, y0, cw, ch = roi = self._roi.current(w, h)
        self._last_roi = roi
        crop = frame.image if self._roi.is_full else frame.image[y0 : y0 + ch, x0 : x0 + cw]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)  # новый непрерывный массив
        ts_ms = next_ts_ms(frame.ts, self._last_ts_ms)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
        )
        if not result.face_landmarks:
            self._roi.update(None)
            return None

        faces_px = [
            landmarks_to_px(np.array([(p.x, p.y, p.z) for p in lms], dtype=np.float32), cw, ch, (x0, y0))
            for lms in result.face_landmarks
        ]
        i = select_nearest(faces_px)
        px = faces_px[i]
        blend: dict[str, float] = {}
        if result.face_blendshapes and i < len(result.face_blendshapes):
            blend = {c.category_name: float(c.score) for c in result.face_blendshapes[i] if c.category_name}
        left, right, is_blink = blink_state(blend, self._cfg.blink_threshold)
        bbox = bbox_from_landmarks(px, w, h)
        self._roi.update(bbox)
        if not self._roi.is_full:
            self._check_full_frame(frame, face_size_px(px))
        return FaceLandmarks(
            frame_idx=frame.idx,
            ts=frame.ts,
            landmarks_px=px,
            bbox_px=bbox,
            blink_left=left,
            blink_right=right,
            is_blink=is_blink,
            blendshapes=blend,
        )

    def _check_full_frame(self, frame: Frame, current_size: float) -> None:
        """Раз в full_check_s: на полном кадре лицо крупнее ведомого (человек ближе) → фрагмент на него."""
        if self._checker is None:
            return
        if (
            self._last_check_ts is not None
            and 0 <= frame.ts - self._last_check_ts < self._cfg.roi.full_check_s
        ):
            return
        self._last_check_ts = frame.ts
        h, w = frame.image.shape[:2]
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        result = self._checker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            return
        faces = [
            landmarks_to_px(np.array([(p.x, p.y, p.z) for p in lms], dtype=np.float32), w, h)
            for lms in result.face_landmarks
        ]
        nearest = faces[select_nearest(faces)]
        if face_size_px(nearest) > self._cfg.roi.nearer_face_ratio * current_size:
            bbox = bbox_from_landmarks(nearest, w, h)
            log.debug("face roi: nearer face on full frame at %s, refocusing", bbox)
            self._roi.focus(bbox)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._checker is not None:
            self._checker.close()
            self._checker = None

    def __enter__(self) -> MediaPipeFaceDetector:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
