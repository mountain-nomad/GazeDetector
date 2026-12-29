"""Глубина и 3D-центры объектов (этап 6, FR-5).

Две оценки Z для каждого объекта:

1. **Size prior** — типичный размер из конфига (`objects.prompts[].typical_size_m`) и угловой размер бокса:
   `Z = s / max(w/fx, h/fy)`. Силуэт предмета (для шара — экваториальное сечение) лежит на глубине его
   **центра**, поэтому это сразу Z центра. Ломается, когда бокс меньше предмета (в руке, перекрыт, у края
   кадра) или большая сторона зависит от поворота (вилка).
2. **Monocular** — Depth Anything V2 Small. Модель отдаёт относительную **обратную** глубину (disparity,
   «больше = ближе»), affine-invariant: `d ≈ a/Z + b` с неизвестными `a`, `b` на каждый кадр. Масштаб
   подгоняется по якорям того же кадра: лицо (метрическая Z точки E с этапа 3, d — медиана карты вокруг
   проекции E, т.е. на переносице) и объекты с неусечённым боксом (Z — их size prior). Для объекта k фит
   **leave-one-out** (без его собственного якоря), чтобы монокулярная оценка не повторяла его size prior и
   сравнение двух оценок имело смысл. Один якорь → `b = 0` и пониженный вес. Карта даёт переднюю
   **поверхность** → центр дальше на радиус вдоль луча (`surface_to_center_depth`).

`fused` — среднее в ln Z с весами 1/σ²; при сильном расхождении (`max_disagreement`) — size prior. Затем
One Euro по ln Z отдельно на каждый `track_id` (ID стабилен, этап 5). Треки, отданные трекером в `hold_s`
без нового попадания (`obj.frame_idx != frame.idx`), не пересчитываются — берётся прошлое по ID.

`transformers`/`torch` импортируются только в `DepthAnythingModel`: чистые функции и `MonoDepthEstimator`
с подставной моделью тестируются без них.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from src.config import DepthConfig, ObjectPrompt
from src.contracts import BBox, CameraIntrinsics, Frame, HeadPose, TrackedObject
from src.filters import OneEuroFilter
from src.geometry import backproject, project

log = logging.getLogger(__name__)

DispMap = NDArray[np.float32]
"""Карта относительной обратной глубины модели, shape (h', w') — в своём разрешении, не кадра."""

SIZE_PRIOR = "size_prior"
MONOCULAR = "monocular"
FUSED = "fused"

_EPS = 1e-9
_TRUNC_MARGIN_PX = 2.0
"""Бокс ближе этого к краю кадра считается обрезанным: size prior занижен по размеру → Z завышена."""
_TRUNC_SIGMA_GAIN = 2.0
_SINGLE_ANCHOR_SIGMA_GAIN = 2.0
_STATS_KEEP = 3000


# --------------------------------------------------------------------------- геометрия бокса


def angular_size(bbox: BBox, cam: CameraIntrinsics) -> float:
    """Угловой размер бокса по большей стороне, рад (≈ размер / Z): max(w/fx, h/fy)."""
    w = max(0.0, bbox[2] - bbox[0])
    h = max(0.0, bbox[3] - bbox[1])
    return max(w / cam.fx, h / cam.fy)


def size_prior_depth(bbox: BBox, typical_size_m: float, cam: CameraIntrinsics) -> float | None:
    """Z центра предмета по типичному размеру (большая сторона бокса); вырожденный бокс → None."""
    ang = angular_size(bbox, cam)
    return typical_size_m / ang if ang > _EPS else None


def is_truncated(bbox: BBox, cam: CameraIntrinsics, margin_px: float = _TRUNC_MARGIN_PX) -> bool:
    """Бокс касается края кадра — предмет, скорее всего, виден не целиком."""
    x1, y1, x2, y2 = bbox
    return x1 <= margin_px or y1 <= margin_px or x2 >= cam.width - margin_px or y2 >= cam.height - margin_px


def box_center(bbox: BBox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def ray_cos(u: float, v: float, cam: CameraIntrinsics) -> float:
    """cos угла между лучом пикселя (u, v) и оптической осью."""
    xn = (u - cam.cx) / cam.fx
    yn = (v - cam.cy) / cam.fy
    return 1.0 / math.sqrt(1.0 + xn * xn + yn * yn)


def surface_to_center_depth(z_surface: float, ang: float, cos_phi: float) -> float:
    """Z центра по Z передней поверхности на луче центра бокса.

    Вдоль луча расстояние до центра D_c = D_s + r, радиус r = ang/2 · Z_c, Z = D·cos φ →
    Z_c = Z_s / (1 − ang/2 · cos φ).
    """
    k = 1.0 - 0.5 * ang * cos_phi
    return z_surface / k if k > 0.1 else z_surface * 10.0


def center_to_surface_depth(z_center: float, ang: float, cos_phi: float) -> float:
    """Обратна `surface_to_center_depth`."""
    return z_center * max(0.1, 1.0 - 0.5 * ang * cos_phi)


# --------------------------------------------------------------------------- семплинг карты


def box_median(disp: DispMap, bbox: BBox, inner_frac: float, frame_size: tuple[int, int]) -> float | None:
    """Медиана карты по центральной доле `inner_frac` бокса (по каждой стороне); бокс — в пикселях кадра.

    Карта может быть в другом разрешении, чем кадр (`frame_size=(w, h)`): координаты масштабируются.
    Хотя бы один пиксель карты берётся всегда. Вне карты или нет конечных значений → None.
    """
    mh, mw = disp.shape[:2]
    fw, fh = frame_size
    sx, sy = mw / fw, mh / fh
    cx, cy = box_center(bbox)
    hw = 0.5 * inner_frac * (bbox[2] - bbox[0]) * sx
    hh = 0.5 * inner_frac * (bbox[3] - bbox[1]) * sy
    mx, my = cx * sx, cy * sy
    x1 = max(0, math.floor(mx - hw))
    x2 = min(mw, max(x1 + 1, math.ceil(mx + hw)))
    y1 = max(0, math.floor(my - hh))
    y2 = min(mh, max(y1 + 1, math.ceil(my + hh)))
    if x1 >= mw or y1 >= mh or x2 <= 0 or y2 <= 0:
        return None
    patch = disp[y1:y2, x1:x2]
    vals = patch[np.isfinite(patch)]
    return float(np.median(vals)) if vals.size else None


def window_median(
    disp: DispMap, u: float, v: float, half_px: float, frame_size: tuple[int, int]
) -> float | None:
    """Медиана карты в окне ±half_px пикселей кадра вокруг (u, v)."""
    return box_median(disp, (u - half_px, v - half_px, u + half_px, v + half_px), 1.0, frame_size)


# --------------------------------------------------------------------------- масштаб d = a/Z + b


@dataclass(frozen=True, slots=True)
class Anchor:
    """Якорь масштаба: значение карты d в точке с известной метрической Z (поверхность)."""

    d: float
    z: float
    weight: float
    """1/σ² (σ — относительная ошибка Z)."""
    key: str = ""
    """'face' или track_id объекта — для leave-one-out."""


@dataclass(frozen=True, slots=True)
class AffineFit:
    """d = a/Z + b."""

    a: float
    b: float
    n: int
    """Сколько якорей осталось после отбрасывания выбросов."""

    def depth(self, d: float) -> float | None:
        return depth_from_disparity(d, self.a, self.b)


def depth_from_disparity(d: float, a: float, b: float) -> float | None:
    """Z = a / (d − b); не положительная / не конечная → None."""
    den = d - b
    if not (math.isfinite(den) and math.isfinite(a)) or a <= 0 or den <= _EPS * max(1.0, abs(a)):
        return None
    z = a / den
    return z if math.isfinite(z) and z > 0 else None


def _fit_once(d: NDArray[np.float64], x: NDArray[np.float64], w: NDArray[np.float64]) -> tuple[float, float]:
    """Взвешенный МНК d = a·x + b; если x почти не меняется или a ≤ 0 — b = 0."""
    if len(d) >= 2:
        xm = float(np.average(x, weights=w))
        spread = float(np.sqrt(np.average((x - xm) ** 2, weights=w)))
        if spread > 1e-3 * abs(xm):
            sw = np.sqrt(w)
            A = np.stack([x * sw, sw], axis=1)
            (a, b), *_ = np.linalg.lstsq(A, d * sw, rcond=None)
            if a > 0:
                return float(a), float(b)
    a = float(np.sum(w * d * x) / np.sum(w * x * x))
    return a, 0.0


def _wls(good: Sequence[Anchor]) -> tuple[float, float]:
    d = np.array([an.d for an in good], dtype=np.float64)
    x = 1.0 / np.array([an.z for an in good], dtype=np.float64)
    w = np.array([an.weight for an in good], dtype=np.float64)
    return _fit_once(d, x, w)


def _log_errors(good: Sequence[Anchor], a: float, b: float) -> list[float]:
    """|ln Z_pred − ln Z_anchor| каждого якоря при модели (a, b); вне модели — inf."""
    errs = []
    for an in good:
        z = depth_from_disparity(an.d, a, b)
        errs.append(abs(math.log(z / an.z)) if z is not None else math.inf)
    return errs


def fit_inverse_affine(anchors: Sequence[Anchor], outlier_log: float = math.inf) -> AffineFit | None:
    """Подогнать (a, b) по якорям, робастно.

    1 якорь (или все на одной глубине) → b = 0. При ≥3 якорях — консенсус по парам (как RANSAC, но
    перебором: якорей единицы): каждая пара даёт точную модель, якоря с ошибкой ≤ `outlier_log` в ln Z —
    согласные; побеждает пара с наибольшим суммарным весом согласных (при равенстве — меньшая ошибка),
    затем взвешенный МНК только по согласным. Простое «отбросить худший остаток» не работает: МНК частично
    подстраивается под выброс, и его остаток оказывается ниже порога. a ≤ 0 (модель «наоборот») → None.
    """
    good = [
        an
        for an in anchors
        if math.isfinite(an.d)
        and math.isfinite(an.z)
        and an.z > 0
        and math.isfinite(an.weight)
        and an.weight > 0
    ]
    if not good:
        return None
    if len(good) >= 3 and math.isfinite(outlier_log):
        best: tuple[float, float] | None = None
        best_set: list[Anchor] = good
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                a, b = _wls([good[i], good[j]])
                if not (a > 0 and math.isfinite(a) and math.isfinite(b)):
                    continue
                errs = _log_errors(good, a, b)
                inl = [an for an, e in zip(good, errs, strict=True) if e <= outlier_log]
                score = (
                    sum(an.weight for an in inl),
                    -sum(e for e in errs if e <= outlier_log),
                )
                if best is None or score > best:
                    best, best_set = score, inl
        good = best_set
    a, b = _wls(good)
    if a <= 0 or not math.isfinite(a) or not math.isfinite(b):
        return None
    return AffineFit(a=a, b=b, n=len(good))


def fuse_log_depth(
    z_size: float, s_size: float, z_mono: float, s_mono: float, max_disagreement: float
) -> tuple[float, str]:
    """Обратно-дисперсионное среднее в ln Z; расхождение > max_disagreement (в ln Z) → size prior."""
    ls, lm = math.log(z_size), math.log(z_mono)
    if abs(ls - lm) > max_disagreement:
        return z_size, SIZE_PRIOR
    ws, wm = 1.0 / (s_size * s_size), 1.0 / (s_mono * s_mono)
    return math.exp((ws * ls + wm * lm) / (ws + wm)), FUSED


# --------------------------------------------------------------------------- модель


class DisparityModel(Protocol):
    """Монокулярная модель: BGR-кадр → карта относительной обратной глубины (своё разрешение)."""

    def predict(self, image: NDArray[np.uint8]) -> DispMap: ...


def model_input_size(width: int, height: int, short_side: int, multiple: int = 14) -> tuple[int, int]:
    """(w, h) входа модели: короткая сторона ≈ short_side, обе кратны `multiple`, пропорции сохраняются."""
    scale = short_side / min(width, height)
    w = max(multiple, round(width * scale / multiple) * multiple)
    h = max(multiple, round(height * scale / multiple) * multiple)
    return w, h


class DepthAnythingModel:
    """Depth Anything V2 Small через `transformers` (реализация `DisparityModel`).

    Предобработка своя (cv2): BGR→RGB, resize короткой стороны до `depth.input_size` (кратно 14),
    нормализация ImageNet — как у процессора модели, но без PIL. Сбой на mps/cuda → cpu с warning.
    Вызывать `predict` из одного потока.
    """

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, cfg: DepthConfig) -> None:
        self._cfg = cfg
        cache = Path(cfg.cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch  # ленивый импорт: тесты идут без torch/transformers
        from transformers import AutoModelForDepthEstimation

        from src.object_detector import resolve_device

        self._torch: Any = torch
        t0 = time.perf_counter()
        try:  # из кэша без сети; в сеть — только при первом скачивании
            model = AutoModelForDepthEstimation.from_pretrained(
                cfg.model, cache_dir=str(cache), local_files_only=True
            )
        except OSError:
            log.info("depth model %s not in %s, downloading", cfg.model, cache)
            model = AutoModelForDepthEstimation.from_pretrained(cfg.model, cache_dir=str(cache))
        self._model: Any = model.eval()
        log.info("depth model %s loaded in %.1fs (cache %s)", cfg.model, time.perf_counter() - t0, cache)
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        self.device = resolve_device(
            cfg.device, mps_ok=mps_ok, cuda_ok=torch.cuda.is_available(), key="depth.device"
        )
        try:
            self._model.to(self.device)
            self._warmup()
        except Exception as e:  # любой сбой бэкенда → cpu
            if self.device == "cpu":
                raise
            self._to_cpu(e)
            self._warmup()
        log.info("depth model on %s, input short side %d px", self.device, cfg.input_size)

    def _to_cpu(self, e: Exception) -> None:
        log.warning(
            "depth model on %s failed (%s: %s), falling back to cpu", self.device, type(e).__name__, e
        )
        self.device = "cpu"
        self._model.to("cpu")

    def _warmup(self) -> None:
        img = np.zeros((self._cfg.input_size, self._cfg.input_size * 16 // 9, 3), dtype=np.uint8)
        for _ in range(2):
            self._run(img)

    def _run(self, image: NDArray[np.uint8]) -> DispMap:
        h, w = image.shape[:2]
        nw, nh = model_input_size(w, h, self._cfg.input_size)
        rgb = cv2.cvtColor(cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - self._MEAN) / self._STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        torch = self._torch
        with torch.inference_mode():
            out = self._model(pixel_values=torch.from_numpy(x).to(self.device)).predicted_depth
        return out[0].float().cpu().numpy()

    def predict(self, image: NDArray[np.uint8]) -> DispMap:
        try:
            return self._run(image)
        except Exception as e:
            if self.device == "cpu":
                raise
            self._to_cpu(e)
            return self._run(image)


# --------------------------------------------------------------------------- оценщик


@dataclass(frozen=True, slots=True)
class DepthTrackDebug:
    track_id: int
    label: str
    z_size: float | None
    """Z центра по size prior."""
    z_mono: float | None
    """Z центра по монокулярной модели (этого шага или сохранённая по треку)."""
    z: float
    """Итоговая Z центра (после сглаживания по треку)."""
    source: str
    fresh: bool
    """False — трек в hold_s, значение взято с прошлого шага."""


@dataclass(frozen=True, slots=True)
class DepthDebug:
    ts: float
    model_ran: bool
    model_ms: float
    fit: AffineFit | None
    """Фит по всем якорям (для HUD); объекты считаются leave-one-out."""
    n_anchors: int
    face_d: float | None
    face_z: float | None
    tracks: tuple[DepthTrackDebug, ...]


@dataclass(slots=True)
class _TrackState:
    filt: OneEuroFilter
    z: float
    radius: float
    center: NDArray[np.float64]
    source: str
    last_ts: float
    z_mono: float | None = None
    z_mono_ts: float = -math.inf


@dataclass(slots=True)
class _TrackStats:
    z: deque[float] = field(default_factory=lambda: deque(maxlen=_STATS_KEEP))
    z_size: deque[float] = field(default_factory=lambda: deque(maxlen=_STATS_KEEP))
    z_mono: deque[float] = field(default_factory=lambda: deque(maxlen=_STATS_KEEP))
    sources: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrackDepthSummary:
    """Итог по треку за прогон — для сверки с рулеткой."""

    key: str
    n: int
    z_median: float
    z_size_median: float | None
    z_mono_median: float | None
    sources: dict[str, int]


class MonoDepthEstimator:
    """Реализация протокола `DepthEstimator`: size prior + Depth Anything V2 (см. docstring модуля).

    `model=None` при `method != 'size_prior'` — монокулярная часть выключена (только size prior).
    Вызывать из одного потока (поток объектов).
    """

    def __init__(
        self, cfg: DepthConfig, prompts: Sequence[ObjectPrompt], model: DisparityModel | None = None
    ) -> None:
        self._cfg = cfg
        self._model = model if cfg.method != SIZE_PRIOR else None
        self._typical = {p.label: p.typical_size_m for p in prompts}
        self._tracks: dict[int, _TrackState] = {}
        self._steps_since_model = cfg.every_n_steps  # первый шаг — с моделью
        self.last_debug: DepthDebug | None = None
        self.model_runs = 0
        self.model_errors = 0
        self.model_ms: deque[float] = deque(maxlen=_STATS_KEEP)
        self._stats: dict[str, _TrackStats] = {}

    @property
    def method(self) -> str:
        return self._cfg.method

    @property
    def device(self) -> str:
        return str(getattr(self._model, "device", "-")) if self._model is not None else "-"

    def model_ms_stats(self) -> tuple[float, float]:
        """(avg, p95) времени модели, мс."""
        if not self.model_ms:
            return 0.0, 0.0
        a = np.array(self.model_ms)
        return float(a.mean()), float(np.percentile(a, 95))

    def track_summary(self) -> list[TrackDepthSummary]:
        def med(q: deque[float]) -> float | None:
            return float(np.median(np.array(q))) if q else None

        out = []
        for key, st in self._stats.items():
            if st.z:
                out.append(
                    TrackDepthSummary(
                        key=key,
                        n=len(st.z),
                        z_median=float(np.median(np.array(st.z))),
                        z_size_median=med(st.z_size),
                        z_mono_median=med(st.z_mono),
                        sources=dict(st.sources),
                    )
                )
        return out

    # ------------------------------------------------------------------ шаг

    def estimate(
        self,
        frame: Frame,
        objects: Sequence[TrackedObject],
        cam: CameraIntrinsics,
        face_anchor: HeadPose | None,
    ) -> list[TrackedObject]:
        cfg = self._cfg
        ts = frame.ts
        self._tracks = {tid: st for tid, st in self._tracks.items() if ts - st.last_ts <= cfg.track_forget_s}
        h, w = frame.image.shape[:2]
        if (cam.width, cam.height) != (w, h):
            log.warning("depth: intrinsics %dx%d do not match frame %dx%d", cam.width, cam.height, w, h)

        fresh = [o for o in objects if o.frame_idx == frame.idx or o.track_id not in self._tracks]

        # Size prior для свежих объектов: Z центра, угловой размер, косинус луча, обрезан ли бокс.
        geo: dict[int, tuple[float | None, float, float, bool]] = {}
        for o in fresh:
            u, v = box_center(o.bbox_px)
            s = self._typical.get(o.label)
            z_size = size_prior_depth(o.bbox_px, s, cam) if s is not None else None
            geo[o.track_id] = (
                z_size,
                angular_size(o.bbox_px, cam),
                ray_cos(u, v, cam),
                is_truncated(o.bbox_px, cam),
            )

        # Монокулярная модель — раз в every_n_steps шагов, если есть что считать.
        disp: DispMap | None = None
        model_ms = 0.0
        if self._model is not None and fresh and self._steps_since_model + 1 >= cfg.every_n_steps:
            t0 = time.perf_counter()
            try:
                disp = np.asarray(self._model.predict(frame.image), dtype=np.float32)
            except Exception:
                self.model_errors += 1
                if self.model_errors == 1 or self.model_errors % 50 == 0:
                    log.exception("depth model failed (%d errors), using size prior", self.model_errors)
            model_ms = (time.perf_counter() - t0) * 1000.0
            self._steps_since_model = 0
            if disp is not None:
                self.model_runs += 1
                self.model_ms.append(model_ms)
        else:
            self._steps_since_model += 1

        z_mono_now: dict[int, tuple[float, float]] = {}
        fit_all: AffineFit | None = None
        anchors: list[Anchor] = []
        face_d = face_z = None
        if disp is not None:
            anchors, face_d, face_z, obj_d = self._anchors(disp, fresh, geo, cam, (w, h), face_anchor)
            fit_all = fit_inverse_affine(anchors, cfg.max_disagreement)
            z_mono_now = self._monocular(fresh, geo, obj_d, anchors)

        out: list[TrackedObject] = []
        dbg: list[DepthTrackDebug] = []
        for o in objects:
            st = self._tracks.get(o.track_id)
            if o.track_id not in geo:  # hold: прошлое значение по ID
                assert st is not None
                st.last_ts = ts
                out.append(self._apply(o, st))
                dbg.append(
                    DepthTrackDebug(o.track_id, o.label, None, st.z_mono, st.z, st.source, fresh=False)
                )
                continue
            z_size, ang, cos_phi, truncated = geo[o.track_id]
            mono = z_mono_now.get(o.track_id)
            if (
                mono is None
                and st is not None
                and st.z_mono is not None
                and ts - st.z_mono_ts <= cfg.mono_keep_s
            ):
                mono = (st.z_mono, cfg.monocular_rel_sigma)
            z, source = self._combine(z_size, truncated, mono)
            if z is None:  # ни одной оценки (нет typical_size для label и нет модели)
                if st is not None:
                    st.last_ts = ts
                    out.append(self._apply(o, st))
                else:
                    log.warning("depth: no estimate for %s#%d", o.label, o.track_id)
                    out.append(o)
                continue
            if st is None:
                st = _TrackState(
                    filt=OneEuroFilter(cfg.track_smoothing.min_cutoff, cfg.track_smoothing.beta),
                    z=z,
                    radius=0.0,
                    center=np.zeros(3),
                    source=source,
                    last_ts=ts,
                )
                self._tracks[o.track_id] = st
            z_s = math.exp(st.filt(math.log(z), o.ts))
            u, v = box_center(o.bbox_px)
            st.z = z_s
            st.radius = 0.5 * ang * z_s
            st.center = backproject(u, v, z_s, cam)
            st.source = source
            st.last_ts = ts
            if o.track_id in z_mono_now:
                st.z_mono, st.z_mono_ts = z_mono_now[o.track_id][0], ts
            out.append(self._apply(o, st))
            dbg.append(
                DepthTrackDebug(
                    o.track_id, o.label, z_size, mono[0] if mono else None, z_s, source, fresh=True
                )
            )
            self._record(o, z_s, z_size, mono[0] if mono else None, source)

        self.last_debug = DepthDebug(
            ts=ts,
            model_ran=disp is not None,
            model_ms=model_ms,
            fit=fit_all,
            n_anchors=len(anchors),
            face_d=face_d,
            face_z=face_z,
            tracks=tuple(dbg),
        )
        return out

    # ------------------------------------------------------------------ части шага

    def _anchors(
        self,
        disp: DispMap,
        fresh: Sequence[TrackedObject],
        geo: dict[int, tuple[float | None, float, float, bool]],
        cam: CameraIntrinsics,
        frame_size: tuple[int, int],
        face_anchor: HeadPose | None,
    ) -> tuple[list[Anchor], float | None, float | None, dict[int, float]]:
        """Якоря масштаба (лицо + объекты с неусечённым боксом) и d для каждого свежего объекта."""
        cfg = self._cfg
        anchors: list[Anchor] = []
        face_d = face_z = None
        if face_anchor is not None and face_anchor.eye_center[2] > 0:
            u, v = project(face_anchor.eye_center, cam)
            face_d = window_median(disp, float(u), float(v), cfg.face_window_px, frame_size)
            if face_d is not None:
                face_z = float(face_anchor.eye_center[2])
                anchors.append(Anchor(face_d, face_z, 1.0 / cfg.face_rel_sigma**2, key="face"))
        obj_d: dict[int, float] = {}
        for o in fresh:
            d = box_median(disp, o.bbox_px, cfg.inner_frac, frame_size)
            if d is None:
                continue
            obj_d[o.track_id] = d
            z_size, ang, cos_phi, truncated = geo[o.track_id]
            if z_size is not None and not truncated:
                z_surf = center_to_surface_depth(z_size, ang, cos_phi)
                anchors.append(Anchor(d, z_surf, 1.0 / cfg.size_prior_rel_sigma**2, key=str(o.track_id)))
        return anchors, face_d, face_z, obj_d

    def _monocular(
        self,
        fresh: Sequence[TrackedObject],
        geo: dict[int, tuple[float | None, float, float, bool]],
        obj_d: dict[int, float],
        anchors: Sequence[Anchor],
    ) -> dict[int, tuple[float, float]]:
        """Z центра по карте для каждого свежего объекта (leave-one-out фит) и её отн. σ."""
        cfg = self._cfg
        result: dict[int, tuple[float, float]] = {}
        for o in fresh:
            d = obj_d.get(o.track_id)
            if d is None:
                continue
            others = [an for an in anchors if an.key != str(o.track_id)]
            fit = fit_inverse_affine(others, cfg.max_disagreement)
            if fit is None:
                continue
            z_surf = fit.depth(d)
            if z_surf is None:
                continue
            _, ang, cos_phi, _ = geo[o.track_id]
            sigma = cfg.monocular_rel_sigma * (
                _SINGLE_ANCHOR_SIGMA_GAIN if fit.n < 2 or fit.b == 0.0 else 1.0
            )
            result[o.track_id] = (surface_to_center_depth(z_surf, ang, cos_phi), sigma)
        return result

    def _combine(
        self, z_size: float | None, truncated: bool, mono: tuple[float, float] | None
    ) -> tuple[float | None, str]:
        cfg = self._cfg
        if cfg.method == SIZE_PRIOR or mono is None:
            return z_size, SIZE_PRIOR
        if z_size is None or cfg.method == MONOCULAR:
            return mono[0], MONOCULAR
        s_size = cfg.size_prior_rel_sigma * (_TRUNC_SIGMA_GAIN if truncated else 1.0)
        return fuse_log_depth(z_size, s_size, mono[0], mono[1], cfg.max_disagreement)

    @staticmethod
    def _apply(o: TrackedObject, st: _TrackState) -> TrackedObject:
        return replace(o, center_3d=st.center.copy(), radius_m=st.radius, depth_source=st.source)

    def _record(
        self, o: TrackedObject, z: float, z_size: float | None, z_mono: float | None, source: str
    ) -> None:
        st = self._stats.setdefault(f"{o.label}#{o.track_id}", _TrackStats())
        st.z.append(z)
        if z_size is not None:
            st.z_size.append(z_size)
        if z_mono is not None:
            st.z_mono.append(z_mono)
        st.sources[source] = st.sources.get(source, 0) + 1
