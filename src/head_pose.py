"""Этап 3: поза головы и метрическая точка E (FR-2). Без mediapipe.

    est = PnPHeadPoseEstimator(cfg.face, cfg.head_pose)
    pose = est.estimate(face, cam)   # HeadPose | None

1. solvePnP жёстких точек лица (`face_topology.PNP_LANDMARKS`) по канонической модели MediaPipe (метры) с
   НАШИМИ intrinsics → поворот R (голова → камера) и сдвиг t. Масштаб t — средняя каноническая голова.
2. Глубина точки глаз — три оценки:
   - iris: `Z = f·iris_diameter_m / d_px` (диаметр радужки почти одинаков у людей, 11.7 мм ± ~5%);
   - ipd:  `Z = ipd_m·|проекция оси X головы в px| / ipd_px` (межзрачковое; поворот головы и перспектива);
   - pnp:  Z центра глаз модели из решения PnP.
   `fused` — взвешенное среднее ln Z, вес 1/σ², σ² = (разброс между людьми)² + (шум px / размер px)²:
   на 1.5 м радужка ≈ 7 px и её вес падает, межзрачковое (~40 px) и PnP держат оценку.
3. Z сглаживается One Euro по ln Z; E = обратная проекция середины центров радужек на глубине Z;
   решение PnP масштабируется до этой глубины (t·Z/Z_pnp — проекция модели не меняется).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.config import FaceConfig, HeadPoseConfig
from src.contracts import CameraIntrinsics, FaceLandmarks, HeadPose
from src.face_topology import (
    CANONICAL_POINTS_M,
    EYE_CENTER_HEAD_M,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    PNP_LANDMARKS,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
)
from src.filters import OneEuroFilter
from src.geometry import PnPResult, backproject, normalize, solve_pnp, undistort_px

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

DEPTH_SOURCES: tuple[str, ...] = ("iris", "ipd", "pnp")

_MODEL_PTS: FloatArray = np.array([CANONICAL_POINTS_M[i] for i in PNP_LANDMARKS], dtype=np.float64)
_EYE_HEAD: FloatArray = np.array(EYE_CENTER_HEAD_M, dtype=np.float64)
_FORWARD_HEAD: FloatArray = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------- чистые функции


@dataclass(frozen=True, slots=True)
class DepthEstimate:
    """Одна оценка глубины точки глаз."""

    source: str
    """'iris' | 'ipd' | 'pnp'."""
    z_m: float
    size_px: float | None
    """Размер в пикселях, по которому получена оценка (для веса); None — без пиксельного шума (pnp)."""


def iris_diameter_px(px: NDArray[np.floating], ring: Sequence[int]) -> float:
    """Диаметр радужки по 4 точкам контура (по кругу): максимум из двух диаметров.

    Поворот глаза/головы сжимает проекцию радужки только поперёк оси поворота, поэтому больший диаметр
    ближе к истинному.
    """
    p = np.asarray(px, dtype=np.float64)[list(ring), :2]
    return float(max(np.linalg.norm(p[0] - p[2]), np.linalg.norm(p[1] - p[3])))


def depth_from_iris(
    diameters_px: Sequence[float], f_px: float, iris_diameter_m: float, min_iris_px: float
) -> DepthEstimate | None:
    """Z по среднему диаметру радужек, которые не меньше `min_iris_px`. Ни одной → None."""
    good = [d for d in diameters_px if math.isfinite(d) and d >= min_iris_px and d > 0]
    if not good:
        return None
    d = float(np.mean(good))
    return DepthEstimate("iris", f_px * iris_diameter_m / d, d)


def depth_from_ipd(
    ipd_px: float, ipd_m: float, R: FloatArray, ray: tuple[float, float], fx: float, fy: float
) -> DepthEstimate | None:
    """Z середины между глазами по межзрачковому расстоянию в px с учётом поворота головы и перспективы.

    Ось X головы (от правого глаза к левому) в камере — d = R[:, 0]; середина между глазами лежит на луче
    (a, b) = ((u−cx)/fx, (v−cy)/fy). Проекция отрезка ipd_m·d в точке глубины Z (первый порядок):
    ipd_px = ipd_m/Z · hypot(fx·(dx − a·dz), fy·(dy − b·dz)). Вне оси камеры у повёрнутой головы глаза на
    разной глубине, и без члена a·dz оценка смещается (≈8% при yaw 25° и X/Z = 0.17).
    Голова почти в профиль (видимая доля < 0.3) или ipd_px ≤ 0 → None.
    """
    dx, dy, dz = (float(v) for v in R[:, 0])
    a, b = ray
    k_px = math.hypot(fx * (dx - a * dz), fy * (dy - b * dz))
    if not math.isfinite(ipd_px) or ipd_px <= 0 or k_px < 0.3 * min(fx, fy):
        return None
    return DepthEstimate("ipd", ipd_m * k_px / ipd_px, ipd_px)


def fuse_depths(estimates: Sequence[DepthEstimate], rel_sigma: Mapping[str, float], noise_px: float) -> float:
    """Взвешенное среднее ln Z: вес 1/σ², σ² = rel_sigma[src]² + (noise_px / size_px)². Пусто → ValueError."""
    if not estimates:
        raise ValueError("no depth estimates to fuse")
    num = den = 0.0
    for e in estimates:
        var = rel_sigma[e.source] ** 2
        if e.size_px is not None:
            var += (noise_px / e.size_px) ** 2
        w = 1.0 / var
        num += w * math.log(e.z_m)
        den += w
    return math.exp(num / den)


# --------------------------------------------------------------------------- оценщик


@dataclass(frozen=True, slots=True)
class PoseDebug:
    """Частные оценки последнего кадра — для HUD и логов (вне контракта)."""

    z_iris: float | None
    z_ipd: float | None
    z_pnp: float
    z_raw: float
    """Глубина до сглаживания."""
    z: float
    rms_px: float
    iris_px: float | None
    ipd_px: float


class PnPHeadPoseEstimator:
    """Реализует протокол `HeadPoseEstimator`. С состоянием (приближение PnP, сглаживание): один поток."""

    def __init__(self, face_cfg: FaceConfig, cfg: HeadPoseConfig) -> None:
        self._face_cfg = face_cfg
        self._cfg = cfg
        self._sigma = {
            "iris": cfg.depth_rel_sigma.iris,
            "ipd": cfg.depth_rel_sigma.ipd,
            "pnp": cfg.depth_rel_sigma.pnp,
        }
        self._z_filter = OneEuroFilter(cfg.smoothing.min_cutoff, cfg.smoothing.beta)
        self._prev: PnPResult | None = None
        self._last_ts: float | None = None
        self.last_debug: PoseDebug | None = None

    def reset(self) -> None:
        self._z_filter.reset()
        self._prev = None
        self._last_ts = None
        self.last_debug = None

    def estimate(self, face: FaceLandmarks, cam: CameraIntrinsics) -> HeadPose | None:
        if self._last_ts is not None and not (0.0 <= face.ts - self._last_ts <= self._cfg.reset_after_s):
            self.reset()

        lm = np.asarray(face.landmarks_px, dtype=np.float64)
        img = undistort_px(lm[list(PNP_LANDMARKS), :2], cam)
        pnp = solve_pnp(_MODEL_PTS, img, cam, init=self._prev)
        if pnp is None:
            self.reset()
            return None
        span = img.max(axis=0) - img.min(axis=0)
        face_px = float(math.hypot(span[0], span[1]))
        if face_px <= 0 or pnp.rms_px / face_px > self._cfg.max_reproj_rel:
            log.debug("head pose rejected: rms %.2f px on face %.0f px", pnp.rms_px, face_px)
            self.reset()
            return None
        self._prev = pnp
        self._last_ts = face.ts

        # Радужки: центры и диаметры (контур — тоже через undistort, по отдельности для каждого глаза).
        centers = undistort_px(lm[[RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER], :2], cam)
        diameters = [
            iris_diameter_px(undistort_px(lm[list(ring), :2], cam), range(4))
            for ring in (RIGHT_IRIS, LEFT_IRIS)
        ]
        ipd_px = float(np.linalg.norm(centers[1] - centers[0]))
        f_px = (cam.fx + cam.fy) / 2.0

        z_pnp = float((pnp.R @ _EYE_HEAD + pnp.t)[2])
        est_iris = depth_from_iris(diameters, f_px, self._face_cfg.iris_diameter_m, self._cfg.min_iris_px)
        mid = centers.mean(axis=0)
        ray = ((mid[0] - cam.cx) / cam.fx, (mid[1] - cam.cy) / cam.fy)
        est_ipd = depth_from_ipd(ipd_px, self._face_cfg.ipd_m, pnp.R, ray, cam.fx, cam.fy)
        estimates = [e for e in (est_iris, est_ipd, DepthEstimate("pnp", z_pnp, None)) if e is not None]

        source = self._cfg.depth_method
        chosen = [e for e in estimates if e.source == source]
        if source == "fused" or not chosen:
            chosen, source = estimates, ("fused" if len(estimates) > 1 else estimates[0].source)
        z_raw = fuse_depths(chosen, self._sigma, self._cfg.landmark_noise_px)
        z = math.exp(self._z_filter(math.log(z_raw), face.ts))

        E = backproject(mid[0], mid[1], z, cam)
        t = pnp.t * (z / z_pnp)
        forward = normalize(pnp.R @ _FORWARD_HEAD)
        self.last_debug = PoseDebug(
            z_iris=est_iris.z_m if est_iris else None,
            z_ipd=est_ipd.z_m if est_ipd else None,
            z_pnp=z_pnp,
            z_raw=z_raw,
            z=z,
            rms_px=pnp.rms_px,
            iris_px=est_iris.size_px if est_iris else None,
            ipd_px=ipd_px,
        )
        return HeadPose(
            frame_idx=face.frame_idx,
            ts=face.ts,
            R=pnp.R.copy(),
            t=t,
            eye_center=E,
            forward=forward,
            depth_source=source,
        )
