"""3D-математика (этап 3, расширяется на этапе 7): углы, проекции, PnP. Без окон OpenCV и без mediapipe.

Система координат камеры — OpenCV: X вправо, Y вниз, Z вперёд; метры. Углы в интерфейсах — градусы.
Пиксели здесь — идеальный пинхол (без дисторсии): точки с дисторсией сначала через `undistort_px`.

Эйлер (ZYX): `R = Rz(roll)·Ry(yaw)·Rx(pitch)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.contracts import CameraIntrinsics, Mat3, Vec3

FloatArray = NDArray[np.float64]

FACING_CAMERA: Mat3 = np.diag([1.0, -1.0, -1.0])
"""Поворот голова → камера, когда лицо (система канонической модели) смотрит прямо в камеру."""

_EPS = 1e-12


# --------------------------------------------------------------------------- векторы и углы


def normalize(v: ArrayLike) -> FloatArray:
    """Единичный вектор той же формы. Нулевой (или не конечный) → ValueError."""
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n < _EPS:
        raise ValueError(f"cannot normalize vector {a!r}")
    return a / n


def angle_between_deg(a: ArrayLike, b: ArrayLike) -> float:
    """Угол между векторами, градусы [0, 180]. Нулевой вектор → ValueError."""
    ua, ub = normalize(a), normalize(b)
    return math.degrees(math.acos(float(np.clip(np.dot(ua, ub), -1.0, 1.0))))


# --------------------------------------------------------------------------- проекции


def project(P: ArrayLike, cam: CameraIntrinsics) -> FloatArray:
    """3D-точки (…, 3) в координатах камеры → пиксели (…, 2), пинхол без дисторсии. Z должна быть > 0."""
    p = np.asarray(P, dtype=np.float64)
    z = p[..., 2]
    u = cam.fx * p[..., 0] / z + cam.cx
    v = cam.fy * p[..., 1] / z + cam.cy
    return np.stack([u, v], axis=-1)


def backproject(u: ArrayLike, v: ArrayLike, Z: ArrayLike, cam: CameraIntrinsics) -> FloatArray:
    """Пиксель (u, v) + глубина Z (м, вдоль оси камеры) → 3D-точка (…, 3). Обратна `project`."""
    uu, vv, zz = (np.asarray(x, dtype=np.float64) for x in (u, v, Z))
    x = (uu - cam.cx) / cam.fx * zz
    y = (vv - cam.cy) / cam.fy * zz
    return np.stack(np.broadcast_arrays(x, y, zz), axis=-1)


def undistort_px(points: ArrayLike, cam: CameraIntrinsics) -> FloatArray:
    """Пиксели (N, 2) с дисторсией камеры → пиксели идеального пинхола с той же K. Без дисторсии — копия."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not cam.dist or not any(cam.dist):
        return pts.copy()
    out = cv2.undistortPoints(pts.reshape(-1, 1, 2), cam.K, cam.dist_coeffs, P=cam.K)
    return out.reshape(-1, 2).astype(np.float64)


# --------------------------------------------------------------------------- PnP


@dataclass(frozen=True, slots=True, eq=False)
class PnPResult:
    R: Mat3
    """Поворот модель → камера."""
    t: Vec3
    """Начало системы модели в координатах камеры, единицы модели (м)."""
    rvec: FloatArray
    rms_px: float
    """RMS ошибки репроекции, px."""


def solve_pnp(
    model_pts: ArrayLike,
    image_px: ArrayLike,
    cam: CameraIntrinsics,
    init: PnPResult | None = None,
) -> PnPResult | None:
    """Поза модели по соответствиям 3D (N, 3) ↔ пиксели (N, 2) без дисторсии (см. `undistort_px`).

    Холодный старт — `SOLVEPNP_SQPNP` (глобальный, без приближения). С `init` (поза прошлого кадра) —
    `SOLVEPNP_ITERATIVE` с этим приближением (стабильнее во времени); если он не сошёлся или дал модель за
    камерой — снова SQPNP. Нет решения → None.
    """
    obj = np.asarray(model_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(image_px, dtype=np.float64).reshape(-1, 2)
    if len(obj) != len(img) or len(obj) < 4:
        raise ValueError(f"need >= 4 matching points, got {len(obj)} model / {len(img)} image")
    if not np.all(np.isfinite(img)):
        return None
    K = cam.K
    no_dist = np.zeros(5, dtype=np.float64)

    def finish(ok: bool, rvec: FloatArray, tvec: FloatArray) -> PnPResult | None:
        if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)) or tvec[2, 0] <= 0:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, no_dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        R, _ = cv2.Rodrigues(rvec)
        return PnPResult(R=R, t=tvec.reshape(3).copy(), rvec=rvec.reshape(3).copy(), rms_px=rms)

    if init is not None:
        rvec0 = init.rvec.reshape(3, 1).astype(np.float64).copy()
        tvec0 = init.t.reshape(3, 1).astype(np.float64).copy()
        try:
            ok, rvec, tvec = cv2.solvePnP(
                obj, img, K, no_dist, rvec0, tvec0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
        except cv2.error:
            ok = False
        if ok and (res := finish(ok, rvec, tvec)) is not None:
            return res
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, no_dist, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    return finish(ok, rvec, tvec)


# --------------------------------------------------------------------------- углы Эйлера


def euler_to_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Mat3:
    """R = Rz(roll)·Ry(yaw)·Rx(pitch), градусы."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def rotation_to_euler_deg(R: ArrayLike) -> tuple[float, float, float]:
    """(yaw, pitch, roll) в градусах для R = Rz(roll)·Ry(yaw)·Rx(pitch). При |yaw| = 90° roll = 0."""
    m = np.asarray(R, dtype=np.float64)
    yaw = math.asin(float(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(math.cos(yaw)) > 1e-6:
        pitch = math.atan2(m[2, 1], m[2, 2])
        roll = math.atan2(m[1, 0], m[0, 0])
    else:  # gimbal lock
        pitch = math.atan2(-m[1, 2], m[1, 1])
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def head_angles_deg(R: ArrayLike) -> tuple[float, float, float]:
    """(yaw, pitch, roll) головы относительно «смотрит в камеру» (= 0, 0, 0), повороты вокруг осей камеры.

    yaw > 0 — голова повёрнута к своему правому плечу (forward уходит в −X камеры);
    pitch > 0 — голова опущена (forward уходит в +Y, вниз).
    """
    return rotation_to_euler_deg(np.asarray(R, dtype=np.float64) @ FACING_CAMERA)
