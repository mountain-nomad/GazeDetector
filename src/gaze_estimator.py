"""Этап 4: 3D-вектор взгляда G (FR-3). Без mediapipe.

    est = GeometricGazeEstimator(cfg.gaze, cfg.face, reset_after_s=cfg.head_pose.reset_after_s)
    est.set_camera(cam)               # intrinsics кадра (протокол estimate(face, pose) их не передаёт)
    gaze = est.estimate(face, pose)   # GazeObs; или est.estimate(face, pose, cam=cam)

Модель глазного яблока в системе головы, привязанная к наблюдаемым уголкам глаза (docs/stage_4/PLAN.md §3).
Для каждого глаза:
1. M — середина уголков: пиксель середины уголков, обратно спроецированный на глубину этой точки модели
   (из E и R позы). Латерально M привязана к точкам этого кадра, а не к PnP-модели.
2. Центр глазного яблока c = M + R·eyeball_center_offset_m.
3. Центр радужки (лимба) — на сфере радиуса r_i = sqrt(R_eye² − (d_iris/2)²) вокруг c: луч камеры через
   пиксель центра радужки ∩ сфера → P. eye_dir = Rᵀ·normalize(P − c) — направление глаза в системе головы.
Чистое 2D-смещение радужки относительно уголков при повороте головы ошибалось бы на 15–20° (радужка на
~5 мм впереди линии уголков — параллакс); в 3D он учитывается сам.

Два глаза усредняются с весами (ширина глаза в px, моргание каждого глаза), углы глаза калибруются
(`yaw' = gain·yaw + offset`), G = R·dir', затем One Euro по вектору G. При моргании радужка не
используется: держится последнее направление глаза относительно головы, голова отслеживается.

Углы глаза — знаки как у `geometry.head_angles_deg`: yaw > 0 — к правому плечу человека (−X головы),
pitch > 0 — вниз (−Y головы). Для малых углов «взгляд ≈ голова + глаз».

Центр глаза (`eyeball_center_offset_m`) — главный источник систематической ошибки: 1 мм поперёк взгляда
≈ 5.5° (r_i ≈ 10.5 мм). Смещение по Y головы индивидуально и переопределяется файлом калибровки (этап 9).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from src.config import FaceConfig, GazeConfig
from src.contracts import CameraIntrinsics, FaceLandmarks, GazeObs, HeadPose, Vec3
from src.face_topology import (
    CANONICAL_POINTS_M,
    EYE_CENTER_HEAD_M,
    LEFT_EYE_CORNERS,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_CORNERS,
    RIGHT_IRIS_CENTER,
)
from src.filters import OneEuroFilter
from src.geometry import FACING_CAMERA, backproject, normalize, undistort_px

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

EYE_YAW_LIMIT_DEG = 50.0
EYE_PITCH_LIMIT_DEG = 40.0
MISS_WEIGHT = 0.5
"""Множитель веса глаза, если луч на центр радужки прошёл мимо сферы глаза."""

_EYE_HEAD: FloatArray = np.array(EYE_CENTER_HEAD_M, dtype=np.float64)
_STRAIGHT: FloatArray = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True, slots=True)
class _EyeSpec:
    name: str
    corners: tuple[int, int]
    iris_center: int
    corner_mid_head: FloatArray


def _corner_mid(corners: tuple[int, int]) -> FloatArray:
    return (np.array(CANONICAL_POINTS_M[corners[0]]) + np.array(CANONICAL_POINTS_M[corners[1]])) / 2.0


_EYES: tuple[_EyeSpec, ...] = (
    _EyeSpec("right", RIGHT_EYE_CORNERS, RIGHT_IRIS_CENTER, _corner_mid(RIGHT_EYE_CORNERS)),
    _EyeSpec("left", LEFT_EYE_CORNERS, LEFT_IRIS_CENTER, _corner_mid(LEFT_EYE_CORNERS)),
)


# --------------------------------------------------------------------------- чистые функции


def ray_sphere_near(ray: ArrayLike, center: ArrayLike, radius: float) -> tuple[FloatArray, bool]:
    """Ближняя к камере точка пересечения луча из начала координат со сферой.

    `ray` — направление луча (нормируется). Луч мимо сферы → ближайшая к центру точка луча и `miss=True`.
    """
    d = normalize(ray)
    c = np.asarray(center, dtype=np.float64)
    b = float(d @ c)
    disc = b * b - (float(c @ c) - radius * radius)
    if disc < 0.0:
        return d * b, True
    return d * (b - math.sqrt(disc)), False


def eye_angles_deg(d: ArrayLike) -> tuple[float, float]:
    """(yaw, pitch) направления в системе головы: yaw > 0 — к правому плечу (−X), pitch > 0 — вниз (−Y)."""
    x, y, z = (float(v) for v in np.asarray(d, dtype=np.float64))
    return math.degrees(math.atan2(-x, z)), math.degrees(math.atan2(-y, math.hypot(x, z)))


def dir_from_angles_deg(yaw_deg: float, pitch_deg: float) -> FloatArray:
    """Единичное направление в системе головы по (yaw, pitch) глаза. Обратна `eye_angles_deg`."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([-math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)])


def signed_gaze_error_deg(G: ArrayLike, to_target: ArrayLike) -> tuple[float, float]:
    """Ошибка (yaw, pitch) направления G относительно направления на цель, в градусах, со знаком.

    Углы — в системе «лицом в камеру» (`FACING_CAMERA`), знаки как у углов глаза: yaw > 0 — G правее цели
    по плечу человека (−X камеры), pitch > 0 — G ниже цели (+Y камеры). Не зависит от позы головы.
    Один общий угол `angle(G, to_target)` скрывает смену знака — для отладки нужны обе оси.
    """
    F = np.asarray(FACING_CAMERA, dtype=np.float64)
    gy, gp = eye_angles_deg(F.T @ normalize(G))
    ty, tp = eye_angles_deg(F.T @ normalize(to_target))
    dy = (gy - ty + 180.0) % 360.0 - 180.0
    return dy, gp - tp


def iris_sphere_radius(eyeball_radius_m: float, iris_diameter_m: float) -> float:
    """Расстояние от центра глазного яблока до центра лимба: sqrt(R² − (d/2)²)."""
    r2 = eyeball_radius_m**2 - (iris_diameter_m / 2.0) ** 2
    if r2 <= 0:
        raise ValueError(
            f"eyeball radius {eyeball_radius_m} m must exceed iris radius {iris_diameter_m / 2.0} m"
        )
    return math.sqrt(r2)


# --------------------------------------------------------------------------- калибровка


@dataclass(frozen=True, slots=True)
class GazeCalibration:
    """Калибровка: углы глаза `yaw' = yaw_gain·yaw + yaw_offset_deg` (так же для pitch) и центр глаза.

    `eyeball_center_offset_m` — центр глазного яблока от середины уголков (система головы, м); None — из
    конфига (`gaze.eyeball_center_offset_m`). Вертикальная компонента индивидуальна — её уточняет этап 9.
    """

    yaw_gain: float = 1.0
    pitch_gain: float = 1.0
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    eyeball_center_offset_m: tuple[float, float, float] | None = None

    @classmethod
    def from_config(cls, cfg: GazeConfig) -> GazeCalibration:
        return cls(
            yaw_gain=cfg.eye_gain.yaw,
            pitch_gain=cfg.eye_gain.pitch,
            yaw_offset_deg=cfg.eye_offset_deg.yaw,
            pitch_offset_deg=cfg.eye_offset_deg.pitch,
        )

    def apply(self, yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
        yaw = self.yaw_gain * yaw_deg + self.yaw_offset_deg
        pitch = self.pitch_gain * pitch_deg + self.pitch_offset_deg
        return (
            float(np.clip(yaw, -EYE_YAW_LIMIT_DEG, EYE_YAW_LIMIT_DEG)),
            float(np.clip(pitch, -EYE_PITCH_LIMIT_DEG, EYE_PITCH_LIMIT_DEG)),
        )


_CALIBRATION_KEYS: tuple[str, ...] = ("yaw_gain", "pitch_gain", "yaw_offset_deg", "pitch_offset_deg")
_OFFSET_KEY = "eyeball_center_offset_m"
_OFFSET_LIMIT_M = 0.05


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def load_gaze_calibration(path: str | Path, default: GazeCalibration) -> GazeCalibration:
    """Калибровка из YAML (`yaw_gain`, `pitch_gain`, `yaw_offset_deg`, `pitch_offset_deg`,
    `eyeball_center_offset_m: [x, y, z]` — все необязательны, отсутствующие берутся из `default`).
    Нет файла или он битый → warning и `default`. Формат — предложение для этапа 9: калибровка может
    добавлять свои ключи (лишние ключи — warning, не ошибка).
    """
    p = Path(path)
    try:
        data: Any = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        log.warning("gaze calibration %s not loaded (%s): using config values", p, e)
        return default
    if not isinstance(data, Mapping):
        log.warning("gaze calibration %s: expected a mapping, using config values", p)
        return default
    values: dict[str, Any] = {}
    for key, value in data.items():
        if key == _OFFSET_KEY:
            if (
                not isinstance(value, list | tuple)
                or len(value) != 3
                or not all(_is_number(v) and abs(v) <= _OFFSET_LIMIT_M for v in value)
            ):
                log.warning(
                    "gaze calibration %s: %s=%r is not [x, y, z] within ±%.2f m, using config values",
                    p,
                    key,
                    value,
                    _OFFSET_LIMIT_M,
                )
                return default
            values[key] = tuple(float(v) for v in value)
            continue
        if key not in _CALIBRATION_KEYS:
            log.warning("gaze calibration %s: unknown key %r ignored", p, key)
            continue
        if not _is_number(value):
            log.warning("gaze calibration %s: %s=%r is not a number, using config values", p, key, value)
            return default
        values[str(key)] = float(value)
    cal = replace(default, **values)
    log.info("gaze calibration loaded from %s: %s", p, cal)
    return cal


# --------------------------------------------------------------------------- оценщик


@dataclass(frozen=True, slots=True)
class EyeDebug:
    """Один глаз последнего кадра (вне контракта: HUD, оверлей, отладка)."""

    name: str
    """'right' | 'left' — глаз человека."""
    width_px: float
    weight: float
    miss: bool
    yaw_deg: float
    """Угол глаза относительно головы до калибровки."""
    pitch_deg: float
    iris_3d: Vec3
    """Центр радужки P в камере, м."""
    dir_cam: Vec3
    """Направление этого глаза в камере (до калибровки)."""


@dataclass(frozen=True, slots=True)
class GazeDebug:
    eyes: tuple[EyeDebug, ...]
    """Использованные глаза (пусто при моргании)."""
    raw_yaw_deg: float | None
    """Циклопические углы глаза до калибровки; None — радужки не использовались."""
    raw_pitch_deg: float | None
    held: bool
    """Направление глаза взято из прошлых кадров (моргание / нет пригодных глаз)."""


class GeometricGazeEstimator:
    """Реализует протокол `GazeEstimator`. С состоянием (сглаживание, последний взгляд): один поток."""

    def __init__(
        self,
        cfg: GazeConfig,
        face_cfg: FaceConfig,
        reset_after_s: float,
        calibration: GazeCalibration | None = None,
        cam: CameraIntrinsics | None = None,
    ) -> None:
        self._cfg = cfg
        self._cam = cam
        self._r_iris = iris_sphere_radius(cfg.eyeball_radius_m, face_cfg.iris_diameter_m)
        self._reset_after_s = reset_after_s
        self._calibration = calibration if calibration is not None else GazeCalibration.from_config(cfg)
        self._offset_head = self._offset_for(self._calibration)
        self._filter: OneEuroFilter | None = (
            OneEuroFilter(cfg.smoothing.min_cutoff, cfg.smoothing.beta)
            if cfg.smoothing.type == "one_euro"
            else None
        )
        self._last_dir_head: FloatArray | None = None
        """Последнее калиброванное направление глаза в системе головы (для моргания)."""
        self._last_ts: float | None = None
        self.last_debug: GazeDebug | None = None

    @property
    def calibration(self) -> GazeCalibration:
        return self._calibration

    def set_camera(self, cam: CameraIntrinsics) -> None:
        """Intrinsics по фактическому размеру кадра (те же, что у позы головы)."""
        self._cam = cam

    @property
    def eyeball_center_offset_m(self) -> tuple[float, float, float]:
        """Действующий центр глаза от середины уголков (система головы, м): калибровка или конфиг."""
        x, y, z = (float(v) for v in self._offset_head)
        return x, y, z

    def _offset_for(self, calibration: GazeCalibration) -> FloatArray:
        offset = calibration.eyeball_center_offset_m
        return np.array(offset if offset is not None else self._cfg.eyeball_center_offset_m, dtype=np.float64)

    def set_calibration(self, calibration: GazeCalibration) -> None:
        self._calibration = calibration
        self._offset_head = self._offset_for(calibration)
        self.reset()

    def reset(self) -> None:
        if self._filter is not None:
            self._filter.reset()
        self._last_dir_head = None
        self._last_ts = None
        self.last_debug = None

    def estimate(self, face: FaceLandmarks, pose: HeadPose, cam: CameraIntrinsics | None = None) -> GazeObs:
        """G для кадра. `cam` — intrinsics кадра (запоминаются); без них нужен `set_camera`."""
        if cam is not None:
            self._cam = cam
        if self._cam is None:
            raise RuntimeError("camera intrinsics not set: call set_camera(cam) or pass cam=")
        if self._last_ts is not None and not (0.0 <= face.ts - self._last_ts <= self._reset_after_s):
            self.reset()
        self._last_ts = face.ts
        R = np.asarray(pose.R, dtype=np.float64)

        eyes: list[EyeDebug] = []
        raw_angles: tuple[float, float] | None = None
        confidence = 0.0
        if not face.is_blink:
            eyes = self._eyes(face, pose, R, self._cam)
            total = sum(e.weight for e in eyes)
            if total > 0:
                d_cam = sum(e.weight * e.dir_cam for e in eyes)
                raw_angles = eye_angles_deg(R.T @ normalize(d_cam))
                confidence = total / len(_EYES)

        held = raw_angles is None
        if raw_angles is not None:
            dir_head = dir_from_angles_deg(*self._calibration.apply(*raw_angles))
            self._last_dir_head = dir_head
        elif self._last_dir_head is not None:
            dir_head = self._last_dir_head
        else:
            dir_head = _STRAIGHT

        g_raw = R @ dir_head
        G = normalize(self._filter(g_raw, face.ts)) if self._filter is not None else g_raw
        yaw, pitch = eye_angles_deg(dir_head)
        self.last_debug = GazeDebug(
            eyes=tuple(eyes),
            raw_yaw_deg=raw_angles[0] if raw_angles else None,
            raw_pitch_deg=raw_angles[1] if raw_angles else None,
            held=held,
        )
        return GazeObs(
            frame_idx=face.frame_idx,
            ts=face.ts,
            E=np.asarray(pose.eye_center, dtype=np.float64).copy(),
            G=G,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            is_blink=face.is_blink,
            eye_yaw_deg=yaw,
            eye_pitch_deg=pitch,
        )

    def _eyes(
        self, face: FaceLandmarks, pose: HeadPose, R: FloatArray, cam: CameraIntrinsics
    ) -> list[EyeDebug]:
        """Направление каждого пригодного глаза по модели глазного яблока."""
        lm = np.asarray(face.landmarks_px, dtype=np.float64)
        E = np.asarray(pose.eye_center, dtype=np.float64)
        blink = {"right": face.blink_right, "left": face.blink_left}
        out: list[EyeDebug] = []
        for eye in _EYES:
            pts = undistort_px(lm[[eye.corners[0], eye.corners[1], eye.iris_center], :2], cam)
            if not np.all(np.isfinite(pts)):
                continue
            width_px = float(np.linalg.norm(pts[0] - pts[1]))
            w_size = float(np.clip(width_px / self._cfg.min_eye_width_px - 1.0, 0.0, 1.0))
            w_open = float(np.clip(1.0 - blink[eye.name], 0.0, 1.0))
            if w_size <= 0.0 or w_open <= 0.0:
                continue
            m_px = (pts[0] + pts[1]) / 2.0
            z_m = float(E[2] + (R @ (eye.corner_mid_head - _EYE_HEAD))[2])
            if z_m <= 0:
                continue
            M = backproject(m_px[0], m_px[1], z_m, cam)
            c = M + R @ self._offset_head
            ray = backproject(pts[2, 0], pts[2, 1], 1.0, cam)
            P, miss = ray_sphere_near(ray, c, self._r_iris)
            dir_cam = normalize(P - c)
            yaw, pitch = eye_angles_deg(R.T @ dir_cam)
            out.append(
                EyeDebug(
                    name=eye.name,
                    width_px=width_px,
                    weight=w_size * w_open * (MISS_WEIGHT if miss else 1.0),
                    miss=miss,
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    iris_3d=P,
                    dir_cam=dir_cam,
                )
            )
        return out
