"""Синтетические лица для тестов взгляда (этап 4): каноническая модель + глазное яблоко, без mediapipe.

Голова в позе (R, t): P_cam = R·P_head + t. Глаз — сфера с центром в середине уголков + `offset_head`
(по умолчанию — значение из config.yaml, т. е. модель оценщика совпадает с «истиной»); центр
радужки — на сфере радиуса r_i в направлении точки фиксации, контур радужки — окружность диаметра d_iris
в плоскости, перпендикулярной направлению глаза.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.config import load_config
from src.contracts import CameraIntrinsics, FaceLandmarks, HeadPose
from src.face_topology import (
    CANONICAL_POINTS_M,
    EYE_CENTER_HEAD_M,
    LEFT_EYE_CORNERS,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    N_LANDMARKS,
    RIGHT_EYE_CORNERS,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
)
from src.geometry import FACING_CAMERA, backproject, euler_to_rotation, normalize, project

F = 1280 / (2 * math.tan(math.radians(35)))
CAM = CameraIntrinsics(fx=F, fy=F, cx=640.0, cy=360.0, width=1280, height=720)
IRIS_D_M = 0.0117
EYEBALL_R_M = 0.012
OFFSET_HEAD = np.array(
    load_config(Path(__file__).resolve().parents[1] / "config.yaml").gaze.eyeball_center_offset_m
)
EYE_HEAD = np.array(EYE_CENTER_HEAD_M)


def facing(yaw: float = 0, pitch: float = 0, roll: float = 0) -> np.ndarray:
    """Поворот головы: (0, 0, 0) — лицом в камеру; углы как в `geometry.head_angles_deg`."""
    return euler_to_rotation(yaw, pitch, roll) @ FACING_CAMERA


def looking_at_camera(E: np.ndarray) -> np.ndarray:
    """Поворот головы из точки E лицом точно на камеру."""
    d = -E / np.linalg.norm(E)
    return facing(yaw=math.degrees(math.atan2(-d[0], -d[2])), pitch=math.degrees(math.asin(d[1])))


def t_for_eye_at(R: np.ndarray, E: np.ndarray) -> np.ndarray:
    """t, при котором точка между глазами модели (EYE_CENTER_HEAD_M) оказывается в E."""
    return E - R @ EYE_HEAD


def _corner_mid(corners: tuple[int, int]) -> np.ndarray:
    return (np.array(CANONICAL_POINTS_M[corners[0]]) + np.array(CANONICAL_POINTS_M[corners[1]])) / 2


def eyeball_centers_cam(
    R: np.ndarray, t: np.ndarray, offset_head: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    off = OFFSET_HEAD if offset_head is None else np.asarray(offset_head, dtype=np.float64)
    return {
        name: R @ (_corner_mid(corners) + off) + t
        for name, corners in (("right", RIGHT_EYE_CORNERS), ("left", LEFT_EYE_CORNERS))
    }


def synth_gaze_face(
    R: np.ndarray,
    t: np.ndarray,
    target: np.ndarray,
    *,
    ts: float = 0.0,
    idx: int = 0,
    noise_px: float = 0.0,
    rng: np.random.Generator | None = None,
    blink: float = 0.0,
    is_blink: bool = False,
    offset_head: np.ndarray | None = None,
) -> FaceLandmarks:
    """FaceLandmarks: голова в позе (R, t), оба глаза смотрят в точку `target` (камера, м).

    `offset_head` — истинный центр глаза от середины уголков (система головы); None — `OFFSET_HEAD`.
    """
    r_i = math.sqrt(EYEBALL_R_M**2 - (IRIS_D_M / 2) ** 2)
    pts: dict[int, np.ndarray] = {i: R @ np.array(p) + t for i, p in CANONICAL_POINTS_M.items()}
    centers = eyeball_centers_cam(R, t, offset_head)
    for name, center_idx, ring in (
        ("right", RIGHT_IRIS_CENTER, RIGHT_IRIS),
        ("left", LEFT_IRIS_CENTER, LEFT_IRIS),
    ):
        c = centers[name]
        d = normalize(target - c)
        iris = c + r_i * d
        pts[center_idx] = iris
        u = normalize(np.cross(d, R[:, 1]))
        v = np.cross(d, u)
        for k, (a, b) in zip(ring, ((1, 0), (0, 1), (-1, 0), (0, -1)), strict=True):
            pts[k] = iris + IRIS_D_M / 2 * (a * u + b * v)
    ids = list(pts)
    uv = project(np.array([pts[i] for i in ids]), CAM)
    if noise_px:
        uv = uv + (rng or np.random.default_rng(0)).normal(0, noise_px, uv.shape)
    lm = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    lm[ids, :2] = uv
    return FaceLandmarks(
        frame_idx=idx,
        ts=ts,
        landmarks_px=lm,
        bbox_px=(0.0, 0.0, 1.0, 1.0),
        blink_left=blink,
        blink_right=blink,
        is_blink=is_blink,
    )


def exact_pose(face: FaceLandmarks, R: np.ndarray, t: np.ndarray) -> HeadPose:
    """Точная поза, как её строит этап 3: E — середина центров радужек на глубине точки между глазами."""
    z = float((R @ EYE_HEAD + t)[2])
    lm = face.landmarks_px
    mid = (lm[RIGHT_IRIS_CENTER, :2].astype(np.float64) + lm[LEFT_IRIS_CENTER, :2]) / 2
    return HeadPose(
        frame_idx=face.frame_idx,
        ts=face.ts,
        R=R.copy(),
        t=t.copy(),
        eye_center=backproject(mid[0], mid[1], z, CAM),
        forward=R @ np.array([0.0, 0.0, 1.0]),
        depth_source="fused",
    )
