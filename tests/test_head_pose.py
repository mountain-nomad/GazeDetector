"""Тесты этапа 3: PnPHeadPoseEstimator и оценки глубины на синтетических лицах (без mediapipe)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.contracts import CameraIntrinsics, FaceLandmarks
from src.face_topology import (
    CANONICAL_POINTS_M,
    EYE_CENTER_HEAD_M,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    N_LANDMARKS,
    PNP_LANDMARKS,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
)
from src.filters import OneEuroFilter
from src.geometry import FACING_CAMERA, angle_between_deg, euler_to_rotation, project
from src.head_pose import (
    DepthEstimate,
    PnPHeadPoseEstimator,
    depth_from_ipd,
    depth_from_iris,
    fuse_depths,
    iris_diameter_px,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
F = 1280 / (2 * math.tan(math.radians(35)))
CAM = CameraIntrinsics(fx=F, fy=F, cx=640.0, cy=360.0, width=1280, height=720)
SIGMA = {"iris": 0.05, "ipd": 0.07, "pnp": 0.12}


def eye_mid(a: int, b: int) -> np.ndarray:
    return (np.array(CANONICAL_POINTS_M[a]) + np.array(CANONICAL_POINTS_M[b])) / 2


def synth_face(
    R: np.ndarray,
    t: np.ndarray,
    *,
    ts: float = 0.0,
    idx: int = 0,
    scale: float = 1.0,
    iris_d_m: float = 0.0117,
    noise_px: float = 0.0,
    rng: np.random.Generator | None = None,
) -> FaceLandmarks:
    """FaceLandmarks из канонической модели (масштаб `scale`) в позе R, t; радужки — окружности iris_d_m."""
    lm = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    head: dict[int, np.ndarray] = {i: np.array(p) * scale for i, p in CANONICAL_POINTS_M.items()}
    r = iris_d_m / 2
    for center, ring, mid in (
        (RIGHT_IRIS_CENTER, RIGHT_IRIS, eye_mid(33, 133) * scale),
        (LEFT_IRIS_CENTER, LEFT_IRIS, eye_mid(263, 362) * scale),
    ):
        head[center] = mid
        for k, (dx, dy) in zip(ring, ((r, 0), (0, r), (-r, 0), (0, -r)), strict=True):
            head[k] = mid + np.array([dx, dy, 0.0])
    ids = list(head)
    pts = np.array([head[i] for i in ids]) @ R.T + t
    uv = project(pts, CAM)
    if noise_px:
        uv = uv + (rng or np.random.default_rng(0)).normal(0, noise_px, uv.shape)
    lm[ids, :2] = uv
    return FaceLandmarks(
        frame_idx=idx,
        ts=ts,
        landmarks_px=lm,
        bbox_px=(0.0, 0.0, 1.0, 1.0),
        blink_left=0.0,
        blink_right=0.0,
        is_blink=False,
    )


def facing(yaw: float = 0, pitch: float = 0, roll: float = 0) -> np.ndarray:
    return euler_to_rotation(yaw, pitch, roll) @ FACING_CAMERA


def looking_at_camera(E: np.ndarray) -> np.ndarray:
    """Поворот головы из точки E лицом точно на камеру: R·(0,0,1) = −E/|E|, без наклона вбок."""
    d = -E / np.linalg.norm(E)
    return facing(yaw=math.degrees(math.atan2(-d[0], -d[2])), pitch=math.degrees(math.asin(d[1])))


def t_for_eye_at(R: np.ndarray, E: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """t, при котором центр глаз модели оказывается в точке E камеры."""
    return E - R @ (np.array(EYE_CENTER_HEAD_M) * scale)


def new_est(**hp: object) -> PnPHeadPoseEstimator:
    return PnPHeadPoseEstimator(CFG.face, replace(CFG.head_pose, **hp))


# --------------------------------------------------------------------------- оценщик


@pytest.mark.parametrize("z", [0.5, 1.0, 1.5])
def test_facing_camera_depth_and_forward(z: float) -> None:
    E_true = np.array([0.05, -0.03, z])
    R = looking_at_camera(E_true)
    pose = new_est().estimate(synth_face(R, t_for_eye_at(R, E_true)), CAM)
    assert pose is not None
    assert pose.depth_source == "fused"
    np.testing.assert_allclose(pose.eye_center, E_true, rtol=0.03, atol=0.002)
    # DoD: смотрит в камеру → angle(forward, −E) < 10° (на синтетике — < 1°)
    assert angle_between_deg(pose.forward, -pose.eye_center) < 1.0
    np.testing.assert_allclose(pose.R, R, atol=1e-3)
    # контракт: R·EYE_CENTER + t ≈ E (t масштабирован под итоговую глубину)
    np.testing.assert_allclose(pose.R @ np.array(EYE_CENTER_HEAD_M) + pose.t, pose.eye_center, atol=0.01)


def test_turned_head_forward_and_depth() -> None:
    R = facing(yaw=30, pitch=-15, roll=5)
    E_true = np.array([-0.1, 0.05, 0.9])
    pose = new_est().estimate(synth_face(R, t_for_eye_at(R, E_true)), CAM)
    assert pose is not None
    assert angle_between_deg(pose.forward, R @ [0, 0, 1]) < 0.5
    # радужки синтетики лежат в плоскости лица: сжатие по диагонали (yaw+pitch) завышает iris-оценку на
    # ~3.5%, fused смягчает. В жизни глаза обычно повёрнуты к цели, и сжатие меньше.
    assert pose.eye_center[2] == pytest.approx(0.9, rel=0.05)
    assert angle_between_deg(pose.forward, -pose.eye_center) > 20


def test_big_head_iris_and_ipd_outvote_pnp() -> None:
    """Голова на 15% крупнее канонической: PnP ошибается на 15%, радужка — нет; fused ближе к правде."""
    R, E_true = facing(), np.array([0.0, 0.0, 0.8])
    # IPD у такой головы тоже на 15% больше, поэтому ставим ipd_m под неё — проверяем вес iris vs pnp
    face = synth_face(R, t_for_eye_at(R, E_true, 1.15), scale=1.15)
    est = new_est(depth_method="fused")
    pose = est.estimate(face, CAM)
    assert pose is not None and est.last_debug is not None
    assert est.last_debug.z_pnp == pytest.approx(0.8 / 1.15, rel=0.01)
    assert est.last_debug.z_iris == pytest.approx(0.8, rel=0.01)
    assert abs(pose.eye_center[2] - 0.8) < abs(est.last_debug.z_pnp - 0.8)


@pytest.mark.parametrize("method", ["iris", "ipd", "pnp"])
def test_single_depth_method(method: str) -> None:
    R, E_true = facing(), np.array([0.0, 0.0, 1.0])
    pose = new_est(depth_method=method).estimate(synth_face(R, t_for_eye_at(R, E_true)), CAM)
    assert pose is not None
    assert pose.depth_source == method
    assert pose.eye_center[2] == pytest.approx(1.0, rel=0.02)


def test_iris_method_falls_back_when_iris_too_small() -> None:
    R, E_true = facing(), np.array([0.0, 0.0, 1.5])  # радужка ≈ 7 px
    est = new_est(depth_method="iris", min_iris_px=20.0)
    pose = est.estimate(synth_face(R, t_for_eye_at(R, E_true)), CAM)
    assert pose is not None
    assert pose.depth_source == "fused"
    assert est.last_debug is not None and est.last_debug.z_iris is None
    assert pose.eye_center[2] == pytest.approx(1.5, rel=0.03)


def test_noisy_far_face_within_tolerance() -> None:
    """1.5 м, шум 0.5 px на каждой точке, 60 кадров: сглаженная Z в пределах ±10%."""
    rng = np.random.default_rng(3)
    R, E_true = facing(), np.array([0.0, 0.1, 1.5])
    est = new_est()
    pose = None
    for k in range(60):
        pose = est.estimate(
            synth_face(R, t_for_eye_at(R, E_true), ts=k / 30, idx=k, noise_px=0.5, rng=rng), CAM
        )
        assert pose is not None
    assert pose is not None
    assert pose.eye_center[2] == pytest.approx(1.5, rel=0.10)
    assert angle_between_deg(pose.forward, -pose.eye_center) < 5.0


def test_garbage_landmarks_rejected() -> None:
    rng = np.random.default_rng(0)
    face = synth_face(facing(), np.array([0, 0, 0.6]))
    lm = face.landmarks_px.copy()
    lm[list(PNP_LANDMARKS), :2] = rng.uniform(300, 900, (len(PNP_LANDMARKS), 2))
    assert new_est().estimate(replace(face, landmarks_px=lm), CAM) is None


def test_smoothing_and_reset_after_gap() -> None:
    R = facing()
    est = new_est()
    est.estimate(synth_face(R, t_for_eye_at(R, np.array([0, 0, 0.6])), ts=0.0), CAM)
    # резкий скачок на 1.2 м через 33 мс — сглаживание не даёт дойти сразу
    p1 = est.estimate(synth_face(R, t_for_eye_at(R, np.array([0, 0, 1.2])), ts=0.033), CAM)
    assert p1 is not None and 0.6 < p1.eye_center[2] < 1.15
    # после паузы дольше reset_after_s — без сглаживания
    p2 = est.estimate(synth_face(R, t_for_eye_at(R, np.array([0, 0, 1.2])), ts=5.0), CAM)
    assert p2 is not None and p2.eye_center[2] == pytest.approx(1.2, rel=0.02)


# --------------------------------------------------------------------------- чистые функции


def test_iris_diameter_takes_larger_of_two() -> None:
    px = np.zeros((N_LANDMARKS, 3))
    px[list(RIGHT_IRIS), :2] = [(10, 0), (0, 3), (-10, 0), (0, -3)]  # сжатие по вертикали
    assert iris_diameter_px(px, RIGHT_IRIS) == pytest.approx(20.0)


def test_depth_from_iris() -> None:
    est = depth_from_iris([10.0, 12.0], 1000.0, 0.0117, 4.0)
    assert est is not None and est.z_m == pytest.approx(1000 * 0.0117 / 11.0)
    assert depth_from_iris([3.0, 2.0], 1000.0, 0.0117, 4.0) is None
    one = depth_from_iris([3.0, 10.0], 1000.0, 0.0117, 4.0)
    assert one is not None and one.size_px == 10.0


def test_depth_from_ipd_corrects_head_yaw() -> None:
    R = facing(yaw=40)
    est = depth_from_ipd(63.0 * math.cos(math.radians(40)), 0.063, R, (0.0, 0.0), 1000.0, 1000.0)
    assert est is not None and est.z_m == pytest.approx(1.0, rel=1e-6)
    assert depth_from_ipd(10.0, 0.063, facing(yaw=85), (0.0, 0.0), 1000.0, 1000.0) is None
    assert depth_from_ipd(0.0, 0.063, R, (0.0, 0.0), 1000.0, 1000.0) is None


@pytest.mark.parametrize(("yaw", "x"), [(25, 0.1), (-25, 0.1), (30, -0.2), (0, 0.25)])
def test_depth_from_ipd_off_axis_turned_head(yaw: float, x: float) -> None:
    """Голова вне оси камеры и повёрнута: глаза на разной глубине — перспектива учтена (±1%)."""
    R = facing(yaw=yaw, pitch=-10, roll=5)
    E = np.array([x, 0.05, 0.6])
    eyes = [E + s * 0.0315 * R[:, 0] for s in (-1, 1)]
    uv = project(np.array(eyes), CAM)
    mid = uv.mean(axis=0)
    ray = ((mid[0] - CAM.cx) / CAM.fx, (mid[1] - CAM.cy) / CAM.fy)
    est = depth_from_ipd(float(np.linalg.norm(uv[1] - uv[0])), 0.063, R, ray, CAM.fx, CAM.fy)
    assert est is not None and est.z_m == pytest.approx(0.6, rel=0.01)


def test_fuse_depths_weights() -> None:
    same = [DepthEstimate("iris", 1.0, 20.0), DepthEstimate("pnp", 1.0, None)]
    assert fuse_depths(same, SIGMA, 0.7) == pytest.approx(1.0)
    # крупная радужка (60 px) доминирует над pnp; мелкая (5 px) — нет
    big = fuse_depths([DepthEstimate("iris", 1.0, 60.0), DepthEstimate("pnp", 1.3, None)], SIGMA, 0.7)
    small = fuse_depths([DepthEstimate("iris", 1.0, 5.0), DepthEstimate("pnp", 1.3, None)], SIGMA, 0.7)
    assert 1.0 < big < 1.1 < small < 1.3
    assert fuse_depths([DepthEstimate("ipd", 0.8, 40.0)], SIGMA, 0.7) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        fuse_depths([], SIGMA, 0.7)


def test_one_euro_filter() -> None:
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    assert f(1.0, 0.0) == 1.0
    y = f(2.0, 0.1)
    assert 1.0 < y < 2.0
    assert f(5.0, 0.1) == y  # повторный t не обновляет
    for k in range(2, 100):
        y = f(2.0, k * 0.1)
    assert y == pytest.approx(2.0, abs=1e-3)
    f.reset()
    assert f(7.0, 50.0) == 7.0
    v = OneEuroFilter(1.0, 0.5)
    out = v(np.array([1.0, 0.0]), 0.0)
    out = v(np.array([0.0, 1.0]), 0.05)
    assert out.shape == (2,) and 0 < out[0] < 1 and 0 < out[1] < 1
    with pytest.raises(ValueError):
        OneEuroFilter(0.0, 1.0)
