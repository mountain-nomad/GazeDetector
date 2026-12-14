"""Тесты этапа 3: чистая 3D-математика (src/geometry.py). Без mediapipe и без камеры."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from src.contracts import CameraIntrinsics
from src.face_topology import CANONICAL_POINTS_M, PNP_LANDMARKS
from src.geometry import (
    FACING_CAMERA,
    angle_between_deg,
    backproject,
    euler_to_rotation,
    head_angles_deg,
    normalize,
    project,
    rotation_to_euler_deg,
    solve_pnp,
    undistort_px,
)

# 1280x720, HFOV 70° — как fallback intrinsics из config.yaml
F = 1280 / (2 * math.tan(math.radians(35)))
CAM = CameraIntrinsics(fx=F, fy=F, cx=640.0, cy=360.0, width=1280, height=720)
MODEL = np.array([CANONICAL_POINTS_M[i] for i in PNP_LANDMARKS])


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Угол поворота Ra^T·Rb, градусы."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


# --------------------------------------------------------------------------- векторы и углы


@pytest.mark.parametrize(
    ("a", "b", "deg"),
    [
        ((1, 0, 0), (1, 0, 0), 0.0),
        ((1, 0, 0), (0, 1, 0), 90.0),
        ((1, 0, 0), (-2, 0, 0), 180.0),
        ((1, 1, 0), (1, 0, 0), 45.0),
        ((0, 0, 5), (0, 0, 0.1), 0.0),
    ],
)
def test_angle_between_deg(a: tuple[float, ...], b: tuple[float, ...], deg: float) -> None:
    assert angle_between_deg(a, b) == pytest.approx(deg, abs=1e-9)


def test_angle_between_nearly_parallel_is_finite() -> None:
    a = np.array([1.0, 1e-9, 0.0])
    assert 0.0 <= angle_between_deg(a, a * (1 + 1e-15)) < 1e-6


def test_normalize() -> None:
    np.testing.assert_allclose(normalize([3, 0, 4]), [0.6, 0, 0.8])
    with pytest.raises(ValueError):
        normalize([0, 0, 0])
    with pytest.raises(ValueError):
        angle_between_deg([0, 0, 0], [1, 0, 0])


# --------------------------------------------------------------------------- проекции


def test_project_backproject_round_trip() -> None:
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(-0.5, 0.5, 50), rng.uniform(-0.3, 0.3, 50), rng.uniform(0.3, 2.0, 50)])
    uv = project(P, CAM)
    assert uv.shape == (50, 2)
    back = backproject(uv[:, 0], uv[:, 1], P[:, 2], CAM)
    np.testing.assert_allclose(back, P, atol=1e-12)


def test_project_principal_point_and_scalar_backproject() -> None:
    np.testing.assert_allclose(project([0, 0, 1.0], CAM), [640.0, 360.0])
    np.testing.assert_allclose(project([0.1, -0.05, 1.0], CAM), [640 + 0.1 * F, 360 - 0.05 * F])
    p = backproject(640 + F * 0.2, 360.0, 2.0, CAM)
    assert p.shape == (3,)
    np.testing.assert_allclose(p, [0.4, 0.0, 2.0])


def test_undistort_without_distortion_is_identity() -> None:
    pts = np.array([[1.0, 2.0], [640.0, 360.0]])
    np.testing.assert_allclose(undistort_px(pts, CAM), pts)


def test_undistort_inverts_distortion() -> None:
    import cv2

    cam = CameraIntrinsics(fx=F, fy=F, cx=640.0, cy=360.0, width=1280, height=720, dist=(-0.2, 0.05, 0, 0, 0))
    P = np.array([[0.3, 0.2, 1.0], [-0.25, -0.1, 0.8], [0.0, 0.0, 1.0]])
    distorted, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), cam.K, cam.dist_coeffs)
    np.testing.assert_allclose(undistort_px(distorted.reshape(-1, 2), cam), project(P, cam), atol=0.05)


# --------------------------------------------------------------------------- углы Эйлера


@pytest.mark.parametrize(("yaw", "pitch", "roll"), [(0, 0, 0), (30, -20, 10), (-45, 30, -20), (10, 80, 170)])
def test_euler_round_trip(yaw: float, pitch: float, roll: float) -> None:
    R = euler_to_rotation(yaw, pitch, roll)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert rotation_to_euler_deg(R) == pytest.approx((yaw, pitch, roll), abs=1e-9)


def test_head_angles_zero_when_facing_camera_and_signs() -> None:
    assert head_angles_deg(FACING_CAMERA) == pytest.approx((0, 0, 0), abs=1e-9)
    # yaw > 0: forward = R·(0,0,1) уходит в −X камеры; pitch > 0 — в +Y (вниз)
    R = euler_to_rotation(20, 0, 0) @ FACING_CAMERA
    assert (R @ [0, 0, 1])[0] < 0
    assert head_angles_deg(R)[0] == pytest.approx(20)
    R = euler_to_rotation(0, 15, 0) @ FACING_CAMERA
    assert (R @ [0, 0, 1])[1] > 0
    assert head_angles_deg(R)[1] == pytest.approx(15)


# --------------------------------------------------------------------------- PnP


def synth_pose(yaw: float, pitch: float, roll: float, x: float, y: float, z: float) -> tuple[np.ndarray, ...]:
    R = euler_to_rotation(yaw, pitch, roll) @ FACING_CAMERA
    return R, np.array([x, y, z])


def test_solve_pnp_recovers_rotation_on_grid() -> None:
    """DoD: известные R, t → проекция (+шум 0.5 px) → solvePnP → ошибка поворота < 2°."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for yaw, pitch, roll, z in itertools.product(
        (-45, -20, 0, 25, 45), (-30, 0, 30), (-20, 0, 20), (0.4, 1.0, 1.6)
    ):
        R, t = synth_pose(yaw, pitch, roll, 0.1, -0.05, z)
        img = project(MODEL @ R.T + t, CAM) + rng.normal(0, 0.5, (len(MODEL), 2))
        res = solve_pnp(MODEL, img, CAM)
        assert res is not None, (yaw, pitch, roll, z)
        err = rot_err_deg(res.R, R)
        worst = max(worst, err)
        assert err < 2.0, (yaw, pitch, roll, z, err)
        assert res.t[2] == pytest.approx(z, rel=0.1)
        assert res.rms_px < 1.5
    assert worst < 2.0


def test_solve_pnp_exact_and_with_initial_guess() -> None:
    R, t = synth_pose(15, -10, 5, -0.05, 0.02, 0.7)
    img = project(MODEL @ R.T + t, CAM)
    cold = solve_pnp(MODEL, img, CAM)
    assert cold is not None
    assert rot_err_deg(cold.R, R) < 1e-3
    np.testing.assert_allclose(cold.t, t, atol=1e-5)
    R2, t2 = synth_pose(18, -8, 5, -0.04, 0.02, 0.72)  # следующий кадр, голова чуть сдвинулась
    warm = solve_pnp(MODEL, project(MODEL @ R2.T + t2, CAM), CAM, init=cold)
    assert warm is not None
    assert rot_err_deg(warm.R, R2) < 1e-3
    np.testing.assert_allclose(warm.t, t2, atol=1e-5)


def test_solve_pnp_bad_input() -> None:
    with pytest.raises(ValueError):
        solve_pnp(MODEL[:3], np.zeros((3, 2)), CAM)
    img = np.full((len(MODEL), 2), np.nan)
    assert solve_pnp(MODEL, img, CAM) is None
