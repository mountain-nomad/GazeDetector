"""Тесты этапа 4: GeometricGazeEstimator на синтетических лицах с моделью глазного яблока (без mediapipe)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.contracts import FaceLandmarks, GazeEstimator
from src.face_topology import LEFT_EYE_CORNERS, LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER
from src.gaze_estimator import (
    GazeCalibration,
    GeometricGazeEstimator,
    dir_from_angles_deg,
    eye_angles_deg,
    iris_sphere_radius,
    load_gaze_calibration,
    ray_sphere_near,
    signed_gaze_error_deg,
)
from src.geometry import angle_between_deg, head_angles_deg
from src.head_pose import PnPHeadPoseEstimator
from tests.synthetic_face import (
    CAM,
    exact_pose,
    facing,
    looking_at_camera,
    synth_gaze_face,
    t_for_eye_at,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
CAMERA = np.zeros(3)


def new_est(smoothing: str = "none", **gaze: object) -> GeometricGazeEstimator:
    g = replace(CFG.gaze, smoothing=replace(CFG.gaze.smoothing, type=smoothing), **gaze)
    return GeometricGazeEstimator(g, CFG.face, CFG.head_pose.reset_after_s, cam=CAM)


def scene(
    E: tuple[float, float, float],
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    **kw: object,
) -> tuple[FaceLandmarks, np.ndarray, np.ndarray]:
    R = facing(yaw, pitch, roll)
    t = t_for_eye_at(R, np.array(E))
    return synth_gaze_face(R, t, np.array(target, dtype=np.float64), **kw), R, t  # type: ignore[arg-type]


def gaze_error_deg(G: np.ndarray, E: np.ndarray, target: tuple[float, float, float]) -> float:
    return angle_between_deg(G, np.array(target) - E)


def test_protocol() -> None:
    assert isinstance(new_est(), GeometricGazeEstimator)
    _: GazeEstimator = new_est()


# --------------------------------------------------------------------------- геометрия


@pytest.mark.parametrize("z", [0.5, 1.0, 1.5])
def test_looking_at_camera_frontal(z: float) -> None:
    E = np.array([0.05, -0.03, z])
    R = looking_at_camera(E)
    t = t_for_eye_at(R, E)
    face = synth_gaze_face(R, t, CAMERA)
    g = new_est().estimate(face, exact_pose(face, R, t))
    # DoD-проверка этапа: взгляд в камеру → angle(G, −C) мал (на синтетике < 1°)
    assert angle_between_deg(g.G, -g.E) < 1.0
    assert abs(g.eye_yaw_deg) < 1.0 and abs(g.eye_pitch_deg) < 1.0
    # ширина глаза ≈ 16 px на 1.5 м — у порога насыщения веса (2·min_eye_width_px)
    assert g.confidence > 0.9
    assert not g.is_blink
    np.testing.assert_allclose(np.linalg.norm(g.G), 1.0)


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll"), [(30, 0, 0), (-30, 0, 0), (0, 15, 0), (0, -15, 0), (25, -10, 8), (-20, 15, -5)]
)
def test_head_turned_eyes_fixate_camera(yaw: float, pitch: float, roll: float) -> None:
    """Главный тест метода: голова повёрнута, глаза держат камеру → G на камеру (параллакс учтён)."""
    face, R, t = scene((0.05, -0.03, 0.7), yaw=yaw, pitch=pitch, roll=roll)
    g = new_est().estimate(face, exact_pose(face, R, t))
    assert angle_between_deg(g.G, -g.E) < 1.5
    # глаз компенсирует поворот головы: знаки углов глаза противоположны углам головы
    head_yaw, head_pitch, _ = head_angles_deg(R)
    if abs(yaw) >= 20:
        assert np.sign(g.eye_yaw_deg) == -np.sign(head_yaw)
    if abs(pitch) >= 15:
        assert np.sign(g.eye_pitch_deg) == -np.sign(head_pitch)


@pytest.mark.parametrize(
    "target",
    [(0.3, 0.25, 0.4), (-0.3, 0.25, 0.4), (0.0, 0.35, 0.3), (0.2, -0.1, 0.2), (0.15, 0.3, 0.5)],
)
def test_fixate_objects(target: tuple[float, float, float]) -> None:
    """Объекты на столе сбоку и ниже камеры, голова частично повёрнута к ним."""
    E = (0.0, 0.0, 0.8)
    v = np.array(target) - np.array(E)
    face, R, t = scene(
        E,
        target,
        yaw=0.5 * math.degrees(math.atan2(-v[0], -v[2])),
        pitch=0.5 * math.degrees(math.atan2(v[1], math.hypot(v[0], v[2]))),
    )
    g = new_est().estimate(face, exact_pose(face, R, t))
    assert gaze_error_deg(g.G, g.E, target) < 1.5
    assert abs(g.eye_yaw_deg) < 50 and abs(g.eye_pitch_deg) < 40


def test_eye_angle_signs_frontal_head() -> None:
    """Голова в камеру. Правое плечо человека — −X камеры: цель x < 0 → yaw > 0; ниже (y > 0) → pitch > 0."""
    face, R, t = scene((0.0, 0.0, 0.8), target=(-0.25, 0.2, 0.4))
    g = new_est().estimate(face, exact_pose(face, R, t))
    assert g.eye_yaw_deg > 10 and g.eye_pitch_deg > 10


def test_through_pnp_head_pose() -> None:
    """Полный путь этапов 3 → 4 на синтетике: PnP + fused-глубина + взгляд.

    Сравнение с истинным направлением из истинного E. При диагональном повороте глаз радужка сжата в проекции,
    этап 3 завышает Z на ~4% → G отклоняется на ~1.4° (ошибка масштаба = ошибка усиления глаза).
    """
    est_pose = PnPHeadPoseEstimator(CFG.face, CFG.head_pose)
    for yaw, pitch, target in [
        (0, 0, (0.0, 0.0, 0.0)),
        (25, -10, (0.0, 0.0, 0.0)),
        (-15, 10, (0.2, 0.25, 0.4)),
    ]:
        face, R, t = scene((0.05, -0.02, 0.8), target, yaw=yaw, pitch=pitch)
        pose = est_pose.estimate(face, CAM)
        assert pose is not None
        g = new_est().estimate(face, pose)
        assert gaze_error_deg(g.G, exact_pose(face, R, t).eye_center, target) < 2.5
        est_pose.reset()


def test_depth_scale_error_acts_as_gain() -> None:
    """Ошибка Z на 10% ≈ ошибка усиления глаза: sin(угла) растёт на 10%, на угле ~40° это ~14% угла."""
    face, R, t = scene((0.0, 0.0, 0.8), target=(0.25, 0.25, 0.45), yaw=-10)
    pose = exact_pose(face, R, t)
    far = replace(pose, eye_center=pose.eye_center * 1.1)
    g_true = new_est().estimate(face, pose)
    g_far = new_est().estimate(face, far)
    eye_deg = math.hypot(g_true.eye_yaw_deg, g_true.eye_pitch_deg)
    assert eye_deg > 30
    assert angle_between_deg(g_true.G, g_far.G) < 0.16 * eye_deg
    # взгляд в камеру (угол глаза ≈ 0) от ошибки Z почти не зависит. Остаток — поперечная (Y) часть
    # смещения центра глаза: она не масштабируется с Z, 10% · 2.7 мм ≈ 0.27 мм ≈ 1.4°
    face0, R0, t0 = scene((0.0, 0.0, 0.8))
    pose0 = exact_pose(face0, R0, t0)
    g0 = new_est().estimate(face0, replace(pose0, eye_center=pose0.eye_center * 1.1))
    assert angle_between_deg(g0.G, -g0.E) < 2.0


# --------------------------------------------------------------------------- шум и сглаживание


def test_noise_smoothed() -> None:
    rng = np.random.default_rng(7)
    est = new_est("one_euro")
    errs = []
    for k in range(90):
        face, R, t = scene((0.05, -0.03, 1.0), yaw=10, ts=k / 30, idx=k, noise_px=0.3, rng=rng)
        g = est.estimate(face, exact_pose(face, R, t))
        errs.append(angle_between_deg(g.G, -g.E))
    assert float(np.mean(errs[30:])) < 3.0
    assert max(errs[30:]) < 6.0


def test_one_frame_jump_attenuated() -> None:
    """Рывок точек на 1 кадр (смена ROI): сглаженный G отклоняется на малую долю рывка."""
    est, raw = new_est("one_euro"), new_est()
    base = None
    for k in range(30):
        face, R, t = scene((0.0, 0.0, 0.8), ts=k / 30, idx=k)
        g = est.estimate(face, exact_pose(face, R, t))
        base = g.G
    assert base is not None
    face, R, t = scene((0.0, 0.0, 0.8), ts=30 / 30, idx=30)
    lm = face.landmarks_px.copy()
    lm[[RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER], 0] += 3.0  # радужки «прыгнули» на 3 px
    jumped = replace(face, landmarks_px=lm)
    spike = angle_between_deg(raw.estimate(jumped, exact_pose(face, R, t)).G, base)
    smooth = angle_between_deg(est.estimate(jumped, exact_pose(face, R, t)).G, base)
    assert spike > 5.0
    assert smooth < 0.3 * spike


def test_reset_after_gap() -> None:
    est = new_est("one_euro")
    face, R, t = scene((0.0, 0.0, 0.8), ts=0.0)
    est.estimate(face, exact_pose(face, R, t))
    target = (0.25, 0.2, 0.4)
    face2, R2, t2 = scene((0.0, 0.0, 0.8), target, ts=5.0)
    g = est.estimate(face2, exact_pose(face2, R2, t2))  # пауза > reset_after_s → без сглаживания
    assert gaze_error_deg(g.G, g.E, target) < 1.5


# --------------------------------------------------------------------------- моргание


def test_blink_holds_eye_and_follows_head() -> None:
    est = new_est("one_euro")
    target = (0.2, 0.2, 0.4)
    for k in range(20):
        face, R, t = scene((0.0, 0.0, 0.8), target, ts=k / 30, idx=k)
        before = est.estimate(face, exact_pose(face, R, t))
    # моргание: точки радужек мусорные, голова та же → G не меняется
    face, R, t = scene((0.0, 0.0, 0.8), target, ts=20 / 30, idx=20, blink=0.9, is_blink=True)
    lm = face.landmarks_px.copy()
    lm[[RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER], 1] += 6.0
    g = est.estimate(replace(face, landmarks_px=lm), exact_pose(face, R, t))
    assert g.is_blink and g.confidence == 0.0
    assert angle_between_deg(g.G, before.G) < 0.2
    assert est.last_debug is not None and est.last_debug.held


def test_blink_follows_head_rotation() -> None:
    """Голова повернулась во время моргания → глаз держится относительно головы, G поворачивается с ней."""
    target = (0.2, 0.2, 0.4)
    est = new_est()
    face0, R0, t0 = scene((0.0, 0.0, 0.8), target, ts=0.0)
    g0 = est.estimate(face0, exact_pose(face0, R0, t0))
    face1, R1, t1 = scene((0.0, 0.0, 0.8), target, yaw=10, ts=0.03, idx=1, is_blink=True, blink=0.9)
    g1 = est.estimate(face1, exact_pose(face1, R1, t1))
    assert g1.is_blink
    assert (g1.eye_yaw_deg, g1.eye_pitch_deg) == pytest.approx((g0.eye_yaw_deg, g0.eye_pitch_deg))
    assert angle_between_deg(g1.G, R1 @ R0.T @ g0.G) < 1e-6


def test_blink_without_history_is_head_forward() -> None:
    face, R, t = scene((0.0, 0.0, 0.8), yaw=20, is_blink=True, blink=0.9)
    g = new_est().estimate(face, exact_pose(face, R, t))
    assert g.is_blink and g.confidence == 0.0
    assert angle_between_deg(g.G, R @ [0, 0, 1]) < 1e-6


def test_partial_blink_lowers_confidence() -> None:
    face, R, t = scene((0.0, 0.0, 0.8), blink=0.4)
    g = new_est().estimate(face, exact_pose(face, R, t))
    assert g.confidence == pytest.approx(0.6)
    assert angle_between_deg(g.G, -g.E) < 1.0


# --------------------------------------------------------------------------- калибровка


def test_calibration_offset_and_gain() -> None:
    face, R, t = scene((0.0, 0.0, 0.8), target=(-0.2, 0.15, 0.4))
    pose = exact_pose(face, R, t)
    g0 = new_est().estimate(face, pose)
    g1 = new_est(eye_offset_deg=replace(CFG.gaze.eye_offset_deg, yaw=5.0)).estimate(face, pose)
    assert g1.eye_yaw_deg == pytest.approx(g0.eye_yaw_deg + 5.0, abs=1e-6)
    assert g1.eye_pitch_deg == pytest.approx(g0.eye_pitch_deg, abs=1e-6)
    est = new_est()
    est.set_calibration(GazeCalibration(yaw_gain=1.2, pitch_gain=0.5))
    g2 = est.estimate(face, pose)
    assert g2.eye_yaw_deg == pytest.approx(1.2 * g0.eye_yaw_deg, abs=1e-6)
    assert g2.eye_pitch_deg == pytest.approx(0.5 * g0.eye_pitch_deg, abs=1e-6)


def test_calibration_clipped() -> None:
    assert GazeCalibration(yaw_gain=10.0, pitch_gain=10.0).apply(20.0, -20.0) == (50.0, -40.0)


def test_load_gaze_calibration(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    default = GazeCalibration.from_config(CFG.gaze)
    p = tmp_path / "gaze.yaml"
    p.write_text("yaw_gain: 1.3\nyaw_offset_deg: -2.5\nextra: 1\n", encoding="utf-8")
    cal = load_gaze_calibration(p, default)
    assert cal == replace(default, yaw_gain=1.3, yaw_offset_deg=-2.5)
    assert "unknown key 'extra'" in caplog.text
    assert load_gaze_calibration(tmp_path / "missing.yaml", default) == default
    p.write_text("yaw_gain: abc\n", encoding="utf-8")
    assert load_gaze_calibration(p, default) == default
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    assert load_gaze_calibration(p, default) == default


# --------------------------------------------------------------------------- плохие глаза


def test_narrow_eye_skipped() -> None:
    face, R, t = scene((0.0, 0.0, 0.8))
    lm = face.landmarks_px.copy()
    lm[LEFT_EYE_CORNERS[0], :2] = lm[LEFT_EYE_CORNERS[1], :2] + 2.0  # левый глаз «схлопнулся» до 3 px
    est = new_est()
    g = est.estimate(replace(face, landmarks_px=lm), exact_pose(face, R, t))
    assert est.last_debug is not None and [e.name for e in est.last_debug.eyes] == ["right"]
    assert g.confidence == pytest.approx(0.5)
    assert angle_between_deg(g.G, -g.E) < 2.0


def test_no_usable_eyes_and_garbage_iris() -> None:
    face, R, t = scene((0.0, 0.0, 1.0))
    pose = exact_pose(face, R, t)
    est = new_est(min_eye_width_px=500.0)
    g = est.estimate(face, pose)
    assert g.confidence == 0.0 and not g.is_blink
    assert angle_between_deg(g.G, pose.forward) < 1e-6
    # радужка далеко за пределами глаза → луч мимо сферы, без исключений
    lm = face.landmarks_px.copy()
    lm[[RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER], 0] += 40.0
    lm[RIGHT_IRIS_CENTER, 1] = np.nan
    est2 = new_est()
    g2 = est2.estimate(replace(face, landmarks_px=lm), pose)
    assert est2.last_debug is not None
    assert [e.name for e in est2.last_debug.eyes] == ["left"] and est2.last_debug.eyes[0].miss
    assert 0.0 < g2.confidence <= 0.25
    assert np.all(np.isfinite(g2.G))


# --------------------------------------------------------------------------- центр глаза (живая проверка)

LIVE_CENTER_SHIFT_M = np.array([0.0, 0.0027, -0.0019])
"""Поправка центра глаза по живым данным этапа 4: вверх (+Y головы) 2.7 мм, вглубь (−Z) 1.9 мм."""
OFFSET_CFG = np.array(CFG.gaze.eyeball_center_offset_m)
OFFSET_BEFORE = OFFSET_CFG - LIVE_CENTER_SHIFT_M
"""Модель до поправки: [0, 0, −0.005]."""

# живая таблица: поза головы (yaw, pitch, roll), E (м) — человек смотрит в камеру, gaze->robot 14.3–14.9°
LIVE_ROWS = [
    ((1.4, 2.2, -0.2), (0.01, 0.01, 0.44), 0),
    ((28.9, -3.2, -4.5), (-0.04, 0.01, 0.45), -1),
    ((-30.2, -5.5, 2.0), (0.06, 0.00, 0.49), +1),
]


def test_signed_gaze_error_signs() -> None:
    to_cam = np.array([0.0, 0.0, -1.0])  # E на оси камеры, цель — камера
    up = np.array([0.0, -math.sin(math.radians(10)), -math.cos(math.radians(10))])  # выше камеры (−Y)
    yaw, pitch = signed_gaze_error_deg(up, to_cam)
    assert pitch == pytest.approx(-10.0, abs=1e-6) and yaw == pytest.approx(0.0, abs=1e-6)
    right = np.array([-math.sin(math.radians(7)), 0.0, -math.cos(math.radians(7))])  # к правому плечу (−X)
    yaw, pitch = signed_gaze_error_deg(right, to_cam)
    assert yaw == pytest.approx(7.0, abs=1e-6) and pitch == pytest.approx(0.0, abs=1e-6)
    assert signed_gaze_error_deg(to_cam, to_cam) == pytest.approx((0.0, 0.0), abs=1e-9)


@pytest.mark.parametrize(("hpr", "E", "yaw_sign"), LIVE_ROWS)
def test_misplaced_eyeball_center_reproduces_live_error(
    hpr: tuple[float, float, float], E: tuple[float, float, float], yaw_sign: int
) -> None:
    """Истинный центр глаза = конфиг; оценщик с моделью до поправки воспроизводит живую таблицу."""
    face, R, t = scene(E, yaw=hpr[0], pitch=hpr[1], roll=hpr[2], offset_head=OFFSET_CFG)
    pose = exact_pose(face, R, t)
    old = new_est(eyeball_center_offset_m=tuple(OFFSET_BEFORE)).estimate(face, pose)
    err_yaw, err_pitch = signed_gaze_error_deg(old.G, -old.E)
    assert 11.0 < angle_between_deg(old.G, -old.E) < 18.0  # живые 14.3–14.9°
    assert -18.0 < err_pitch < -11.0  # G выше камеры
    if yaw_sign == 0:
        assert abs(err_yaw) < 1.5
    else:  # перелёт глаза при повороте головы: G уходит за камеру в сторону, куда смотрят глаза
        assert 2.0 < yaw_sign * err_yaw < 9.0
    fixed = new_est().estimate(face, pose)
    assert angle_between_deg(fixed.G, -fixed.E) < 2.0
    assert all(abs(e) < 2.0 for e in signed_gaze_error_deg(fixed.G, -fixed.E))


def test_eyeball_center_from_calibration() -> None:
    face, R, t = scene((0.01, 0.01, 0.44), yaw=1.4, pitch=2.2, offset_head=OFFSET_CFG)
    pose = exact_pose(face, R, t)
    est = new_est()
    assert est.eyeball_center_offset_m == pytest.approx(tuple(OFFSET_CFG))
    assert angle_between_deg(est.estimate(face, pose).G, -pose.eye_center) < 2.0
    est.set_calibration(GazeCalibration(eyeball_center_offset_m=tuple(OFFSET_BEFORE)))  # type: ignore[arg-type]
    assert est.eyeball_center_offset_m == pytest.approx(tuple(OFFSET_BEFORE))
    assert signed_gaze_error_deg(est.estimate(face, pose).G, -pose.eye_center)[1] < -11.0
    est.set_calibration(GazeCalibration())  # None → снова из конфига
    assert est.eyeball_center_offset_m == pytest.approx(tuple(OFFSET_CFG))


def test_load_gaze_calibration_eyeball_center(tmp_path: Path) -> None:
    default = GazeCalibration.from_config(CFG.gaze)
    assert default.eyeball_center_offset_m is None
    p = tmp_path / "gaze.yaml"
    p.write_text("eyeball_center_offset_m: [0.0, 0.003, -0.007]\npitch_offset_deg: 1.0\n", encoding="utf-8")
    cal = load_gaze_calibration(p, default)
    assert cal == replace(default, eyeball_center_offset_m=(0.0, 0.003, -0.007), pitch_offset_deg=1.0)
    for bad in ("[0.0, 0.003]", "[0.0, 0.3, 0.0]", "[0.0, abc, 0.0]", "0.003"):
        p.write_text(f"eyeball_center_offset_m: {bad}\n", encoding="utf-8")
        assert load_gaze_calibration(p, default) == default


def test_requires_camera() -> None:
    est = GeometricGazeEstimator(CFG.gaze, CFG.face, 0.5)
    face, R, t = scene((0.0, 0.0, 0.8))
    with pytest.raises(RuntimeError):
        est.estimate(face, exact_pose(face, R, t))
    assert est.estimate(face, exact_pose(face, R, t), cam=CAM).confidence > 0


# --------------------------------------------------------------------------- чистые функции


def test_ray_sphere_near() -> None:
    P, miss = ray_sphere_near([0, 0, 1], [0, 0, 1.0], 0.1)
    assert not miss
    np.testing.assert_allclose(P, [0, 0, 0.9])
    P, miss = ray_sphere_near([0, 0, 2], [0.2, 0, 1.0], 0.1)
    assert miss
    np.testing.assert_allclose(P, [0, 0, 1.0], atol=1e-12)


@pytest.mark.parametrize(("yaw", "pitch"), [(0, 0), (20, -10), (-35, 25), (45, 30)])
def test_angles_roundtrip(yaw: float, pitch: float) -> None:
    d = dir_from_angles_deg(yaw, pitch)
    assert np.linalg.norm(d) == pytest.approx(1.0)
    assert eye_angles_deg(d) == pytest.approx((yaw, pitch))


def test_angle_signs_match_head_angles() -> None:
    """Знаки углов глаза совпадают с head_angles_deg: глаз как «маленькая голова»."""
    R = facing(yaw=20, pitch=10)
    in_head_frame_of_frontal_face = facing().T @ (R @ [0.0, 0.0, 1.0])
    assert eye_angles_deg(in_head_frame_of_frontal_face) == pytest.approx((20, 10), abs=1e-6)


def test_iris_sphere_radius() -> None:
    assert iris_sphere_radius(0.012, 0.0117) == pytest.approx(0.01048, abs=1e-5)
    with pytest.raises(ValueError):
        iris_sphere_radius(0.005, 0.0117)
