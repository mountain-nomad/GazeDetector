"""Этап 6: глубина объектов. Синтетическая сцена и подставная модель — без torch/transformers.

Сцена: шары известного диаметра на известной Z центра, лицо (точка E) на известной Z. Подставная модель
отдаёт карту относительной обратной глубины `d = a/Z + b` с b ≠ 0 (как Depth Anything V2), в половинном
разрешении кадра; в боксе объекта — Z его передней поверхности.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from src.config import DepthConfig, ObjectPrompt, intrinsics_for, load_config
from src.contracts import BBox, CameraIntrinsics, Frame, HeadPose, TrackedObject
from src.depth_estimator import (
    FUSED,
    MONOCULAR,
    SIZE_PRIOR,
    AffineFit,
    Anchor,
    MonoDepthEstimator,
    angular_size,
    box_median,
    center_to_surface_depth,
    depth_from_disparity,
    fit_inverse_affine,
    fuse_log_depth,
    is_truncated,
    model_input_size,
    ray_cos,
    size_prior_depth,
    surface_to_center_depth,
    window_median,
)
from src.geometry import backproject, project

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
W, H = 1280, 720
A_TRUE, B_TRUE = 2.0, 0.8
Z_BG = 4.0
_IMG = np.zeros((H, W, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def cam() -> CameraIntrinsics:
    return intrinsics_for(load_config(REPO_CONFIG).camera, W, H)


@pytest.fixture(scope="module")
def depth_cfg() -> DepthConfig:
    return load_config(REPO_CONFIG).depth


@pytest.fixture(scope="module")
def prompts() -> tuple[ObjectPrompt, ...]:
    return load_config(REPO_CONFIG).objects.prompts


# --------------------------------------------------------------------------- синтетическая сцена


@dataclass(frozen=True)
class Ball:
    track_id: int
    label: str
    center: tuple[float, float, float]
    """Центр шара в координатах камеры, м."""
    diameter: float


def ball_box(b: Ball, cam: CameraIntrinsics, shrink: float = 1.0) -> BBox:
    """Бокс шара: угловой размер = diameter / Z центра (как у size prior). shrink < 1 — «в руке»."""
    u, v = project(np.array(b.center), cam)
    hw = 0.5 * cam.fx * b.diameter / b.center[2] * shrink
    hh = 0.5 * cam.fy * b.diameter / b.center[2] * shrink
    return (float(u - hw), float(v - hh), float(u + hw), float(v + hh))


def disp_of(z: float) -> float:
    return A_TRUE / z + B_TRUE


class FakeModel:
    """Карта d = a/Z + b в половинном разрешении: фон, бокс каждого шара (поверхность), лицо."""

    def __init__(
        self,
        cam: CameraIntrinsics,
        balls: list[Ball],
        face_E: np.ndarray | None,
        shrink: dict[int, float] | None = None,
    ) -> None:
        self.cam = cam
        self.balls = balls
        self.face_E = face_E
        self.shrink = shrink or {}
        self.calls = 0
        self.fail = False

    def predict(self, image: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        mh, mw = H // 2, W // 2
        disp = np.full((mh, mw), disp_of(Z_BG), dtype=np.float32)
        if self.face_E is not None:
            u, v = project(self.face_E, self.cam) / 2
            disp[int(v) - 15 : int(v) + 15, int(u) - 12 : int(u) + 12] = disp_of(float(self.face_E[2]))
        for b in self.balls:
            box = ball_box(b, self.cam, self.shrink.get(b.track_id, 1.0))
            u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            ang = angular_size(ball_box(b, self.cam), self.cam)
            z_surf = center_to_surface_depth(b.center[2], ang, ray_cos(u, v, self.cam))
            x1, y1, x2, y2 = (round(c / 2) for c in box)
            disp[max(0, y1) : y2, max(0, x1) : x2] = disp_of(z_surf)
        return disp


def pose_at(E: np.ndarray) -> HeadPose:
    return HeadPose(
        frame_idx=0,
        ts=0.0,
        R=np.diag([1.0, -1.0, -1.0]),
        t=E.copy(),
        eye_center=E.copy(),
        forward=-E / np.linalg.norm(E),
        depth_source="fused",
    )


def frame(i: int, ts: float | None = None) -> Frame:
    return Frame(image=_IMG, ts=0.2 * i if ts is None else ts, wall_ts=0.2 * i, idx=i, source_id="test")


def tracked(b: Ball, cam: CameraIntrinsics, fr: Frame, shrink: float = 1.0) -> TrackedObject:
    return TrackedObject(
        track_id=b.track_id,
        label=b.label,
        bbox_px=ball_box(b, cam, shrink),
        score=0.8,
        frame_idx=fr.idx,
        ts=fr.ts,
    )


FACE_E = np.array([0.02, -0.05, 0.6])
SCENE = [
    Ball(1, "ball", (-0.15, 0.05, 0.55), 0.20),
    Ball(2, "toy", (0.10, 0.20, 1.00), 0.15),
    Ball(3, "fork", (0.35, 0.05, 1.45), 0.18),
]


def estimator(
    depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...], model: FakeModel | None, **over: object
) -> MonoDepthEstimator:
    return MonoDepthEstimator(replace(depth_cfg, **over), prompts, model)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- чистые функции


@pytest.mark.parametrize("z", [0.5, 1.0, 1.5])
def test_size_prior_recovers_center_depth(cam: CameraIntrinsics, z: float) -> None:
    b = Ball(1, "ball", (0.1, -0.05, z), 0.20)
    zs = size_prior_depth(ball_box(b, cam), 0.20, cam)
    assert zs == pytest.approx(z, rel=0.01)
    assert size_prior_depth((10.0, 10.0, 10.0, 10.0), 0.2, cam) is None


def test_truncated_box(cam: CameraIntrinsics) -> None:
    assert is_truncated((0.0, 100.0, 50.0, 150.0), cam)
    assert is_truncated((100.0, 100.0, W - 1.0, 150.0), cam)
    assert not is_truncated((100.0, 100.0, 200.0, 200.0), cam)


def test_surface_center_roundtrip_and_offset(cam: CameraIntrinsics) -> None:
    ang, cos_phi = 0.2, ray_cos(cam.cx, cam.cy, cam)
    assert cos_phi == pytest.approx(1.0)
    zc = surface_to_center_depth(0.9, ang, cos_phi)
    assert zc == pytest.approx(1.0)  # r = 0.1·Zc = 0.1 → центр на радиус дальше поверхности
    assert center_to_surface_depth(zc, ang, cos_phi) == pytest.approx(0.9)


def test_box_median_scales_to_map_resolution() -> None:
    disp = np.zeros((360, 640), dtype=np.float32)
    disp[100:150, 200:300] = 5.0  # в кадре 1280x720 это (400..600, 200..300)
    assert box_median(disp, (400.0, 200.0, 600.0, 300.0), 0.5, (W, H)) == pytest.approx(5.0)
    assert box_median(disp, (0.0, 0.0, 100.0, 100.0), 0.5, (W, H)) == pytest.approx(0.0)
    assert window_median(disp, 500.0, 250.0, 6, (W, H)) == pytest.approx(5.0)
    assert box_median(disp, (2000.0, 0.0, 2100.0, 10.0), 0.5, (W, H)) is None


def test_fit_recovers_affine_with_offset() -> None:
    zs = [0.5, 0.8, 1.2, 1.5]
    fit = fit_inverse_affine([Anchor(disp_of(z), z, 1.0) for z in zs])
    assert fit is not None and fit.n == 4
    assert fit.a == pytest.approx(A_TRUE, rel=1e-6)
    assert fit.b == pytest.approx(B_TRUE, rel=1e-6)
    for z in [0.4, 1.0, 2.5]:
        assert fit.depth(disp_of(z)) == pytest.approx(z, rel=1e-6)


def test_ignoring_offset_biases_far_objects() -> None:
    """Почему нужен b: при одном якоре-лице (b = 0) объект в 1.5 м выходит заметно ближе."""
    fit = fit_inverse_affine([Anchor(disp_of(0.6), 0.6, 1.0)])
    assert fit is not None and fit.b == 0.0
    z = fit.depth(disp_of(1.5))
    assert z is not None and z < 1.5 * 0.8


def test_fit_drops_outlier_anchor() -> None:
    anchors = [Anchor(disp_of(z), z, 1.0) for z in [0.5, 0.9, 1.3, 1.6]]
    anchors.append(Anchor(disp_of(1.0), 2.0, 1.0, key="bad"))  # size prior вдвое мимо (предмет в руке)
    fit = fit_inverse_affine(anchors, outlier_log=0.4)
    assert fit is not None and fit.n == 4
    assert fit.a == pytest.approx(A_TRUE, rel=1e-6) and fit.b == pytest.approx(B_TRUE, rel=1e-6)


def test_fit_degenerate_cases() -> None:
    assert fit_inverse_affine([]) is None
    assert fit_inverse_affine([Anchor(float("nan"), 1.0, 1.0)]) is None
    same = fit_inverse_affine([Anchor(3.0, 1.0, 1.0), Anchor(3.2, 1.0, 1.0)])
    assert same is not None and same.b == 0.0 and same.a == pytest.approx(3.1)
    assert depth_from_disparity(0.5, 2.0, 0.8) is None  # d ≤ b — бесконечно далеко
    assert AffineFit(2.0, 0.8, 2).depth(disp_of(1.0)) == pytest.approx(1.0)


def test_fuse_log_depth() -> None:
    z, src = fuse_log_depth(1.0, 0.25, 1.2, 0.15, 0.4)
    assert src == FUSED and 1.1 < z < 1.2  # ближе к более точной монокулярной
    z, src = fuse_log_depth(1.0, 0.25, 2.0, 0.15, 0.4)
    assert (z, src) == (1.0, SIZE_PRIOR)


def test_model_input_size() -> None:
    assert model_input_size(1280, 720, 364) == (644, 364)
    w, h = model_input_size(640, 480, 266)
    assert w % 14 == 0 and h % 14 == 0 and h == 266


# --------------------------------------------------------------------------- оценщик


def check_scene(out: list[TrackedObject], cam: CameraIntrinsics, rel: float) -> None:
    by_id = {o.track_id: o for o in out}
    for b in SCENE:
        o = by_id[b.track_id]
        assert o.center_3d is not None and o.radius_m is not None
        assert o.center_3d[2] == pytest.approx(b.center[2], rel=rel)
        assert np.linalg.norm(o.center_3d - np.array(b.center)) < rel * b.center[2] + 1e-3
        assert o.radius_m == pytest.approx(b.diameter / 2, rel=rel)


def test_fused_scene_recovers_centers(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    model = FakeModel(cam, SCENE, FACE_E)
    est = estimator(depth_cfg, prompts, model)
    fr = frame(1)
    out = est.estimate(fr, [tracked(b, cam, fr) for b in SCENE], cam, pose_at(FACE_E))
    check_scene(out, cam, rel=0.02)
    assert {o.depth_source for o in out} == {FUSED}
    dbg = est.last_debug
    assert dbg is not None and dbg.model_ran and dbg.n_anchors == 4
    assert dbg.fit is not None and dbg.fit.b == pytest.approx(B_TRUE, rel=0.02)
    for t in dbg.tracks:
        assert t.z_mono is not None and t.z_size is not None


def test_monocular_fixes_wrong_size_prior(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    """Мяч в руке: бокс на 40% меньше → size prior даёт Z ×1.67. Монокулярная (leave-one-out) — верную."""
    model = FakeModel(cam, SCENE, FACE_E, shrink={2: 0.6})
    fr = frame(1)
    objs = [tracked(b, cam, fr, 0.6 if b.track_id == 2 else 1.0) for b in SCENE]
    mono = estimator(depth_cfg, prompts, model, method=MONOCULAR).estimate(fr, objs, cam, pose_at(FACE_E))
    toy = next(o for o in mono if o.track_id == 2)
    assert toy.center_3d is not None and toy.center_3d[2] == pytest.approx(1.0, rel=0.05)
    assert toy.depth_source == MONOCULAR
    # fused: расхождение ln(1.67) > max_disagreement → по правилу доверяем size prior
    fused = estimator(depth_cfg, prompts, model).estimate(fr, objs, cam, pose_at(FACE_E))
    toy = next(o for o in fused if o.track_id == 2)
    assert toy.depth_source == SIZE_PRIOR
    assert toy.center_3d is not None and toy.center_3d[2] == pytest.approx(1.0 / 0.6, rel=0.02)
    # остальные объекты от выброса не страдают (его якорь отброшен)
    for o in fused:
        if o.track_id != 2:
            b = next(b for b in SCENE if b.track_id == o.track_id)
            assert o.center_3d is not None and o.center_3d[2] == pytest.approx(b.center[2], rel=0.02)


def test_moderate_disagreement_is_fused(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    model = FakeModel(cam, SCENE, FACE_E, shrink={2: 0.85})
    fr = frame(1)
    objs = [tracked(b, cam, fr, 0.85 if b.track_id == 2 else 1.0) for b in SCENE]
    out = estimator(depth_cfg, prompts, model).estimate(fr, objs, cam, pose_at(FACE_E))
    toy = next(o for o in out if o.track_id == 2)
    assert toy.depth_source == FUSED
    assert toy.center_3d is not None and 1.0 < toy.center_3d[2] < 1.0 / 0.85


def test_without_face_uses_object_anchors_or_size_prior(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    fr = frame(1)
    out = estimator(depth_cfg, prompts, FakeModel(cam, SCENE, None)).estimate(
        fr, [tracked(b, cam, fr) for b in SCENE], cam, None
    )
    check_scene(out, cam, rel=0.02)
    one = [SCENE[1]]
    out = estimator(depth_cfg, prompts, FakeModel(cam, one, None)).estimate(
        fr, [tracked(b, cam, fr) for b in one], cam, None
    )
    assert out[0].depth_source == SIZE_PRIOR
    assert out[0].center_3d is not None and out[0].center_3d[2] == pytest.approx(1.0, rel=0.01)


def test_size_prior_method_never_calls_model(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    model = FakeModel(cam, SCENE, FACE_E)
    est = estimator(depth_cfg, prompts, model, method=SIZE_PRIOR)
    fr = frame(1)
    out = est.estimate(fr, [tracked(b, cam, fr) for b in SCENE], cam, pose_at(FACE_E))
    assert model.calls == 0
    check_scene(out, cam, rel=0.01)
    assert {o.depth_source for o in out} == {SIZE_PRIOR}


def test_model_every_n_steps_keeps_mono_per_track(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    model = FakeModel(cam, SCENE, FACE_E)
    est = estimator(depth_cfg, prompts, model, every_n_steps=3)
    sources = []
    for i in range(6):
        fr = frame(i)
        out = est.estimate(fr, [tracked(b, cam, fr) for b in SCENE], cam, pose_at(FACE_E))
        check_scene(out, cam, rel=0.02)
        sources.append({o.depth_source for o in out})
    assert model.calls == 2
    assert all(s == {FUSED} for s in sources)  # между запусками — сохранённая Z_mono трека


def test_held_track_is_not_recomputed(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    model = FakeModel(cam, SCENE, FACE_E)
    est = estimator(depth_cfg, prompts, model)
    f1 = frame(1)
    first = est.estimate(f1, [tracked(b, cam, f1) for b in SCENE], cam, pose_at(FACE_E))
    f2 = frame(2)
    held = [tracked(b, cam, f1) for b in SCENE]  # трекер отдаёт старое попадание (hold_s)
    second = est.estimate(f2, held, cam, pose_at(FACE_E))
    assert model.calls == 1
    for a, b in zip(first, second, strict=True):
        assert a.center_3d is not None and b.center_3d is not None
        assert np.array_equal(a.center_3d, b.center_3d) and a.radius_m == b.radius_m


def test_model_error_falls_back_to_size_prior(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    model = FakeModel(cam, SCENE, FACE_E)
    model.fail = True
    est = estimator(depth_cfg, prompts, model)
    fr = frame(1)
    out = est.estimate(fr, [tracked(b, cam, fr) for b in SCENE], cam, pose_at(FACE_E))
    assert est.model_errors == 1 and est.model_runs == 0
    assert {o.depth_source for o in out} == {SIZE_PRIOR}
    check_scene(out, cam, rel=0.01)


def test_track_smoothing_and_reset_on_new_id(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    est = estimator(depth_cfg, prompts, None, method=SIZE_PRIOR)
    b = SCENE[1]
    for i in range(10):
        fr = frame(i)
        est.estimate(fr, [tracked(b, cam, fr)], cam, None)
    jump = Ball(b.track_id, b.label, (b.center[0], b.center[1], 1.4), b.diameter)
    fr = frame(10)
    out = est.estimate(fr, [tracked(jump, cam, fr)], cam, None)
    z_same_id = out[0].center_3d[2]  # type: ignore[index]
    assert 1.0 < z_same_id < 1.4  # сглаживание по треку — не мгновенный скачок
    other = Ball(7, b.label, jump.center, b.diameter)
    out = est.estimate(fr, [tracked(other, cam, fr)], cam, None)
    assert out[0].center_3d[2] == pytest.approx(1.4, rel=0.01)  # type: ignore[index]  # новый ID — без истории


def test_track_summary_and_debug(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    est = estimator(depth_cfg, prompts, FakeModel(cam, SCENE, FACE_E))
    for i in range(3):
        fr = frame(i)
        est.estimate(fr, [tracked(b, cam, fr) for b in SCENE], cam, pose_at(FACE_E))
    summary = {s.key: s for s in est.track_summary()}
    assert set(summary) == {"ball#1", "toy#2", "fork#3"}
    assert summary["fork#3"].z_median == pytest.approx(1.45, rel=0.02)
    assert summary["fork#3"].z_mono_median == pytest.approx(1.45, rel=0.02)
    avg, p95 = est.model_ms_stats()
    assert est.model_runs == 3 and p95 >= avg >= 0.0


def test_unknown_label_without_model_is_left_as_is(
    cam: CameraIntrinsics, depth_cfg: DepthConfig, prompts: tuple[ObjectPrompt, ...]
) -> None:
    est = estimator(depth_cfg, prompts, None, method=SIZE_PRIOR)
    fr = frame(1)
    obj = replace(tracked(SCENE[0], cam, fr), label="cup")
    out = est.estimate(fr, [obj], cam, None)
    assert out[0].center_3d is None


def test_backproject_consistency(cam: CameraIntrinsics) -> None:
    """Центр — на луче центра бокса: проекция center_3d попадает в центр бокса."""
    b = SCENE[2]
    box = ball_box(b, cam)
    z = size_prior_depth(box, b.diameter, cam)
    assert z is not None
    P = backproject((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, z, cam)
    assert np.allclose(project(P, cam), [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    assert math.isclose(P[2], b.center[2], rel_tol=0.01)
