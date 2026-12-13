"""Тесты этапа 2: чистые функции face_landmarks без модели + дымовые тесты детектора с моделью.

Изображения людей не используются: только синтетические кадры (чёрный, шум).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import FaceRoiConfig, load_config
from src.contracts import Frame
from src.face_landmarks import (
    LEFT_EYE,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    N_LANDMARKS,
    RIGHT_EYE,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
    MediaPipeFaceDetector,
    RoiSelector,
    bbox_from_landmarks,
    blink_state,
    ensure_model,
    face_size_px,
    landmarks_to_px,
    next_ts_ms,
    search_rois,
    select_nearest,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
MODEL = ROOT / CFG.face.model_path


def square_face(cx: float, cy: float, half: float) -> np.ndarray:
    """Фейковое «лицо»: N_LANDMARKS точек в квадрате со стороной 2·half."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(-half, half, size=(N_LANDMARKS, 3)).astype(np.float32)
    pts[0] = (-half, -half, 0)
    pts[1] = (half, half, 0)
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


# --------------------------------------------------------------------------- чистые функции


def test_landmarks_to_px_scales_xyz_by_frame_size() -> None:
    norm = np.array([[0.5, 0.25, -0.1], [0.0, 1.0, 0.02]])
    px = landmarks_to_px(norm, 1280, 720)
    assert px.dtype == np.float32
    assert px.shape == (2, 3)
    np.testing.assert_allclose(px[0], [640.0, 180.0, -128.0], rtol=1e-6)
    np.testing.assert_allclose(px[1], [0.0, 720.0, 25.6], rtol=1e-6)


def test_landmarks_to_px_with_crop_offset() -> None:
    # вход — фрагмент 640×360 с началом (100, 50): z масштабируется шириной фрагмента
    px = landmarks_to_px(np.array([[0.5, 0.5, 0.1]]), 640, 360, (100, 50))
    np.testing.assert_allclose(px[0], [420.0, 230.0, 64.0], rtol=1e-6)


def test_landmarks_to_px_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        landmarks_to_px(np.zeros((5, 2)), 10, 10)


def test_bbox_from_landmarks_clipped_to_frame() -> None:
    px = np.array([[-10.0, 5.0, 0.0], [50.0, 80.0, 0.0], [120.0, 30.0, 0.0]], dtype=np.float32)
    assert bbox_from_landmarks(px, 100, 60) == (0.0, 5.0, 100.0, 60.0)


def test_face_size_is_bbox_diagonal() -> None:
    px = np.array([[0.0, 0.0, 0.0], [30.0, 40.0, 5.0]], dtype=np.float32)
    assert face_size_px(px) == pytest.approx(50.0)


def test_select_nearest_picks_biggest_face() -> None:
    small = square_face(200, 200, 40)
    big = square_face(800, 400, 120)
    medium = square_face(500, 300, 80)
    assert select_nearest([small, big, medium]) == 1
    assert select_nearest([small]) == 0
    with pytest.raises(ValueError):
        select_nearest([])


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [(0.9, 0.8, True), (0.1, 0.2, False), (0.95, 0.0, False), (0.6, 0.5, True), (0.5, 0.5, False)],
)
def test_blink_state_uses_mean_of_both_eyes(left: float, right: float, expected: bool) -> None:
    bl, br, is_blink = blink_state({"eyeBlinkLeft": left, "eyeBlinkRight": right}, 0.5)
    assert (bl, br, is_blink) == (left, right, expected)


def test_blink_state_missing_keys_mean_open_eyes() -> None:
    assert blink_state({}, 0.5) == (0.0, 0.0, False)


def test_next_ts_ms_strictly_increasing() -> None:
    assert next_ts_ms(1.234, None) == 1234
    assert next_ts_ms(1.234, 1234) == 1235  # одинаковый ts
    assert next_ts_ms(0.0, 5000) == 5001  # время ушло назад (файл заново)
    assert next_ts_ms(6.0, 5001) == 6000
    last = None
    for ts in (0.0, 0.0, 0.0005, 0.001, 0.001, 0.0):
        cur = next_ts_ms(ts, last)
        assert last is None or cur > last
        last = cur


def test_index_constants_match_mediapipe_topology() -> None:
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

    def ids(conns: object) -> set[int]:
        return {i for c in conns for i in (c.start, c.end)}  # type: ignore[attr-defined]

    assert set(LEFT_EYE) == ids(C.FACE_LANDMARKS_LEFT_EYE)
    assert set(RIGHT_EYE) == ids(C.FACE_LANDMARKS_RIGHT_EYE)
    assert set(LEFT_IRIS) == ids(C.FACE_LANDMARKS_LEFT_IRIS)
    assert set(RIGHT_IRIS) == ids(C.FACE_LANDMARKS_RIGHT_IRIS)
    assert (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER) == (468, 473)
    assert N_LANDMARKS == 478


def test_ensure_model_without_url_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="model_url"):
        ensure_model(tmp_path / "missing.task", "")


def test_ensure_model_existing_file_is_not_downloaded(tmp_path: Path) -> None:
    p = tmp_path / "m.task"
    p.write_bytes(b"x")
    assert ensure_model(p, "http://127.0.0.1:9/never") == p


# --------------------------------------------------------------------------- детектор (нужна модель)

needs_model = pytest.mark.skipif(not MODEL.is_file(), reason=f"no face model at {MODEL}")


def frame(img: np.ndarray, ts: float, idx: int) -> Frame:
    return Frame(image=img, ts=ts, wall_ts=ts, idx=idx, source_id="test")


@needs_model
def test_detector_no_face_returns_none_with_repeated_ts() -> None:
    cfg = replace(CFG.face, model_path=str(MODEL))
    rng = np.random.default_rng(1)
    black = np.zeros((360, 640, 3), dtype=np.uint8)
    with MediaPipeFaceDetector(cfg) as det:
        # одинаковый и убывающий ts не должен ронять VIDEO-режим
        for i, ts in enumerate((0.0, 0.0, 0.033, 0.01)):
            assert det.process(frame(black, ts, i)) is None
        noise = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
        assert det.process(frame(noise, 0.1, 10)) is None


@needs_model
def test_detector_closed_raises() -> None:
    det = MediaPipeFaceDetector(replace(CFG.face, model_path=str(MODEL)))
    det.close()
    det.close()  # повторный close безопасен
    with pytest.raises(RuntimeError):
        det.process(frame(np.zeros((10, 10, 3), dtype=np.uint8), 0.0, 0))


# --------------------------------------------------------------------------- фрагменты кадра (ROI)

ROI_CFG = FaceRoiConfig(
    search_zoom=2.0, edge_margin=0.1, max_face_fraction=0.5, full_check_s=1.0, nearer_face_ratio=1.25
)
W, H = 1280, 720


def test_search_rois_cover_frame_center_first() -> None:
    rois = search_rois(W, H, 2.0)
    assert len(rois) == 9
    assert all((cw, ch) == (640, 360) for _, _, cw, ch in rois)
    assert rois[0] == (320, 180, 640, 360)  # центральный — первым
    assert all(0 <= x <= W - cw and 0 <= y <= H - ch for x, y, cw, ch in rois)
    # перекрытие ≥50%: любое «лицо» размером ≤ четверти фрагмента целиком внутри какого-то фрагмента
    for fx in range(0, W - 160, 40):
        for fy in range(0, H - 90, 30):
            assert any(
                x <= fx and fx + 160 <= x + cw and y <= fy and fy + 90 <= y + ch for x, y, cw, ch in rois
            )
    assert search_rois(W, H, 1.0) == []


def test_roi_selector_search_alternates_full_and_crops() -> None:
    sel = RoiSelector(ROI_CFG)
    full = (0, 0, W, H)
    assert sel.current(W, H) == full
    seq = []
    for _ in range(6):
        sel.update(None)
        seq.append(sel.current(W, H))
    rois = search_rois(W, H, 2.0)
    assert seq == [rois[0], full, rois[1], full, rois[2], full]


def test_roi_selector_no_zoom_stays_full() -> None:
    sel = RoiSelector(replace(ROI_CFG, search_zoom=1.0))
    for _ in range(5):
        sel.update(None)
        assert sel.current(W, H) == (0, 0, W, H)


def test_roi_selector_keeps_crop_recenters_at_edge_and_returns_to_full() -> None:
    sel = RoiSelector(ROI_CFG)
    sel.current(W, H)
    sel.update(None)
    roi = sel.current(W, H)
    assert roi == (320, 180, 640, 360) and not sel.is_full
    # лицо внутри фрагмента — фрагмент не меняется (стабильный вход для трекера)
    sel.update((600.0, 300.0, 680.0, 400.0))
    assert sel.current(W, H) == roi
    # лицо у правого края фрагмента — перецентрирование вокруг лица
    sel.update((880.0, 300.0, 950.0, 400.0))
    assert sel.current(W, H) == (595, 170, 640, 360)
    # у края кадра — фрагмент прижат к границе
    sel.update((1200.0, 600.0, 1270.0, 700.0))
    assert sel.current(W, H) == (640, 360, 640, 360)
    # лицо больше max_face_fraction фрагмента — полный кадр
    sel.update((700.0, 380.0, 1100.0, 700.0))
    assert sel.is_full
    # на полном кадре лицо ведётся без изменений
    sel.update((10.0, 10.0, 60.0, 60.0))
    assert sel.is_full


def test_roi_selector_resets_on_frame_size_change() -> None:
    sel = RoiSelector(ROI_CFG)
    sel.current(W, H)
    sel.update(None)
    assert not sel.is_full
    assert sel.current(640, 480) == (0, 0, 640, 480)


def test_roi_selector_after_loss_retries_last_roi_then_nearest() -> None:
    sel = RoiSelector(ROI_CFG)
    sel.current(W, H)
    sel.update(None)
    sel.update((600.0, 300.0, 680.0, 400.0))
    sel.update((1200.0, 600.0, 1270.0, 700.0))  # перецентрирование в правый нижний угол
    corner = sel.current(W, H)
    assert corner == (640, 360, 640, 360)
    sel.update(None)  # потеря: сначала тот же фрагмент
    assert sel.current(W, H) == corner
    sel.update(None)
    assert sel.is_full
    sel.update(None)  # затем ближайший к последнему положению лица соседний фрагмент
    x, y, _, _ = sel.current(W, H)
    assert (x, y) in {(320, 360), (640, 180)}


def test_roi_selector_focus_on_nearer_face() -> None:
    sel = RoiSelector(ROI_CFG)
    sel.current(W, H)
    sel.focus((100.0, 100.0, 250.0, 260.0))  # лицо 150 px помещается во фрагмент 640×360
    assert sel.current(W, H) == (0, 0, 640, 360)
    sel.focus((500.0, 100.0, 900.0, 600.0))  # слишком крупное для фрагмента → полный кадр
    assert sel.is_full
