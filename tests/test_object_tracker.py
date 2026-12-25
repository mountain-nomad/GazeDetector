"""Этап 5: ByteTrack и фильтр лица на фейковых детекциях. Без ultralytics/supervision."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import TrackerConfig
from src.contracts import BBox, Detection, Frame
from src.object_tracker import ByteTracker, bbox_iou, filter_face_overlap

CFG = TrackerConfig(type="bytetrack", low_conf=0.1, match_iou=0.3, lost_buffer_s=2.0, min_hits=2, hold_s=0.6)
HIGH = 0.25
RATE_HZ = 5.0
_IMG = np.zeros((4, 4, 3), dtype=np.uint8)


def frame(i: int, rate_hz: float = RATE_HZ) -> Frame:
    return Frame(image=_IMG, ts=100.0 + i / rate_hz, wall_ts=i / rate_hz, idx=i * 6, source_id="test")


def det(box: BBox, label: str = "ball", score: float = 0.8) -> Detection:
    return Detection(bbox_px=box, label=label, score=score)


BALL: BBox = (100.0, 100.0, 160.0, 160.0)
TOY: BBox = (400.0, 300.0, 480.0, 380.0)


# --------------------------------------------------------------------------- IoU и фильтр лица


def test_bbox_iou() -> None:
    assert bbox_iou(BALL, BALL) == pytest.approx(1.0)
    assert bbox_iou(BALL, TOY) == 0.0
    assert bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert bbox_iou((0, 0, 0, 10), (0, 0, 0, 10)) == 0.0


def test_filter_face_overlap() -> None:
    face: BBox = (600.0, 100.0, 760.0, 300.0)
    on_face = det((610.0, 110.0, 750.0, 290.0), "toy")
    near_face = det((740.0, 250.0, 820.0, 330.0), "ball")
    far = det(BALL)
    kept = filter_face_overlap([on_face, near_face, far], face, 0.3)
    assert kept == [near_face, far]
    assert filter_face_overlap([on_face], None, 0.3) == [on_face]
    assert filter_face_overlap([on_face], face, 0.0) == [on_face]


# --------------------------------------------------------------------------- трекер


def test_track_confirmed_after_min_hits_and_id_starts_at_one() -> None:
    tr = ByteTracker(CFG, HIGH)
    assert tr.update([det(BALL)], frame(0)) == []
    out = tr.update([det(BALL)], frame(1))
    assert [(o.track_id, o.label) for o in out] == [(1, "ball")]
    assert out[0].center_3d is None and out[0].radius_m is None


def test_static_object_keeps_id_for_12s_with_dropouts_and_noise() -> None:
    rng = np.random.default_rng(1)
    tr = ByteTracker(CFG, HIGH)
    ids: set[int] = set()
    n = int(12 * RATE_HZ)
    for i in range(n):
        dets = []
        miss = rng.random() < 0.3 and i > 1
        if not miss:
            noise = rng.normal(0.0, 3.0, 4)
            box = tuple(float(v) for v in np.array(BALL) + noise)
            score = float(rng.uniform(0.15, 0.6))  # часть детекций — «low»
            dets.append(det(box, score=score))  # type: ignore[arg-type]
        ids.update(o.track_id for o in tr.update(dets, frame(i)))
    assert ids == {1}
    assert tr.tracks_created == 1
    assert tr.longest_track_s >= 10.0


def test_lost_longer_than_buffer_gets_new_id() -> None:
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL)], frame(0))
    assert tr.update([det(BALL)], frame(1))[0].track_id == 1
    gap = int(CFG.lost_buffer_s * RATE_HZ) + 2
    for i in range(2, 2 + gap):
        tr.update([], frame(i))
    i = 2 + gap
    tr.update([det(BALL)], frame(i))
    assert tr.update([det(BALL)], frame(i + 1))[0].track_id == 2


def test_lost_within_buffer_keeps_id() -> None:
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL)], frame(0))
    tr.update([det(BALL)], frame(1))
    for i in range(2, 2 + int(1.5 * RATE_HZ)):
        tr.update([], frame(i))
    out = tr.update([det(BALL)], frame(9))  # 1.6 с после последнего попадания
    assert [o.track_id for o in out] == [1]


def test_hold_returns_lost_track_with_last_box_then_hides_it() -> None:
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL)], frame(0))
    tr.update([det(BALL)], frame(1))
    held = tr.update([], frame(2))  # 0.2 с без попадания ≤ hold_s
    assert [o.track_id for o in held] == [1]
    assert held[0].bbox_px == BALL
    assert held[0].ts == frame(1).ts and held[0].frame_idx == frame(1).idx
    assert tr.update([], frame(5)) == []  # 0.8 с > hold_s, но трек ещё в буфере
    assert [o.track_id for o in tr.update([det(BALL)], frame(6))] == [1]


def test_two_objects_keep_their_ids() -> None:
    tr = ByteTracker(CFG, HIGH)
    for i in range(20):
        dets = [det(TOY, "toy"), det(BALL, "ball")] if i % 2 else [det(BALL, "ball"), det(TOY, "toy")]
        out = tr.update(dets, frame(i))
    assert {(o.track_id, o.label) for o in out} == {(1, "ball"), (2, "toy")}


def test_moving_object_is_followed() -> None:
    tr = ByteTracker(CFG, HIGH)
    for i in range(25):
        x = 100.0 + 15.0 * i  # 75 px/с при 5 Гц; IoU соседних боксов 60x60 ≈ 0.6
        out = tr.update([det((x, 100.0, x + 60.0, 160.0))], frame(i))
    assert [o.track_id for o in out] == [1]


def test_low_score_extends_but_does_not_create() -> None:
    tr = ByteTracker(CFG, HIGH)
    for i in range(5):
        assert tr.update([det(TOY, "toy", score=0.15)], frame(i)) == []
    tr.update([det(BALL)], frame(5))
    tr.update([det(BALL)], frame(6))
    for i in range(7, 40):  # 6.6 с только low-детекций
        out = tr.update([det(BALL, score=0.12)], frame(i))
    assert [o.track_id for o in out] == [1]
    assert out[0].score == pytest.approx(0.12)


def test_below_low_conf_is_ignored() -> None:
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL)], frame(0))
    tr.update([det(BALL)], frame(1))
    for i in range(2, 2 + int(3 * RATE_HZ)):
        tr.update([det(BALL, score=0.05)], frame(i))
    assert tr.tracks_created == 1
    i = 2 + int(3 * RATE_HZ)
    tr.update([det(BALL)], frame(i))
    assert tr.update([det(BALL)], frame(i + 1))[0].track_id == 2


def test_unconfirmed_noise_does_not_consume_ids() -> None:
    tr = ByteTracker(CFG, HIGH)
    for i in range(10):
        x = 50.0 + 200.0 * (i % 5)  # одиночные вспышки в разных местах
        tr.update([det((x, 500.0, x + 30.0, 530.0), "fork")], frame(i))
    assert tr.tracks_created == 0
    tr.update([det(BALL)], frame(10))
    assert tr.update([det(BALL)], frame(11))[0].track_id == 1


def test_label_flicker_keeps_id_and_majority_label() -> None:
    tr = ByteTracker(CFG, HIGH)
    labels = ["toy", "toy", "ball", "toy", "toy", "ball", "toy", "toy", "toy", "ball"]
    for i, label in enumerate(labels):
        out = tr.update([det(TOY, label, score=0.6)], frame(i))
    assert [(o.track_id, o.label) for o in out] == [(1, "toy")]


def test_object_fields_come_from_detection_frame() -> None:
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL, score=0.4)], frame(0))
    out = tr.update([det(BALL, score=0.7)], frame(1))
    o = out[0]
    assert (o.ts, o.frame_idx, o.score, o.bbox_px) == (frame(1).ts, frame(1).idx, 0.7, BALL)


def test_params_are_in_seconds_not_frames() -> None:
    """При вдвое меньшей частоте (2.5 Гц) пропуск 1.5 с всё ещё в буфере 2 с."""
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL)], frame(0, rate_hz=2.5))
    tr.update([det(BALL)], frame(1, rate_hz=2.5))
    out = tr.update([det(BALL)], frame(5, rate_hz=2.5))  # +1.6 с
    assert [o.track_id for o in out] == [1]


def test_time_going_backwards_resets() -> None:
    tr = ByteTracker(CFG, HIGH)
    tr.update([det(BALL)], frame(10))
    tr.update([det(BALL)], frame(11))
    assert tr.update([det(BALL)], frame(0)) == []  # сброс: трек снова неподтверждён
    assert tr.update([det(BALL)], frame(1))[0].track_id == 2


def test_low_conf_above_high_rejected() -> None:
    with pytest.raises(ValueError):
        ByteTracker(CFG, high_conf=0.05)
