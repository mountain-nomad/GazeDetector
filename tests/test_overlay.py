"""Этап 5: подписи объектов на зеркальном оверлее."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import EventsConfig, OutputConfig
from src.contracts import TrackedObject
from src.overlay import HudInfo, Overlay, label_color, mirror_box, object_caption


def obj(box: tuple[float, float, float, float], label: str = "ball", tid: int = 3) -> TrackedObject:
    return TrackedObject(track_id=tid, label=label, bbox_px=box, score=0.62, frame_idx=0, ts=0.0)


def test_mirror_box_matches_cv2_flip() -> None:
    w = 1280
    box = (100.0, 50.0, 300.0, 200.0)
    m = mirror_box(box, w)
    assert m == (w - 1 - 300.0, 50.0, w - 1 - 100.0, 200.0)
    assert mirror_box(m, w) == box
    # пиксель x в исходном кадре оказывается в w − 1 − x после cv2.flip(…, 1)
    img = np.zeros((4, w, 3), dtype=np.uint8)
    img[:, 100] = 255
    assert int(np.argmax(cv2.flip(img, 1)[0, :, 0])) == round(mirror_box(box, w)[2])


def test_caption_and_color_are_stable() -> None:
    assert object_caption(obj((0, 0, 1, 1))) == "BALL #3 0.62"
    assert label_color("ball") == label_color("ball")


def test_render_with_objects_mirrored_and_not() -> None:
    hud = HudInfo(fps=30.0, connected=True, source_id="test", frame_size=(640, 360))
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    objects = (obj((10.0, 5.0, 100.0, 80.0)), obj((500.0, 200.0, 630.0, 350.0), "toy", 4))
    for mirror in (True, False):
        out_cfg = OutputConfig(log_path="x", overlay=True, mirror_display=mirror, events=EventsConfig(True))
        ov = Overlay(out_cfg)
        out = ov.render(image, hud, objects=objects)
        assert out.shape == image.shape and out.any()
        stale = ov.render(image, hud, objects=objects, objects_stale=True)
        assert stale.shape == image.shape
    assert not image.any()  # исходный кадр не тронут
