"""Этапы 5, 7: подписи объектов на зеркальном оверлее, текущая цель крупно."""

from __future__ import annotations

from dataclasses import replace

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


def test_current_target_in_big_green_letters_at_bottom() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    out_cfg = OutputConfig(log_path="x", overlay=True, mirror_display=True, events=EventsConfig(True))
    ov = Overlay(out_cfg)
    base = HudInfo(fps=30.0, connected=True, source_id="test", frame_size=(1280, 720))
    plain = ov.render(image, base)
    shown = ov.render(image, replace(base, target="BALL"))
    bottom = slice(int(720 * 0.75), 720)
    assert not plain[bottom].any()  # без цели низ кадра пуст
    green = (shown[bottom, :, 1] > 150) & (shown[bottom, :, 0] < 50) & (shown[bottom, :, 2] < 50)
    assert green.sum() > 2000  # крупные зелёные буквы
    cols = np.nonzero(green.any(axis=0))[0]
    assert abs((cols.min() + cols.max()) / 2 - 640) < 40  # по центру кадра
