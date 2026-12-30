"""Этапы 5, 7, 8: подписи объектов на зеркальном оверлее, текущая цель крупно, векторы решения C и V."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.config import EventsConfig, OutputConfig
from src.contracts import CameraIntrinsics, GazeObs, TrackedObject
from src.geometry import backproject, normalize, project
from src.overlay import DecisionVis, HudInfo, Overlay, label_color, mirror_box, object_caption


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


# --------------------------------------------------------------------------- этап 8: векторы решения

CAM = CameraIntrinsics(fx=900.0, fy=900.0, cx=640.0, cy=360.0, width=1280, height=720)
E = np.array([0.1, 0.05, 0.6])
ROBOT = np.zeros(3)
SCENE = slice(150, 720)
"""Строки кадра ниже HUD."""


def green(img: np.ndarray) -> np.ndarray:
    return (img[..., 1] > 150) & (img[..., 0] < 60) & (img[..., 2] < 60)


def white(img: np.ndarray) -> np.ndarray:
    return (img > 220).all(axis=-1)


def test_decision_vectors_and_chosen_box() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    hud = HudInfo(fps=30.0, connected=True, source_id="test", frame_size=(1280, 720))
    ov = Overlay(OutputConfig(log_path="x", overlay=True, mirror_display=False, events=EventsConfig(True)))
    ball = obj((300.0, 500.0, 400.0, 600.0), tid=3)
    ball_T = backproject(350.0, 550.0, 0.9, CAM)
    # взгляд вверх-вправо — стрелка G не ложится на V
    gaze = GazeObs(frame_idx=0, ts=0.0, E=E, G=normalize([0.6, -0.6, -0.5]), confidence=1.0, is_blink=False)

    def render(vis: DecisionVis | None, mirror: bool = False) -> np.ndarray:
        o = ov if not mirror else Overlay(replace(ov_cfg, mirror_display=True))
        return o.render(image, hud, cam=CAM, gaze=gaze, objects=(ball,), decision=vis)

    ov_cfg = OutputConfig(log_path="x", overlay=True, mirror_display=False, events=EventsConfig(True))
    plain = render(None)
    nothing = render(DecisionVis(robot_pos=ROBOT))  # NONE: только стрелка C (белая)
    assert white(nothing).sum() > white(plain).sum()
    assert not green(nothing[SCENE]).any()  # зелёный в HUD — статус CONNECTED

    # Выбран объект: зелёная линия V из E в центр объекта и подсвеченный бокс.
    chosen = render(
        DecisionVis(robot_pos=ROBOT, chosen_pos=ball_T, chosen_track_id=3, theta_deg=2.0, thr_deg=12.0)
    )
    e_px, t_px = project(E, CAM), project(ball_T, CAM)
    mid = np.round((e_px + t_px) / 2).astype(int)
    assert green(chosen[mid[1] - 2 : mid[1] + 3, mid[0] - 2 : mid[0] + 3]).any()
    box = (slice(490, 611), slice(290, 411))
    assert white(chosen[box]).sum() > white(nothing[box]).sum() + 200

    # Выбран робот при offset 0 (T_robot в центре проекции): без деления на ноль, стрелка C зелёная у E.
    robot = render(DecisionVis(robot_pos=ROBOT, chosen_pos=ROBOT, chosen_track_id=None, theta_deg=1.0))
    u, v = (round(float(x)) for x in e_px)
    assert green(robot[v - 80 : v + 80, u - 120 : u + 40]).sum() > 50
    assert white(robot[box]).sum() == white(nothing[box]).sum()  # бокс не подсвечен

    mirrored = render(DecisionVis(robot_pos=ROBOT, chosen_pos=ball_T, chosen_track_id=3), mirror=True)
    assert green(mirrored[SCENE]).sum() == pytest.approx(green(chosen[SCENE]).sum(), rel=0.2)
    assert not image.any()
