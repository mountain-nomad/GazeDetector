"""Этап 5: чистые функции детектора. Без ultralytics/torch."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from src.config import ObjectPrompt
from src.object_detector import build_vocabulary, resolve_device, to_detections

PROMPTS = (
    ObjectPrompt(label="ball", prompts=("ball",), typical_size_m=0.2),
    ObjectPrompt(label="toy", prompts=("toy", "stuffed toy", "plush toy"), typical_size_m=0.15),
    ObjectPrompt(label="fork", prompts=("fork",), typical_size_m=0.18),
)


def test_module_does_not_import_ultralytics() -> None:
    assert sys.modules.get("ultralytics") is None
    assert sys.modules.get("torch") is None


def test_vocabulary_synonyms_map_to_one_label_and_background_to_none() -> None:
    texts, labels = build_vocabulary(PROMPTS, ("person", "hand"))
    assert texts == ["ball", "toy", "stuffed toy", "plush toy", "fork", "person", "hand"]
    assert labels == ["ball", "toy", "toy", "toy", "fork", None, None]


def test_vocabulary_dedups_texts_case_insensitive() -> None:
    prompts = (ObjectPrompt(label="cup", prompts=("cup", "Cup", "mug"), typical_size_m=0.1),)
    texts, labels = build_vocabulary(prompts)
    assert texts == ["cup", "mug"]
    assert labels == ["cup", "cup"]


def test_vocabulary_without_objects_fails() -> None:
    with pytest.raises(ValueError):
        build_vocabulary((), ("person",))


def test_to_detections_maps_labels_drops_background_and_low_scores() -> None:
    _, labels = build_vocabulary(PROMPTS, ("person", "hand"))
    xyxy = [[10, 10, 50, 50], [100, 100, 200, 200], [0, 0, 600, 700], [300, 300, 340, 330], [5, 5, 9, 9]]
    cls = [2, 0, 5, 4, 1]  # stuffed toy, ball, person, fork, toy
    conf = [0.5, 0.9, 0.95, 0.05, 0.3]
    dets = to_detections(xyxy, cls, conf, labels, min_conf=0.1)
    assert [(d.label, d.score) for d in dets] == [("ball", 0.9), ("toy", 0.5), ("toy", 0.3)]
    assert dets[0].bbox_px == (100.0, 100.0, 200.0, 200.0)


def test_to_detections_clips_to_frame_and_drops_degenerate() -> None:
    labels = ["ball"]
    dets = to_detections(
        [[-20, -5, 50, 40], [1270, 10, 1400, 60], [1300, 10, 1400, 60]],
        [0, 0, 0],
        [0.8, 0.7, 0.6],
        labels,
        min_conf=0.1,
        frame_size=(1280, 720),
    )
    assert [d.bbox_px for d in dets] == [(0.0, 0.0, 50.0, 40.0), (1270.0, 10.0, 1280.0, 60.0)]


def test_to_detections_ignores_unknown_class_and_empty_input() -> None:
    assert to_detections([[0, 0, 10, 10]], [7], [0.9], ["ball"], min_conf=0.1) == []
    assert to_detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0), ["ball"], min_conf=0.1) == []


def test_to_detections_length_mismatch() -> None:
    with pytest.raises(ValueError):
        to_detections([[0, 0, 10, 10]], [0, 0], [0.9], ["ball"], min_conf=0.1)


@pytest.mark.parametrize(
    ("requested", "mps", "cuda", "expected"),
    [
        ("auto", True, False, "mps"),
        ("auto", True, True, "cuda"),
        ("auto", False, False, "cpu"),
        ("mps", False, False, "cpu"),
        ("cuda", True, False, "cpu"),
        ("cpu", True, True, "cpu"),
        ("mps", True, False, "mps"),
    ],
)
def test_resolve_device(requested: str, mps: bool, cuda: bool, expected: str) -> None:
    assert resolve_device(requested, mps_ok=mps, cuda_ok=cuda) == expected
