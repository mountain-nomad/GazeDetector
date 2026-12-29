from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.config import (
    ConfigError,
    intrinsics_for,
    load_config,
    parse_config,
    resolve_source,
)
from src.contracts import CameraIntrinsics

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@pytest.fixture
def raw() -> dict[str, Any]:
    return copy.deepcopy(yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8")))


def test_repo_config_loads() -> None:
    cfg = load_config(REPO_CONFIG)
    assert cfg.source.type in {"webcam", "file", "url"}
    assert cfg.source.width == 1280 and cfg.source.height == 720
    assert cfg.source.reconnect.initial_delay_s <= cfg.source.reconnect.max_delay_s
    assert cfg.camera.intrinsics is None
    assert len(cfg.objects.prompts) >= 3
    assert {p.label for p in cfg.objects.prompts} >= {"ball", "toy", "fork"}
    assert all(isinstance(p.prompts, tuple) for p in cfg.objects.prompts)
    assert cfg.robot.offset_m == (0.0, 0.0, 0.0)
    assert cfg.debug.may_save_video is False
    assert cfg.gaze.smoothing.type == "one_euro"
    assert cfg.gaze.eyeball_center_offset_m == (0.0, 0.0027, -0.0069)
    assert (cfg.gaze.eye_offset_deg.yaw, cfg.gaze.eye_offset_deg.pitch) == (0.0, 0.0)
    assert cfg.gaze.eyeball_radius_m > cfg.face.iris_diameter_m / 2
    assert cfg.objects.detector.model.startswith("models/")
    assert cfg.objects.detector.background_prompts == ("person", "hand")
    assert cfg.objects.tracker.low_conf <= cfg.objects.detector.conf
    assert cfg.objects.tracker.hold_s <= cfg.objects.tracker.lost_buffer_s


def test_missing_file() -> None:
    with pytest.raises(ConfigError, match="cannot read config"):
        load_config("does/not/exist.yaml")


def test_fallback_intrinsics_from_hfov(raw: dict[str, Any]) -> None:
    cfg = parse_config(raw)
    cam = intrinsics_for(cfg.camera, 1280, 720)
    expected_f = 1280 / (2 * math.tan(math.radians(70.0) / 2))
    assert cam.fx == pytest.approx(expected_f)
    assert cam.fx == pytest.approx(914.0, abs=0.5)
    assert cam.fy == cam.fx
    assert (cam.cx, cam.cy) == (640.0, 360.0)
    assert (cam.width, cam.height) == (1280, 720)
    assert cam.dist == ()


def test_calibrated_intrinsics_same_size_and_scaled(raw: dict[str, Any]) -> None:
    raw["camera"]["intrinsics"] = {
        "fx": 1000.0,
        "fy": 1010.0,
        "cx": 650.0,
        "cy": 350.0,
        "width": 1280,
        "height": 720,
        "dist": [0.1, -0.05, 0.0, 0.0, 0.0],
    }
    cfg = parse_config(raw)
    same = intrinsics_for(cfg.camera, 1280, 720)
    assert same == cfg.camera.intrinsics
    half = intrinsics_for(cfg.camera, 640, 360)
    assert half == CameraIntrinsics(
        fx=500.0, fy=505.0, cx=325.0, cy=175.0, width=640, height=360, dist=(0.1, -0.05, 0.0, 0.0, 0.0)
    )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda r: r["objects"]["prompts"].append(dict(r["objects"]["prompts"][0])), "duplicates"),
        (lambda r: r["objects"]["prompts"][0].update(label="Robot"), "reserved"),
        (lambda r: r["objects"]["prompts"][0].update(label="no_face"), "reserved"),
        (lambda r: r["objects"]["prompts"][0].update(prompts=[]), "non-empty"),
        (lambda r: r["source"]["reconnect"].update(max_delay_s=0.1), "max_delay_s"),
        (lambda r: r["source"].update(type="usb"), "source.type"),
        (lambda r: r["source"].update(width=0), "source.width"),
        (lambda r: r["source"].update(fps="fast"), "source.fps"),
        (lambda r: r["source"].pop("height"), "source.height: missing"),
        (lambda r: r["camera"].update(hfov_deg=180), "camera.hfov_deg"),
        (lambda r: r["depth"].update(method="lidar"), "depth.method"),
        (lambda r: r["depth"].update(input_size=300), "multiple of 14"),
        (lambda r: r["depth"].update(every_n_steps=0), "depth.every_n_steps"),
        (lambda r: r["depth"].update(inner_frac=0), "depth.inner_frac"),
        (lambda r: r["depth"]["track_smoothing"].pop("beta"), "depth.track_smoothing.beta: missing"),
        (lambda r: r["depth"].pop("cache_dir"), "depth.cache_dir: missing"),
        (lambda r: r["decision"].update(theta_base_deg=30.0), "theta_base_deg"),
        (lambda r: r["robot"].update(offset_m=[0, 0]), "robot.offset_m"),
        (lambda r: r["debug"].update(enabled="yes"), "debug.enabled"),
        (lambda r: r["head_pose"].update(depth_method="stereo"), "head_pose.depth_method"),
        (lambda r: r["head_pose"]["depth_rel_sigma"].update(iris=0), "head_pose.depth_rel_sigma.iris"),
        (lambda r: r["head_pose"]["depth_rel_sigma"].pop("pnp"), "depth_rel_sigma.pnp: missing"),
        (lambda r: r["head_pose"].update(max_reproj_rel=0), "head_pose.max_reproj_rel"),
        (lambda r: r["head_pose"]["smoothing"].update(min_cutoff=0), "head_pose.smoothing.min_cutoff"),
        (lambda r: r.pop("head_pose"), "head_pose: missing"),
        (lambda r: r["gaze"]["smoothing"].update(type="kalman"), "gaze.smoothing.type"),
        (lambda r: r["gaze"]["eye_offset_deg"].pop("pitch"), "gaze.eye_offset_deg.pitch: missing"),
        (lambda r: r["gaze"]["eye_offset_deg"].update(yaw=90), "gaze.eye_offset_deg.yaw"),
        (lambda r: r["gaze"].update(eyeball_radius_m=0), "gaze.eyeball_radius_m"),
        (lambda r: r["gaze"].update(eyeball_center_offset_m=[0, 0]), "gaze.eyeball_center_offset_m"),
        (lambda r: r["gaze"].update(eyeball_center_offset_m=[0, 0, 0.5]), r"eyeball_center_offset_m\[2\]"),
        (lambda r: r["gaze"].update(min_eye_width_px=0), "gaze.min_eye_width_px"),
        (lambda r: r["objects"]["tracker"].update(type="sort"), "objects.tracker.type"),
        (lambda r: r["objects"]["tracker"].update(low_conf=0.5), "low_conf: must be <="),
        (lambda r: r["objects"]["tracker"].update(hold_s=5.0), "hold_s: must be <="),
        (lambda r: r["objects"]["tracker"].update(min_hits=0), "objects.tracker.min_hits"),
        (lambda r: r["objects"]["tracker"].pop("lost_buffer_s"), "lost_buffer_s: missing"),
        (lambda r: r["objects"]["detector"].pop("background_prompts"), "background_prompts: missing"),
        (lambda r: r["objects"]["detector"].update(background_prompts=["person", ""]), "background_prompts"),
        (lambda r: r["objects"]["detector"].update(agnostic_nms="yes"), "agnostic_nms"),
        (lambda r: r["objects"]["detector"].update(threads=-1), "objects.detector.threads"),
        (lambda r: r["objects"]["detector"].update(background_prompts=["Ball"]), "prompt 'Ball' is used by"),
        (lambda r: r["objects"]["prompts"][1].update(prompts=["toy", "fork"]), "prompt 'fork' is used by"),
    ],
)
def test_invalid_config(raw: dict[str, Any], mutate: Any, match: str) -> None:
    mutate(raw)
    with pytest.raises(ConfigError, match=match):
        parse_config(raw)


def test_unknown_key_is_warning(raw: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    raw["source"]["future_option"] = 1
    raw["new_section"] = {"a": 1}
    with caplog.at_level(logging.WARNING, logger="src.config"):
        parse_config(raw)
    assert "source.future_option" in caplog.text
    assert "new_section" in caplog.text


@pytest.mark.parametrize(
    ("value", "expected_type", "field", "expected"),
    [
        ("0", "webcam", "webcam_index", 0),
        ("2", "webcam", "webcam_index", 2),
        ("rtsp://user:pw@10.0.0.5:554/stream", "url", "url", "rtsp://user:pw@10.0.0.5:554/stream"),
        ("https://example.com/cam.mjpg", "url", "url", "https://example.com/cam.mjpg"),
        ("recordings/a.mp4", "file", "file_path", "recordings/a.mp4"),
    ],
)
def test_resolve_source(
    raw: dict[str, Any], value: str, expected_type: str, field: str, expected: Any
) -> None:
    cfg = parse_config(raw)
    src = resolve_source(cfg.source, value)
    assert src.type == expected_type
    assert getattr(src, field) == expected
    assert src.width == cfg.source.width  # остальные поля сохраняются


def test_resolve_source_none_keeps_config(raw: dict[str, Any]) -> None:
    cfg = parse_config(raw)
    assert resolve_source(cfg.source, None) is cfg.source


def test_new_object_only_via_config(raw: dict[str, Any]) -> None:
    # label, которого нет в config.yaml (словарь объектов пользователь расширяет сам)
    assert all(p["label"] != "umbrella" for p in raw["objects"]["prompts"])
    raw["objects"]["prompts"].append(
        {"label": "umbrella", "prompts": ["umbrella", "folded umbrella"], "typical_size_m": 0.3}
    )
    cfg = parse_config(raw)
    assert cfg.objects.prompts[-1].label == "umbrella"
    assert cfg.objects.prompts[-1].prompts == ("umbrella", "folded umbrella")
