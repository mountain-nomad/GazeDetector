"""Тесты этапа 3: топология лица (src/face_topology.py) — сверка с MediaPipe и изоляция от него."""

from __future__ import annotations

import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.face_topology import (
    CANONICAL_POINTS_M,
    EYE_CENTER_HEAD_M,
    IPD_CANONICAL_M,
    LEFT_EYE,
    LEFT_EYE_CORNERS,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    N_LANDMARKS,
    PNP_LANDMARKS,
    RIGHT_EYE,
    RIGHT_EYE_CORNERS,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / load_config(ROOT / "config.yaml").face.model_path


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
    # контур радужки идёт по кругу: соседние точки соединены → (0, 2) и (1, 3) — диаметры
    ring = {(c.start, c.end) for c in C.FACE_LANDMARKS_RIGHT_IRIS}
    assert all(
        (RIGHT_IRIS[i], RIGHT_IRIS[(i + 1) % 4]) in ring or (RIGHT_IRIS[(i + 1) % 4], RIGHT_IRIS[i]) in ring
        for i in range(4)
    )
    assert set(RIGHT_EYE_CORNERS) <= set(RIGHT_EYE)
    assert set(LEFT_EYE_CORNERS) <= set(LEFT_EYE)


def test_canonical_points_geometry() -> None:
    assert len(PNP_LANDMARKS) >= 20
    assert all(0 <= i < 468 for i in PNP_LANDMARKS)
    # симметрия модели и знаки осей: левый глаз человека — +X, лоб выше носа, нос впереди глаз
    assert CANONICAL_POINTS_M[263][0] > 0 > CANONICAL_POINTS_M[33][0]
    assert CANONICAL_POINTS_M[10][1] > CANONICAL_POINTS_M[1][1]
    assert CANONICAL_POINTS_M[1][2] > CANONICAL_POINTS_M[133][2]
    assert pytest.approx(0.063, abs=0.002) == IPD_CANONICAL_M
    assert EYE_CENTER_HEAD_M[0] == pytest.approx(0.0, abs=1e-9)


def _canonical_mesh_from_task(path: Path) -> np.ndarray:
    """Вершины канон. модели (см) из geometry_pipeline_metadata_landmarks.binarypb, protobuf вручную."""

    def varint(b: bytes, i: int) -> tuple[int, int]:
        r = s = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 0x7F) << s
            s += 7
            if c < 0x80:
                return r, i

    def fields(b: bytes) -> list[tuple[int, object]]:
        i, out = 0, []
        while i < len(b):
            key, i = varint(b, i)
            num, wire = key >> 3, key & 7
            v: object
            if wire == 0:
                v, i = varint(b, i)
            elif wire == 2:
                n, i = varint(b, i)
                v, i = b[i : i + n], i + n
            elif wire == 5:
                v, i = b[i : i + 4], i + 4
            elif wire == 1:
                v, i = b[i : i + 8], i + 8
            else:
                raise ValueError(f"unsupported wire type {wire}")
            out.append((num, v))
        return out

    data = zipfile.ZipFile(path).read("geometry_pipeline_metadata_landmarks.binarypb")
    mesh = next(v for n, v in fields(data) if n == 1)  # canonical_mesh
    floats = [struct.unpack("<f", v)[0] for n, v in fields(mesh) if n == 3]  # vertex_buffer (x,y,z,u,v)
    return np.array(floats, dtype=np.float64).reshape(-1, 5)[:, :3]


@pytest.mark.skipif(not MODEL.is_file(), reason="face model not downloaded")
def test_canonical_points_match_model_bundle() -> None:
    mesh_cm = _canonical_mesh_from_task(MODEL)
    assert mesh_cm.shape == (468, 3)
    for i, p in CANONICAL_POINTS_M.items():
        np.testing.assert_allclose(p, mesh_cm[i] / 100.0, atol=1e-6, err_msg=f"landmark {i}")


def test_geometry_head_pose_gaze_do_not_import_mediapipe() -> None:
    code = (
        "import sys; import src.face_topology, src.geometry, src.head_pose, src.filters, src.gaze_estimator; "
        "bad = [m for m in sys.modules if m.split('.')[0] == 'mediapipe']; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
