"""Визуализация (FR-7). Этап 1: HUD с FPS и статусом источника. Этап 2: точки век и радужек, bbox лица.
Этап 3: точка E и оси головы (X — красная, Y — зелёная, forward — синяя).

Порядок отрисовки в `Overlay.render` (сохранять на следующих этапах):
1. копия незеркального кадра;
2. геометрия в координатах исходного кадра (`_draw_scene`: точки лица, боксы, векторы — этапы 2–8);
3. зеркалирование, если `output.mirror_display`;
4. HUD-текст поверх уже зеркального изображения (иначе текст был бы перевёрнут).
Здесь только рисование; `cv2.imshow` вызывает `main.py` из главного потока.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from src.config import OutputConfig
from src.contracts import CameraIntrinsics, FaceLandmarks, HeadPose
from src.face_topology import (
    LEFT_EYE,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    RIGHT_EYE,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
)
from src.geometry import project

Image = NDArray[np.uint8]

_GREEN = (0, 200, 0)
_RED = (0, 0, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_YELLOW = (0, 220, 255)
_GREY = (160, 160, 160)
_BLUE = (255, 120, 0)
_MAGENTA = (255, 0, 255)
_AXIS_M = 0.06
"""Длина осей X/Y головы на оверлее, м."""
_FORWARD_M = 0.15
"""Длина луча forward, м."""
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True, slots=True)
class HudInfo:
    """Что показать в HUD."""

    fps: float
    connected: bool
    source_id: str
    frame_size: tuple[int, int] | None
    """Фактический (width, height) кадра источника."""
    extra_lines: tuple[str, ...] = ()
    """Дополнительные строки (следующие этапы: Гц объектов, задержка, текущая цель…)."""


class Overlay:
    def __init__(self, cfg: OutputConfig) -> None:
        self._enabled = cfg.overlay
        self._mirror = cfg.mirror_display

    def render(
        self,
        image: Image | None,
        hud: HudInfo,
        fallback_size: tuple[int, int] = (1280, 720),
        face: FaceLandmarks | None = None,
        pose: HeadPose | None = None,
        cam: CameraIntrinsics | None = None,
    ) -> Image:
        """Картинка для показа. `image=None` → заглушка размера `fallback_size` (w, h), пока нет сигнала.

        `face` — точки лица этого кадра (этап 2), `pose` — поза головы (этап 3, рисуется при заданной `cam`);
        всё рисуется в координатах исходного кадра до зеркалирования.
        """
        if image is None:
            canvas = self._placeholder(fallback_size)
        else:
            canvas = image.copy()
            if self._enabled:
                self._draw_scene(canvas, face, pose, cam)
            if self._mirror:
                canvas = cv2.flip(canvas, 1)
        if self._enabled or image is None:
            self._draw_hud(canvas, hud)
        return canvas

    # ------------------------------------------------------------------ шаги отрисовки

    def _draw_scene(
        self,
        canvas: Image,
        face: FaceLandmarks | None,
        pose: HeadPose | None = None,
        cam: CameraIntrinsics | None = None,
    ) -> None:
        """Геометрия в координатах исходного (незеркального) кадра. Этап 2: лицо. Этап 3: поза головы."""
        if face is not None:
            _draw_face(canvas, face)
        if pose is not None and cam is not None:
            _draw_head_pose(canvas, pose, cam)

    def _draw_hud(self, canvas: Image, hud: HudInfo) -> None:
        scale = _font_scale(canvas)
        status, color = ("CONNECTED", _GREEN) if hud.connected else ("RECONNECTING...", _RED)
        size = f"{hud.frame_size[0]}x{hud.frame_size[1]}" if hud.frame_size else "-"
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"FPS {hud.fps:5.1f}", _WHITE),
            (status, color),
            (f"{hud.source_id}  {size}", _WHITE),
            *((line, _WHITE) for line in hud.extra_lines),
        ]
        x = int(12 * scale / 0.7)
        step = int(30 * scale / 0.7)
        y = step
        for text, col in lines:
            _put_text(canvas, text, (x, y), scale, col)
            y += step

    def _placeholder(self, size: tuple[int, int]) -> Image:
        w, h = size
        canvas = np.full((h, w, 3), 40, dtype=np.uint8)
        scale = _font_scale(canvas) * 1.3
        text = "NO SIGNAL - RECONNECTING..."
        (tw, th), _ = cv2.getTextSize(text, _FONT, scale, 2)
        _put_text(canvas, text, ((w - tw) // 2, (h + th) // 2), scale, _RED)
        return canvas


def _draw_face(canvas: Image, face: FaceLandmarks) -> None:
    """bbox лица, точки век (красные при моргании), окружности радужек и их центры."""
    pts = face.landmarks_px
    lw = max(1, round(canvas.shape[1] / 1280))
    x1, y1, x2, y2 = (round(v) for v in face.bbox_px)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), _GREY, lw, cv2.LINE_AA)
    eye_color = _RED if face.is_blink else _GREEN
    for idx in (*LEFT_EYE, *RIGHT_EYE):
        x, y = pts[idx, 0], pts[idx, 1]
        cv2.circle(canvas, (round(x), round(y)), lw + 1, eye_color, -1, cv2.LINE_AA)
    for center, ring in ((LEFT_IRIS_CENTER, LEFT_IRIS), (RIGHT_IRIS_CENTER, RIGHT_IRIS)):
        cx, cy = float(pts[center, 0]), float(pts[center, 1])
        # радиус радужки — среднее расстояние от центра до 4 точек контура
        r = float(np.mean(np.hypot(pts[list(ring), 0] - cx, pts[list(ring), 1] - cy)))
        c = (round(cx), round(cy))
        cv2.circle(canvas, c, max(1, round(r)), _YELLOW, lw, cv2.LINE_AA)
        cv2.circle(canvas, c, lw + 1, _YELLOW, -1, cv2.LINE_AA)


def _draw_head_pose(canvas: Image, pose: HeadPose, cam: CameraIntrinsics) -> None:
    """Точка E и оси головы из неё: X (к левому глазу человека), Y (вверх по лицу), forward."""
    lw = max(1, round(canvas.shape[1] / 1280))
    E = pose.eye_center
    ends = [
        (E + _AXIS_M * pose.R[:, 0], _RED),
        (E + _AXIS_M * pose.R[:, 1], _GREEN),
        (E + _FORWARD_M * pose.forward, _BLUE),
    ]
    if E[2] <= 0:
        return
    e_px = project(E, cam)
    e = (round(float(e_px[0])), round(float(e_px[1])))
    for end, color in ends:
        if end[2] <= 0.01:
            continue
        p = project(end, cam)
        cv2.line(canvas, e, (round(float(p[0])), round(float(p[1]))), color, lw + 1, cv2.LINE_AA)
    cv2.circle(canvas, e, lw + 2, _MAGENTA, -1, cv2.LINE_AA)


def _font_scale(canvas: Image) -> float:
    return max(0.45, 0.7 * canvas.shape[1] / 1280)


def _put_text(
    canvas: Image, text: str, org: tuple[int, int], scale: float, color: tuple[int, int, int]
) -> None:
    """Текст с тёмной обводкой — читается на любом фоне."""
    thickness = max(1, round(2 * scale / 0.7))
    cv2.putText(canvas, text, org, _FONT, scale, _BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, _FONT, scale, color, thickness, cv2.LINE_AA)
