"""Визуализация (FR-7). Начальная версия этапа 1: HUD с FPS и статусом источника.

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

Image = NDArray[np.uint8]

_GREEN = (0, 200, 0)
_RED = (0, 0, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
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
        self, image: Image | None, hud: HudInfo, fallback_size: tuple[int, int] = (1280, 720)
    ) -> Image:
        """Картинка для показа. `image=None` → заглушка размера `fallback_size` (w, h), пока нет сигнала."""
        if image is None:
            canvas = self._placeholder(fallback_size)
        else:
            canvas = image.copy()
            if self._enabled:
                self._draw_scene(canvas)
            if self._mirror:
                canvas = cv2.flip(canvas, 1)
        if self._enabled or image is None:
            self._draw_hud(canvas, hud)
        return canvas

    # ------------------------------------------------------------------ шаги отрисовки

    def _draw_scene(self, canvas: Image) -> None:
        """Геометрия в координатах исходного (незеркального) кадра. Этап 1: пусто."""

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


def _font_scale(canvas: Image) -> float:
    return max(0.45, 0.7 * canvas.shape[1] / 1280)


def _put_text(
    canvas: Image, text: str, org: tuple[int, int], scale: float, color: tuple[int, int, int]
) -> None:
    """Текст с тёмной обводкой — читается на любом фоне."""
    thickness = max(1, round(2 * scale / 0.7))
    cv2.putText(canvas, text, org, _FONT, scale, _BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, _FONT, scale, color, thickness, cv2.LINE_AA)
