"""Визуализация (FR-7). Этап 1: HUD с FPS и статусом источника. Этап 2: точки век и радужек, bbox лица.
Этап 3: точка E и оси головы (X — красная, Y — зелёная, forward — синяя).
Этап 4: стрелка взгляда G из E (циан; серый при моргании / confidence 0) и тонкие стрелки каждого глаза.
Этап 5: боксы объектов (цвет по label; серые, если снапшот устарел) и подписи `BALL #3 0.62`.
Этап 7: текущий результат (цель последней секунды) — крупными зелёными буквами внизу по центру.
Этап 8 (FR-7): векторы решения из E — C (стрелка к роботу: белая, зелёная при выбранном роботе) и V (линия к
центру выбранного объекта, зелёная), подсветка бокса выбранной цели; θ выбранной цели — в HUD (`main.py`).

Порядок отрисовки в `Overlay.render` (сохранять на следующих этапах):
1. копия незеркального кадра;
2. геометрия в координатах исходного кадра (`_draw_scene`: точки лица, боксы, векторы — этапы 2–8);
3. зеркалирование, если `output.mirror_display`;
4. подписи к геометрии (label/ID объектов) — в зеркальных координатах (`mirror_box`), иначе текст
   был бы перевёрнут;
5. HUD-текст поверх уже зеркального изображения.
Здесь только рисование; `cv2.imshow` вызывает `main.py` из главного потока.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from src.config import OutputConfig
from src.contracts import (
    BBox,
    CameraIntrinsics,
    FaceLandmarks,
    GazeObs,
    HeadPose,
    TrackedObject,
    Vec3,
    target_name,
)
from src.face_topology import (
    LEFT_EYE,
    LEFT_IRIS,
    LEFT_IRIS_CENTER,
    RIGHT_EYE,
    RIGHT_IRIS,
    RIGHT_IRIS_CENTER,
)
from src.geometry import normalize, project

Image = NDArray[np.uint8]

_GREEN = (0, 200, 0)
_RED = (0, 0, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_YELLOW = (0, 220, 255)
_GREY = (160, 160, 160)
_BLUE = (255, 120, 0)
_MAGENTA = (255, 0, 255)
_CYAN = (255, 255, 0)
_AXIS_M = 0.06
"""Длина осей X/Y головы на оверлее, м."""
_FORWARD_M = 0.15
"""Длина луча forward, м."""
_GAZE_ARROW = 0.35
"""Длина стрелки взгляда G при взгляде поперёк оси камеры, доля ширины кадра."""
_EYE_ARROW = 0.12
"""То же для стрелок отдельных глаз."""
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_TARGET_SCALE = 3.0
"""Масштаб шрифта текущей цели при ширине кадра 1280 px."""
_LABEL_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 165, 255),  # оранжевый
    (255, 0, 200),  # фиолетовый
    (0, 255, 120),  # салатовый
    (255, 160, 60),  # голубой
    (60, 60, 255),  # красный
    (0, 230, 230),  # жёлтый
    (200, 120, 255),  # розовый
)
"""Цвета боксов: label → цвет по crc32 (стабильно между запусками)."""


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
    target: str | None = None
    """Этап 7: текущий результат (ROBOT / BALL / NONE / NO_FACE) — крупно внизу; None — не показывать."""


@dataclass(frozen=True, slots=True, eq=False)
class DecisionVis:
    """Этап 8: что нарисовать о решении кадра (из `GazeDecisionEngine.last_debug`)."""

    robot_pos: Vec3
    """T_robot, м (при нулевом offset — центр камеры: проецировать нельзя, рисуется направлением)."""
    chosen_pos: Vec3 | None = None
    """Центр выбранной цели, м; None — цели нет (NONE / NO_FACE)."""
    chosen_track_id: int | None = None
    """ID выбранного объекта; None при заданном `chosen_pos` — выбран робот."""
    theta_deg: float | None = None
    thr_deg: float | None = None

    @property
    def robot_chosen(self) -> bool:
        return self.chosen_pos is not None and self.chosen_track_id is None

    @property
    def object_id(self) -> int | None:
        """ID выбранного объекта или None."""
        return self.chosen_track_id if self.chosen_pos is not None else None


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
        gaze: GazeObs | None = None,
        eye_rays: Sequence[tuple[Vec3, Vec3]] = (),
        objects: Sequence[TrackedObject] = (),
        objects_stale: bool = False,
        decision: DecisionVis | None = None,
    ) -> Image:
        """Картинка для показа. `image=None` → заглушка размера `fallback_size` (w, h), пока нет сигнала.

        `face` — точки лица этого кадра (этап 2), `pose` — поза головы (этап 3), `gaze` — взгляд (этап 4),
        `eye_rays` — (начало, направление) лучей отдельных глаз для отладки; 3D рисуется при заданной `cam`.
        `objects` — объекты последнего снапшота (этап 5), `objects_stale` — снапшот старше `stale_after_s`.
        `decision` — векторы C/V и выбранная цель кадра (этап 8).
        Геометрия рисуется в координатах исходного кадра до зеркалирования, подписи — после.
        """
        if image is None:
            canvas = self._placeholder(fallback_size)
        else:
            canvas = image.copy()
            if self._enabled:
                chosen_id = decision.object_id if decision is not None and not objects_stale else None
                _draw_object_boxes(canvas, objects, objects_stale, chosen_id)
                self._draw_scene(canvas, face, pose, cam, gaze, eye_rays, decision)
            if self._mirror:
                canvas = cv2.flip(canvas, 1)
            if self._enabled:
                _draw_object_labels(canvas, objects, objects_stale, mirrored=self._mirror)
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
        gaze: GazeObs | None = None,
        eye_rays: Sequence[tuple[Vec3, Vec3]] = (),
        decision: DecisionVis | None = None,
    ) -> None:
        """Геометрия в координатах исходного (незеркального) кадра.

        Этапы 2–4: лицо, поза головы, взгляд; этап 8: векторы решения C и V (под стрелкой G).
        """
        if face is not None:
            _draw_face(canvas, face)
        if pose is not None and cam is not None:
            _draw_head_pose(canvas, pose, cam)
        if gaze is not None and cam is not None:
            if decision is not None:
                _draw_decision(canvas, gaze.E, decision, cam)
            _draw_gaze(canvas, gaze, eye_rays, cam)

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
        if hud.target:
            _draw_target(canvas, hud.target)

    def _placeholder(self, size: tuple[int, int]) -> Image:
        w, h = size
        canvas = np.full((h, w, 3), 40, dtype=np.uint8)
        scale = _font_scale(canvas) * 1.3
        text = "NO SIGNAL - RECONNECTING..."
        (tw, th), _ = cv2.getTextSize(text, _FONT, scale, 2)
        _put_text(canvas, text, ((w - tw) // 2, (h + th) // 2), scale, _RED)
        return canvas


def _draw_target(canvas: Image, target: str) -> None:
    """Цель крупными зелёными буквами внизу по центру (поверх зеркального кадра — текст не перевёрнут)."""
    h, w = canvas.shape[:2]
    scale = _TARGET_SCALE * w / 1280
    thickness = max(2, round(3 * w / 1280))
    (tw, th), base = cv2.getTextSize(target, _FONT, scale, thickness)
    x = max(0, (w - tw) // 2)
    y = h - base - max(8, round(0.03 * h))
    cv2.putText(canvas, target, (x, y), _FONT, scale, _BLACK, thickness + 6, cv2.LINE_AA)
    cv2.putText(canvas, target, (x, y), _FONT, scale, _GREEN, thickness, cv2.LINE_AA)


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


def _draw_arrow(
    canvas: Image,
    origin: Vec3,
    direction: Vec3,
    length_px: float,
    cam: CameraIntrinsics,
    color: tuple[int, int, int],
    lw: int,
) -> None:
    """Стрелка из проекции `origin` по (dx, dy) направления, длина `length_px·hypot(dx, dy)`.

    Перспективная проекция луча, идущего в камеру, вырождается в точку; стрелка по x, y-компонентам (как в
    демо MPIIGaze) читается всегда: взгляд в камеру — короткая, в сторону — длинная.
    """
    if origin[2] <= 0:
        return
    o = project(origin, cam)
    a = (round(float(o[0])), round(float(o[1])))
    b = (round(float(o[0] + length_px * direction[0])), round(float(o[1] + length_px * direction[1])))
    cv2.arrowedLine(canvas, a, b, color, lw, cv2.LINE_AA, tipLength=0.15)


def _draw_gaze(
    canvas: Image, gaze: GazeObs, eye_rays: Sequence[tuple[Vec3, Vec3]], cam: CameraIntrinsics
) -> None:
    """Стрелка взгляда G из E и тонкие стрелки глаз (из центров радужек)."""
    lw = max(1, round(canvas.shape[1] / 1280))
    w = canvas.shape[1]
    for origin, direction in eye_rays:
        _draw_arrow(canvas, origin, direction, _EYE_ARROW * w, cam, _YELLOW, lw)
    color = _GREY if gaze.is_blink or gaze.confidence <= 0 else _CYAN
    _draw_arrow(canvas, gaze.E, gaze.G, _GAZE_ARROW * w, cam, color, lw + 2)


def _draw_decision(canvas: Image, E: Vec3, vis: DecisionVis, cam: CameraIntrinsics) -> None:
    """C — стрелка из E к роботу, V — линия из E в центр выбранного объекта (этап 8).

    C рисуется направлением (как G, по x/y-компонентам), а не до T_robot: робот — это камера, луч из E в
    центр проекции проецируется в точку E. Смотрит на робота → стрелки G и C совпадают.
    """
    if E[2] <= 0:
        return
    lw = max(1, round(canvas.shape[1] / 1280))
    w = canvas.shape[1]
    try:
        to_robot = normalize(vis.robot_pos - E)
    except ValueError:
        to_robot = None
    if to_robot is not None:
        color, thick = (_GREEN, lw + 8) if vis.robot_chosen else (_WHITE, lw)  # выбран: зелёный ореол под G
        _draw_arrow(canvas, E, to_robot, _GAZE_ARROW * w, cam, color, thick)
    T = vis.chosen_pos
    if T is None or vis.chosen_track_id is None or T[2] <= 0.01:
        return
    e_px, t_px = project(E, cam), project(T, cam)
    e = (round(float(e_px[0])), round(float(e_px[1])))
    t = (round(float(t_px[0])), round(float(t_px[1])))
    cv2.line(canvas, e, t, _BLACK, lw + 4, cv2.LINE_AA)
    cv2.line(canvas, e, t, _GREEN, lw + 2, cv2.LINE_AA)
    cv2.circle(canvas, t, lw + 4, _GREEN, -1, cv2.LINE_AA)


def mirror_box(box: BBox, width: int) -> BBox:
    """Бокс исходного кадра → бокс в зеркальном (по горизонтали) кадре ширины `width`: x → w − 1 − x."""
    x1, y1, x2, y2 = box
    return (width - 1 - x2, y1, width - 1 - x1, y2)


def label_color(label: str) -> tuple[int, int, int]:
    """Стабильный цвет label (BGR)."""
    return _LABEL_COLORS[zlib.crc32(label.encode("utf-8")) % len(_LABEL_COLORS)]


def object_caption(obj: TrackedObject) -> str:
    """Подпись бокса: `BALL #3 0.62`; с глубиной (этап 6) — `BALL #3 0.62 0.84m`."""
    z = f" {obj.center_3d[2]:.2f}m" if obj.center_3d is not None else ""
    return f"{target_name(obj.label)} #{obj.track_id} {obj.score:.2f}{z}"


def _draw_object_boxes(
    canvas: Image, objects: Sequence[TrackedObject], stale: bool, chosen_id: int | None = None
) -> None:
    """Боксы объектов в координатах исходного кадра (до зеркалирования); выбранный — толще, в белой рамке."""
    lw = max(1, round(canvas.shape[1] / 1280)) + 1
    for obj in objects:
        x1, y1, x2, y2 = (round(v) for v in obj.bbox_px)
        color = _GREY if stale else label_color(obj.label)
        if chosen_id is not None and obj.track_id == chosen_id:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), _WHITE, 3 * lw + 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 * lw, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, lw, cv2.LINE_AA)


def _draw_object_labels(
    canvas: Image, objects: Sequence[TrackedObject], stale: bool, *, mirrored: bool
) -> None:
    """Подписи боксов — после зеркалирования (текст не перевёрнут), у левого верхнего угла бокса на экране."""
    h, w = canvas.shape[:2]
    scale = _font_scale(canvas) * 0.85
    (_, th), _ = cv2.getTextSize("Ag", _FONT, scale, 1)
    for obj in objects:
        box = mirror_box(obj.bbox_px, w) if mirrored else obj.bbox_px
        x = max(0, round(box[0]))
        y = round(box[1]) - 6
        if y - th < 0:  # бокс у верхнего края — подпись внутри бокса
            y = min(h - 2, round(box[1]) + th + 6)
        color = _GREY if stale else label_color(obj.label)
        _put_text(canvas, object_caption(obj), (x, y), scale, color)


def _font_scale(canvas: Image) -> float:
    return max(0.45, 0.7 * canvas.shape[1] / 1280)


def _put_text(
    canvas: Image, text: str, org: tuple[int, int], scale: float, color: tuple[int, int, int]
) -> None:
    """Текст с тёмной обводкой — читается на любом фоне."""
    thickness = max(1, round(2 * scale / 0.7))
    cv2.putText(canvas, text, org, _FONT, scale, _BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, _FONT, scale, color, thickness, cv2.LINE_AA)
