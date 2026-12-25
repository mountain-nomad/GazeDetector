"""Общие контракты между модулями Gazer.

Все модули обмениваются данными только через эти типы. Соглашения (docs/PLAN.md §2):
- 3D: система координат камеры робота как в OpenCV — X вправо, Y вниз, Z вперёд (к человеку); метры.
- Углы в интерфейсах — градусы.
- 2D: пиксели исходного (незеркального) кадра, поля с суффиксом `_px`.
- `ts` — монотонное время (сек), `wall_ts` — время для логов и секундных окон (сек).

Менять этот файл — только по согласованию с главным чатом.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

Vec3: TypeAlias = NDArray[np.float64]
"""Вектор/точка shape (3,), метры, координаты камеры."""
Mat3: TypeAlias = NDArray[np.float64]
"""Матрица shape (3, 3)."""
BBox: TypeAlias = tuple[float, float, float, float]
"""(x1, y1, x2, y2) в пикселях исходного кадра."""

ROBOT = "ROBOT"
NONE = "NONE"
NO_FACE = "NO_FACE"
RESERVED_TARGETS = frozenset({ROBOT, NONE, NO_FACE})


def target_name(label: str) -> str:
    """Имя цели для вывода: label объекта из конфига → 'BALL'. Зарезервированные имена не меняются."""
    name = label.strip().upper()
    if name in RESERVED_TARGETS and label not in RESERVED_TARGETS:
        raise ValueError(f"object label {label!r} collides with reserved target name")
    return name


# --------------------------------------------------------------------------- камера и кадры


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Внутренние параметры камеры (из калибровки или из HFOV)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: tuple[float, ...] = ()
    """Коэффициенты дисторсии OpenCV; пусто = без дисторсии."""

    @property
    def K(self) -> Mat3:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def dist_coeffs(self) -> NDArray[np.float64]:
        return np.array(self.dist if self.dist else (0.0, 0.0, 0.0, 0.0, 0.0), dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """Кадр от источника. Изображение не зеркальное."""

    image: NDArray[np.uint8]
    """BGR, shape (H, W, 3)."""
    ts: float
    """live: time.monotonic(); файл: медиа-время, сек."""
    wall_ts: float
    """live: time.time(); файл: секунды от начала файла. Используется для лога и секундных окон."""
    idx: int
    """Порядковый номер кадра у источника (растёт, может прыгать при пропусках)."""
    source_id: str


# --------------------------------------------------------------------------- лицо и взгляд


@dataclass(frozen=True, slots=True, eq=False)
class FaceLandmarks:
    """Выход этапа 2: ближайшее лицо в кадре."""

    frame_idx: int
    ts: float
    landmarks_px: NDArray[np.float32]
    """shape (478, 3): x, y — пиксели; z — относительная глубина MediaPipe, в масштабе x (× ширина кадра)."""
    bbox_px: BBox
    blink_left: float
    """0..1, blendshape eyeBlinkLeft."""
    blink_right: float
    is_blink: bool
    blendshapes: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class HeadPose:
    """Выход этапа 3."""

    frame_idx: int
    ts: float
    R: Mat3
    """Поворот из системы головы (канонической модели лица) в систему камеры."""
    t: Vec3
    """Начало системы головы в координатах камеры, м."""
    eye_center: Vec3
    """Точка E — середина между глазами, м."""
    forward: Vec3
    """Единичный вектор, куда направлено лицо. Смотрит в камеру ⇔ forward ≈ −E/|E|."""
    depth_source: str
    """Откуда метрическая глубина: 'iris' | 'ipd' | 'pnp' | 'fused'."""


@dataclass(frozen=True, slots=True, eq=False)
class GazeObs:
    """Выход этапа 4."""

    frame_idx: int
    ts: float
    E: Vec3
    """Точка между глазами, м."""
    G: Vec3
    """Единичный вектор взгляда в координатах камеры."""
    confidence: float
    """0..1."""
    is_blink: bool
    eye_yaw_deg: float = 0.0
    """Поворот глаз относительно головы (для калибровки и отладки)."""
    eye_pitch_deg: float = 0.0


# --------------------------------------------------------------------------- объекты


@dataclass(frozen=True, slots=True)
class Detection:
    """Выход детектора (этап 5), до трекинга."""

    bbox_px: BBox
    label: str
    """label из config.objects.prompts (не текст промпта)."""
    score: float


@dataclass(frozen=True, slots=True, eq=False)
class TrackedObject:
    """Объект со стабильным ID (этап 5); 3D-поля заполняет этап 6 через dataclasses.replace."""

    track_id: int
    label: str
    bbox_px: BBox
    score: float
    frame_idx: int
    ts: float
    center_3d: Vec3 | None = None
    """T_k, м."""
    radius_m: float | None = None
    """Физический радиус — для порога θ_thr."""
    depth_source: str | None = None
    """'size_prior' | 'monocular' | 'fused'."""


@dataclass(frozen=True, slots=True, eq=False)
class ObjectsSnapshot:
    """Последний результат объектного конвейера, который читает DecisionEngine."""

    frame_idx: int
    ts: float
    objects: tuple[TrackedObject, ...]


# --------------------------------------------------------------------------- решение и вывод

FrameState = Literal["face", "blink", "no_face"]


@dataclass(frozen=True, slots=True, eq=False)
class FrameDecision:
    """Решение по одному кадру (этап 7)."""

    frame_idx: int
    ts: float
    wall_ts: float
    state: FrameState
    target: str
    """ROBOT | имя объекта (target_name(label)) | NONE | NO_FACE."""
    track_id: int | None
    theta_deg: float | None
    """θ выбранной цели; None для NONE/NO_FACE."""
    thetas_deg: dict[str, float] = field(default_factory=dict)
    """θ для всех целей кадра (ключ: 'ROBOT' или 'BALL#3'), для оверлея и отладки."""


@dataclass(frozen=True, slots=True)
class SecondResult:
    """Одна строка лога раз в секунду."""

    second: int
    """floor(wall_ts) начала окна."""
    target: str
    theta_deg: float | None
    confidence: float
    """Доля голосов победителя, 0..1."""
    fps: float
    n_frames: int


@dataclass(frozen=True, slots=True)
class TargetChangeEvent:
    """Событие смены цели между секундами."""

    second: int
    previous: str
    current: str
    theta_deg: float | None
    confidence: float


# --------------------------------------------------------------------------- интерфейсы модулей


class VideoSource(Protocol):
    """Этап 1. Держит только последний кадр, сам переподключается."""

    def start(self) -> None: ...
    def read_latest(self, timeout: float | None = None) -> Frame | None:
        """Новый (ещё не отданный) кадр или None по таймауту."""
        ...

    def stop(self) -> None: ...
    @property
    def is_connected(self) -> bool: ...
    @property
    def finished(self) -> bool:
        """True, когда файл дочитан до конца (у live-источника всегда False)."""
        ...


class FaceLandmarkDetector(Protocol):
    """Этап 2."""

    def process(self, frame: Frame) -> FaceLandmarks | None: ...
    def close(self) -> None: ...


class HeadPoseEstimator(Protocol):
    """Этап 3."""

    def estimate(self, face: FaceLandmarks, cam: CameraIntrinsics) -> HeadPose | None: ...


class GazeEstimator(Protocol):
    """Этап 4. `cam` — intrinsics кадра (те же, что у позы головы): нужны для обратной проекции радужек."""

    def estimate(self, face: FaceLandmarks, pose: HeadPose, cam: CameraIntrinsics) -> GazeObs: ...


class ObjectDetector(Protocol):
    """Этап 5."""

    def detect(self, frame: Frame) -> list[Detection]: ...


class ObjectTracker(Protocol):
    """Этап 5."""

    def update(self, detections: Sequence[Detection], frame: Frame) -> list[TrackedObject]: ...


class DepthEstimator(Protocol):
    """Этап 6. face_anchor — последняя поза головы (метрическая Z лица) для масштаба относительной глубины."""

    def estimate(
        self,
        frame: Frame,
        objects: Sequence[TrackedObject],
        cam: CameraIntrinsics,
        face_anchor: HeadPose | None,
    ) -> list[TrackedObject]: ...


class DecisionEngine(Protocol):
    """Этап 7. Робот-цель (offset, radius) и пороги берутся из конфига при создании."""

    def decide(
        self, frame: Frame, gaze: GazeObs | None, objects: ObjectsSnapshot | None
    ) -> FrameDecision: ...


class SecondAggregator(Protocol):
    """Этап 7. Возвращает результат, когда закрывается секундное окно."""

    def push(self, decision: FrameDecision, fps: float) -> SecondResult | None: ...
    def flush(self) -> SecondResult | None: ...


class EventSink(Protocol):
    """Этап 7. Лог по секундам + события смены цели (callback; позже WebSocket/MQTT)."""

    def on_second(self, result: SecondResult) -> None: ...
    def on_change(self, event: TargetChangeEvent) -> None: ...
