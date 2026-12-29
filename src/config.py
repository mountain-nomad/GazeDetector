"""Загрузка и валидация config.yaml (этап 1).

Каждая секция конфига — frozen-датакласс; корень — `AppConfig`. Все ключи, которые есть в репозиторном
`config.yaml`, обязательны: значения по умолчанию в коде не дублируются (конфиг — единственный источник
настроек). Неизвестные ключи не ошибка, а warning — следующие этапы добавляют свои ключи и расширяют
датаклассы здесь.

Использование:
    cfg = load_config("config.yaml")
    src_cfg = resolve_source(cfg.source, "--source value or None")
    cam = intrinsics_for(cfg.camera, width, height)   # по фактическому размеру кадра
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from src.contracts import CameraIntrinsics, target_name

log = logging.getLogger(__name__)

SourceType = Literal["webcam", "file", "url"]
SOURCE_TYPES: tuple[str, ...] = ("webcam", "file", "url")
DEVICES: tuple[str, ...] = ("auto", "cpu", "mps", "cuda")
DEPTH_METHODS: tuple[str, ...] = ("size_prior", "monocular", "fused")
GAZE_SMOOTHING_TYPES: tuple[str, ...] = ("one_euro", "none")
FACE_DEPTH_METHODS: tuple[str, ...] = ("iris", "ipd", "pnp", "fused")
TRACKER_TYPES: tuple[str, ...] = ("bytetrack",)
URL_SCHEMES: tuple[str, ...] = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")


class ConfigError(ValueError):
    """Ошибка конфига; сообщение начинается с пути ключа, напр. `source.reconnect.max_delay_s: ...`."""


# --------------------------------------------------------------------------- датаклассы секций


@dataclass(frozen=True, slots=True)
class ReconnectConfig:
    initial_delay_s: float
    max_delay_s: float
    read_timeout_s: float
    """Таймаут открытия/чтения url-источника (OpenCV FFmpeg)."""


@dataclass(frozen=True, slots=True)
class SourceConfig:
    type: SourceType
    webcam_index: int
    file_path: str
    url: str
    width: int
    height: int
    fps: float
    realtime_file_playback: bool
    reconnect: ReconnectConfig


@dataclass(frozen=True, slots=True)
class CameraConfig:
    hfov_deg: float
    intrinsics: CameraIntrinsics | None
    """Калибровка (этап 9) или None — тогда intrinsics считаются из hfov_deg."""


@dataclass(frozen=True, slots=True)
class RobotConfig:
    offset_m: tuple[float, float, float]
    radius_m: float


@dataclass(frozen=True, slots=True)
class FaceRoiConfig:
    """Этап 2: поиск и ведение лица во фрагменте кадра (дальние лица)."""

    search_zoom: float
    edge_margin: float
    max_face_fraction: float
    full_check_s: float
    nearer_face_ratio: float


@dataclass(frozen=True, slots=True)
class FaceConfig:
    model_path: str
    max_faces: int
    iris_diameter_m: float
    ipd_m: float
    blink_threshold: float
    model_url: str
    """Откуда скачать модель, если файла model_path нет; пусто — не скачивать."""
    min_detection_confidence: float
    min_presence_confidence: float
    min_tracking_confidence: float
    roi: FaceRoiConfig


@dataclass(frozen=True, slots=True)
class FaceDepthSigmaConfig:
    """Этап 3: относительное СКО оценки глубины лица из-за разброса размеров между людьми."""

    iris: float
    ipd: float
    pnp: float


@dataclass(frozen=True, slots=True)
class OneEuroConfig:
    min_cutoff: float
    beta: float


@dataclass(frozen=True, slots=True)
class HeadPoseConfig:
    """Этап 3: поза головы (solvePnP) и метрическая глубина лица."""

    depth_method: str
    """'iris' | 'ipd' | 'pnp' | 'fused'."""
    landmark_noise_px: float
    depth_rel_sigma: FaceDepthSigmaConfig
    min_iris_px: float
    max_reproj_rel: float
    reset_after_s: float
    smoothing: OneEuroConfig
    """One Euro по ln Z."""


@dataclass(frozen=True, slots=True)
class SmoothingConfig:
    type: str
    min_cutoff: float
    beta: float


@dataclass(frozen=True, slots=True)
class EyeGainConfig:
    yaw: float
    pitch: float


@dataclass(frozen=True, slots=True)
class EyeOffsetConfig:
    """Этап 4: смещение углов глаза, градусы (yaw > 0 — к правому плечу человека, pitch > 0 — вниз)."""

    yaw: float
    pitch: float


@dataclass(frozen=True, slots=True)
class GazeConfig:
    smoothing: SmoothingConfig
    """type: 'one_euro' | 'none'."""
    eye_gain: EyeGainConfig
    eye_offset_deg: EyeOffsetConfig
    eyeball_radius_m: float
    eyeball_center_offset_m: tuple[float, float, float]
    """Центр глазного яблока от середины уголков глаза, система головы, м."""
    min_eye_width_px: float
    calibration_file: str | None


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    model: str
    """Путь к весам YOLO-World (models/...); известный asset ultralytics скачивает сам по этому пути."""
    conf: float
    """Порог «high» ByteTrack: детекции не ниже создают треки."""
    imgsz: int
    rate_hz: float
    device: str
    agnostic_nms: bool
    """Этап 5: NMS без учёта класса — фоновый класс перебивает ложный объект на том же месте."""
    background_prompts: tuple[str, ...]
    """Этап 5: фоновые промпты (person, hand): детектор их видит, наружу не отдаёт."""
    threads: int
    """Этап 5: torch.set_num_threads; 0 — по умолчанию torch."""


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Этап 5: ByteTrack; все времена в секундах (по Frame.ts), не в кадрах."""

    type: str
    low_conf: float
    """Нижний порог детекций второй стадии ByteTrack (продлевают треки, новых не создают)."""
    match_iou: float
    """Минимальный IoU для сопоставления трека и детекции."""
    lost_buffer_s: float
    """Потерянный трек хранится столько секунд и может вернуться с тем же ID."""
    min_hits: int
    """Попаданий до подтверждения трека (ID выдаётся при подтверждении)."""
    hold_s: float
    """Потерянный трек ещё столько секунд отдаётся наружу с последним боксом."""


@dataclass(frozen=True, slots=True)
class ObjectPrompt:
    label: str
    """Имя в выводе (target_name(label) → 'BALL')."""
    prompts: tuple[str, ...]
    """Тексты для open-vocabulary детектора."""
    typical_size_m: float


@dataclass(frozen=True, slots=True)
class ObjectsConfig:
    detector: DetectorConfig
    tracker: TrackerConfig
    ignore_face_overlap_iou: float
    stale_after_s: float
    prompts: tuple[ObjectPrompt, ...]


@dataclass(frozen=True, slots=True)
class DepthConfig:
    method: str
    """'size_prior' | 'monocular' | 'fused'."""
    model: str
    device: str
    cache_dir: str
    """Этап 6: кэш весов Hugging Face."""
    input_size: int
    """Короткая сторона входа модели, px (кратно 14)."""
    every_n_steps: int
    """Монокулярная модель раз в N шагов конвейера объектов."""
    mono_keep_s: float
    """Сколько секунд монокулярная Z трека годна на шагах без модели."""
    inner_frac: float
    """Доля бокса (по каждой стороне) для медианы карты глубины."""
    face_window_px: int
    """Полуокно вокруг проекции E для d лица, px кадра."""
    face_rel_sigma: float
    size_prior_rel_sigma: float
    monocular_rel_sigma: float
    max_disagreement: float
    """|ln Z_mono − ln Z_size| больше — доверять size prior."""
    track_smoothing: OneEuroConfig
    """One Euro по ln Z на track_id."""
    track_forget_s: float


@dataclass(frozen=True, slots=True)
class DecisionConfig:
    theta_base_deg: float
    theta_max_deg: float
    window_s: float
    no_face_ratio: float


@dataclass(frozen=True, slots=True)
class EventsConfig:
    callback: bool


@dataclass(frozen=True, slots=True)
class OutputConfig:
    log_path: str
    overlay: bool
    mirror_display: bool
    events: EventsConfig


@dataclass(frozen=True, slots=True)
class DebugConfig:
    enabled: bool
    save_video: bool

    @property
    def may_save_video(self) -> bool:
        """Приватность: видео можно писать только при enabled && save_video."""
        return self.enabled and self.save_video


@dataclass(frozen=True, slots=True)
class AppConfig:
    source: SourceConfig
    camera: CameraConfig
    robot: RobotConfig
    face: FaceConfig
    head_pose: HeadPoseConfig
    gaze: GazeConfig
    objects: ObjectsConfig
    depth: DepthConfig
    decision: DecisionConfig
    output: OutputConfig
    debug: DebugConfig


# --------------------------------------------------------------------------- чтение секций


class _Section:
    """Читает ключи одной секции, проверяет типы и запоминает прочитанные ключи (для warning о лишних)."""

    def __init__(self, data: Any, path: str) -> None:
        if not isinstance(data, Mapping):
            raise ConfigError(f"{path or '<root>'}: expected a mapping, got {type(data).__name__}")
        self._data: Mapping[str, Any] = data
        self._path = path
        self._used: set[str] = set()

    def _key(self, key: str) -> str:
        return f"{self._path}.{key}" if self._path else key

    def raw(self, key: str) -> Any:
        self._used.add(key)
        if key not in self._data:
            raise ConfigError(f"{self._key(key)}: missing required key")
        return self._data[key]

    def section(self, key: str) -> _Section:
        return _Section(self.raw(key), self._key(key))

    def str_(self, key: str, *, choices: tuple[str, ...] | None = None, allow_empty: bool = False) -> str:
        value = self.raw(key)
        if not isinstance(value, str):
            raise ConfigError(f"{self._key(key)}: expected a string, got {value!r}")
        if not allow_empty and not value.strip():
            raise ConfigError(f"{self._key(key)}: must not be empty")
        if choices is not None and value not in choices:
            raise ConfigError(f"{self._key(key)}: {value!r} is not one of {list(choices)}")
        return value

    def opt_str(self, key: str) -> str | None:
        value = self.raw(key)
        if value is None:
            return None
        return self.str_(key)

    def bool_(self, key: str) -> bool:
        value = self.raw(key)
        if not isinstance(value, bool):
            raise ConfigError(f"{self._key(key)}: expected true/false, got {value!r}")
        return value

    def int_(self, key: str, *, ge: int | None = None) -> int:
        value = self.raw(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{self._key(key)}: expected an integer, got {value!r}")
        if ge is not None and value < ge:
            raise ConfigError(f"{self._key(key)}: must be >= {ge}, got {value}")
        return value

    def float_(
        self,
        key: str,
        *,
        gt: float | None = None,
        ge: float | None = None,
        lt: float | None = None,
        le: float | None = None,
    ) -> float:
        return _check_float(self.raw(key), self._key(key), gt=gt, ge=ge, lt=lt, le=le)

    def warn_unknown(self) -> None:
        for key in self._data:
            if key not in self._used:
                log.warning("config: unknown key %r ignored", self._key(str(key)))


def _check_float(
    value: Any,
    key: str,
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key}: expected a number, got {value!r}")
    x = float(value)
    if not math.isfinite(x):
        raise ConfigError(f"{key}: must be finite, got {value!r}")
    if gt is not None and not x > gt:
        raise ConfigError(f"{key}: must be > {gt}, got {x}")
    if ge is not None and not x >= ge:
        raise ConfigError(f"{key}: must be >= {ge}, got {x}")
    if lt is not None and not x < lt:
        raise ConfigError(f"{key}: must be < {lt}, got {x}")
    if le is not None and not x <= le:
        raise ConfigError(f"{key}: must be <= {le}, got {x}")
    return x


def _parse_source(s: _Section) -> SourceConfig:
    r = s.section("reconnect")
    reconnect = ReconnectConfig(
        initial_delay_s=r.float_("initial_delay_s", gt=0.0),
        max_delay_s=r.float_("max_delay_s", gt=0.0),
        read_timeout_s=r.float_("read_timeout_s", gt=0.0),
    )
    if reconnect.max_delay_s < reconnect.initial_delay_s:
        raise ConfigError("source.reconnect.max_delay_s: must be >= initial_delay_s")
    r.warn_unknown()
    cfg = SourceConfig(
        type=cast(SourceType, s.str_("type", choices=SOURCE_TYPES)),
        webcam_index=s.int_("webcam_index", ge=0),
        file_path=s.str_("file_path", allow_empty=True),
        url=s.str_("url", allow_empty=True),
        width=s.int_("width", ge=1),
        height=s.int_("height", ge=1),
        fps=s.float_("fps", gt=0.0),
        realtime_file_playback=s.bool_("realtime_file_playback"),
        reconnect=reconnect,
    )
    if cfg.type == "file" and not cfg.file_path.strip():
        raise ConfigError("source.file_path: required when source.type is 'file'")
    if cfg.type == "url" and not cfg.url.strip():
        raise ConfigError("source.url: required when source.type is 'url'")
    s.warn_unknown()
    return cfg


def _parse_intrinsics(value: Any) -> CameraIntrinsics | None:
    if value is None:
        return None
    s = _Section(value, "camera.intrinsics")
    dist_raw = s.raw("dist") if "dist" in value else []
    if not isinstance(dist_raw, list | tuple):
        raise ConfigError(f"camera.intrinsics.dist: expected a list, got {dist_raw!r}")
    dist = tuple(_check_float(d, f"camera.intrinsics.dist[{i}]") for i, d in enumerate(dist_raw))
    intr = CameraIntrinsics(
        fx=s.float_("fx", gt=0.0),
        fy=s.float_("fy", gt=0.0),
        cx=s.float_("cx"),
        cy=s.float_("cy"),
        width=s.int_("width", ge=1),
        height=s.int_("height", ge=1),
        dist=dist,
    )
    s.warn_unknown()
    return intr


def _parse_camera(s: _Section) -> CameraConfig:
    cfg = CameraConfig(
        hfov_deg=s.float_("hfov_deg", gt=0.0, lt=180.0),
        intrinsics=_parse_intrinsics(s.raw("intrinsics")),
    )
    s.warn_unknown()
    return cfg


def _parse_robot(s: _Section) -> RobotConfig:
    offset = s.raw("offset_m")
    if not isinstance(offset, list | tuple) or len(offset) != 3:
        raise ConfigError(f"robot.offset_m: expected [x, y, z], got {offset!r}")
    x, y, z = (_check_float(v, f"robot.offset_m[{i}]") for i, v in enumerate(offset))
    cfg = RobotConfig(offset_m=(x, y, z), radius_m=s.float_("radius_m", gt=0.0))
    s.warn_unknown()
    return cfg


def _parse_face(s: _Section) -> FaceConfig:
    r = s.section("roi")
    roi = FaceRoiConfig(
        search_zoom=r.float_("search_zoom", ge=1.0),
        edge_margin=r.float_("edge_margin", ge=0.0, lt=0.5),
        max_face_fraction=r.float_("max_face_fraction", gt=0.0, le=1.0),
        full_check_s=r.float_("full_check_s", gt=0.0),
        nearer_face_ratio=r.float_("nearer_face_ratio", ge=1.0),
    )
    r.warn_unknown()
    cfg = FaceConfig(
        model_path=s.str_("model_path"),
        max_faces=s.int_("max_faces", ge=1),
        iris_diameter_m=s.float_("iris_diameter_m", gt=0.0),
        ipd_m=s.float_("ipd_m", gt=0.0),
        blink_threshold=s.float_("blink_threshold", ge=0.0, le=1.0),
        model_url=s.str_("model_url", allow_empty=True),
        min_detection_confidence=s.float_("min_detection_confidence", ge=0.0, le=1.0),
        min_presence_confidence=s.float_("min_presence_confidence", ge=0.0, le=1.0),
        min_tracking_confidence=s.float_("min_tracking_confidence", ge=0.0, le=1.0),
        roi=roi,
    )
    s.warn_unknown()
    return cfg


def _parse_head_pose(s: _Section) -> HeadPoseConfig:
    sg = s.section("depth_rel_sigma")
    sigma = FaceDepthSigmaConfig(
        iris=sg.float_("iris", gt=0.0), ipd=sg.float_("ipd", gt=0.0), pnp=sg.float_("pnp", gt=0.0)
    )
    sg.warn_unknown()
    sm = s.section("smoothing")
    smoothing = OneEuroConfig(min_cutoff=sm.float_("min_cutoff", gt=0.0), beta=sm.float_("beta", ge=0.0))
    sm.warn_unknown()
    cfg = HeadPoseConfig(
        depth_method=s.str_("depth_method", choices=FACE_DEPTH_METHODS),
        landmark_noise_px=s.float_("landmark_noise_px", gt=0.0),
        depth_rel_sigma=sigma,
        min_iris_px=s.float_("min_iris_px", ge=0.0),
        max_reproj_rel=s.float_("max_reproj_rel", gt=0.0),
        reset_after_s=s.float_("reset_after_s", gt=0.0),
        smoothing=smoothing,
    )
    s.warn_unknown()
    return cfg


def _parse_gaze(s: _Section) -> GazeConfig:
    sm = s.section("smoothing")
    smoothing = SmoothingConfig(
        type=sm.str_("type", choices=GAZE_SMOOTHING_TYPES),
        min_cutoff=sm.float_("min_cutoff", gt=0.0),
        beta=sm.float_("beta", ge=0.0),
    )
    sm.warn_unknown()
    eg = s.section("eye_gain")
    eye_gain = EyeGainConfig(yaw=eg.float_("yaw"), pitch=eg.float_("pitch"))
    eg.warn_unknown()
    eo = s.section("eye_offset_deg")
    eye_offset = EyeOffsetConfig(
        yaw=eo.float_("yaw", ge=-45.0, le=45.0), pitch=eo.float_("pitch", ge=-45.0, le=45.0)
    )
    eo.warn_unknown()
    offset = s.raw("eyeball_center_offset_m")
    if not isinstance(offset, list | tuple) or len(offset) != 3:
        raise ConfigError(f"gaze.eyeball_center_offset_m: expected [x, y, z], got {offset!r}")
    ox, oy, oz = (
        _check_float(v, f"gaze.eyeball_center_offset_m[{i}]", ge=-0.05, le=0.05) for i, v in enumerate(offset)
    )
    cfg = GazeConfig(
        smoothing=smoothing,
        eye_gain=eye_gain,
        eye_offset_deg=eye_offset,
        eyeball_radius_m=s.float_("eyeball_radius_m", gt=0.0, lt=0.05),
        eyeball_center_offset_m=(ox, oy, oz),
        min_eye_width_px=s.float_("min_eye_width_px", gt=0.0),
        calibration_file=s.opt_str("calibration_file"),
    )
    s.warn_unknown()
    return cfg


def _parse_prompts(value: Any) -> tuple[ObjectPrompt, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError("objects.prompts: expected a non-empty list")
    result: list[ObjectPrompt] = []
    seen: dict[str, str] = {}
    for i, item in enumerate(value):
        path = f"objects.prompts[{i}]"
        s = _Section(item, path)
        label = s.str_("label").strip()
        try:
            name = target_name(label)
        except ValueError as e:
            raise ConfigError(f"{path}.label: {e}") from e
        if name in seen:
            raise ConfigError(f"{path}.label: {label!r} duplicates label {seen[name]!r}")
        seen[name] = label
        prompts_raw = s.raw("prompts")
        if not isinstance(prompts_raw, list) or not prompts_raw:
            raise ConfigError(f"{path}.prompts: expected a non-empty list of strings")
        prompts: list[str] = []
        for j, p in enumerate(prompts_raw):
            if not isinstance(p, str) or not p.strip():
                raise ConfigError(f"{path}.prompts[{j}]: expected a non-empty string, got {p!r}")
            prompts.append(p.strip())
        result.append(
            ObjectPrompt(
                label=label, prompts=tuple(prompts), typical_size_m=s.float_("typical_size_m", gt=0.0)
            )
        )
        s.warn_unknown()
    return tuple(result)


def _parse_objects(s: _Section) -> ObjectsConfig:
    d = s.section("detector")
    detector = DetectorConfig(
        model=d.str_("model"),
        conf=d.float_("conf", ge=0.0, le=1.0),
        imgsz=d.int_("imgsz", ge=32),
        rate_hz=d.float_("rate_hz", gt=0.0),
        device=d.str_("device", choices=DEVICES),
        agnostic_nms=d.bool_("agnostic_nms"),
        background_prompts=_parse_str_list(
            d.raw("background_prompts"), "objects.detector.background_prompts"
        ),
        threads=d.int_("threads", ge=0),
    )
    d.warn_unknown()
    t = s.section("tracker")
    tracker = TrackerConfig(
        type=t.str_("type", choices=TRACKER_TYPES),
        low_conf=t.float_("low_conf", ge=0.0, le=1.0),
        match_iou=t.float_("match_iou", gt=0.0, le=1.0),
        lost_buffer_s=t.float_("lost_buffer_s", gt=0.0),
        min_hits=t.int_("min_hits", ge=1),
        hold_s=t.float_("hold_s", ge=0.0),
    )
    t.warn_unknown()
    if tracker.low_conf > detector.conf:
        raise ConfigError("objects.tracker.low_conf: must be <= objects.detector.conf")
    if tracker.hold_s > tracker.lost_buffer_s:
        raise ConfigError("objects.tracker.hold_s: must be <= lost_buffer_s")
    cfg = ObjectsConfig(
        detector=detector,
        tracker=tracker,
        ignore_face_overlap_iou=s.float_("ignore_face_overlap_iou", ge=0.0, le=1.0),
        stale_after_s=s.float_("stale_after_s", gt=0.0),
        prompts=_parse_prompts(s.raw("prompts")),
    )
    _check_unique_prompts(cfg)
    s.warn_unknown()
    return cfg


def _parse_str_list(value: Any, path: str) -> tuple[str, ...]:
    """Список непустых строк (может быть пустым)."""
    if not isinstance(value, list):
        raise ConfigError(f"{path}: expected a list of strings, got {value!r}")
    result: list[str] = []
    for i, v in enumerate(value):
        if not isinstance(v, str) or not v.strip():
            raise ConfigError(f"{path}[{i}]: expected a non-empty string, got {v!r}")
        result.append(v.strip())
    return tuple(result)


def _check_unique_prompts(cfg: ObjectsConfig) -> None:
    """Один текст промпта — один класс детектора: повтор у двух label или в фоне — ошибка."""
    owner: dict[str, str] = {}
    entries = [(p.label, t) for p in cfg.prompts for t in p.prompts]
    entries += [("<background>", t) for t in cfg.detector.background_prompts]
    for label, text in entries:
        key = text.casefold()
        if key in owner and owner[key] != label:
            raise ConfigError(f"objects: prompt {text!r} is used by both {owner[key]!r} and {label!r}")
        owner[key] = label


def _parse_depth(s: _Section) -> DepthConfig:
    sm = s.section("track_smoothing")
    smoothing = OneEuroConfig(min_cutoff=sm.float_("min_cutoff", gt=0.0), beta=sm.float_("beta", ge=0.0))
    sm.warn_unknown()
    cfg = DepthConfig(
        method=s.str_("method", choices=DEPTH_METHODS),
        model=s.str_("model"),
        device=s.str_("device", choices=DEVICES),
        cache_dir=s.str_("cache_dir"),
        input_size=s.int_("input_size", ge=14),
        every_n_steps=s.int_("every_n_steps", ge=1),
        mono_keep_s=s.float_("mono_keep_s", ge=0.0),
        inner_frac=s.float_("inner_frac", gt=0.0, le=1.0),
        face_window_px=s.int_("face_window_px", ge=0),
        face_rel_sigma=s.float_("face_rel_sigma", gt=0.0),
        size_prior_rel_sigma=s.float_("size_prior_rel_sigma", gt=0.0),
        monocular_rel_sigma=s.float_("monocular_rel_sigma", gt=0.0),
        max_disagreement=s.float_("max_disagreement", gt=0.0),
        track_smoothing=smoothing,
        track_forget_s=s.float_("track_forget_s", gt=0.0),
    )
    if cfg.input_size % 14 != 0:
        raise ConfigError(f"depth.input_size: must be a multiple of 14, got {cfg.input_size}")
    s.warn_unknown()
    return cfg


def _parse_decision(s: _Section) -> DecisionConfig:
    cfg = DecisionConfig(
        theta_base_deg=s.float_("theta_base_deg", gt=0.0, lt=180.0),
        theta_max_deg=s.float_("theta_max_deg", gt=0.0, lt=180.0),
        window_s=s.float_("window_s", gt=0.0),
        no_face_ratio=s.float_("no_face_ratio", gt=0.0, le=1.0),
    )
    if cfg.theta_base_deg > cfg.theta_max_deg:
        raise ConfigError("decision.theta_base_deg: must be <= theta_max_deg")
    s.warn_unknown()
    return cfg


def _parse_output(s: _Section) -> OutputConfig:
    e = s.section("events")
    events = EventsConfig(callback=e.bool_("callback"))
    e.warn_unknown()
    cfg = OutputConfig(
        log_path=s.str_("log_path"),
        overlay=s.bool_("overlay"),
        mirror_display=s.bool_("mirror_display"),
        events=events,
    )
    s.warn_unknown()
    return cfg


def _parse_debug(s: _Section) -> DebugConfig:
    cfg = DebugConfig(enabled=s.bool_("enabled"), save_video=s.bool_("save_video"))
    s.warn_unknown()
    return cfg


# --------------------------------------------------------------------------- публичный API


def parse_config(data: Any) -> AppConfig:
    """Конфиг из уже распарсенного YAML (dict). Бросает ConfigError."""
    root = _Section(data, "")
    cfg = AppConfig(
        source=_parse_source(root.section("source")),
        camera=_parse_camera(root.section("camera")),
        robot=_parse_robot(root.section("robot")),
        face=_parse_face(root.section("face")),
        head_pose=_parse_head_pose(root.section("head_pose")),
        gaze=_parse_gaze(root.section("gaze")),
        objects=_parse_objects(root.section("objects")),
        depth=_parse_depth(root.section("depth")),
        decision=_parse_decision(root.section("decision")),
        output=_parse_output(root.section("output")),
        debug=_parse_debug(root.section("debug")),
    )
    root.warn_unknown()
    return cfg


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Прочитать и провалидировать config.yaml. Бросает ConfigError (в т.ч. если файла нет)."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read config {p}: {e}") from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {p}: {e}") from e
    return parse_config(data)


def intrinsics_for(cfg: CameraConfig, width: int, height: int) -> CameraIntrinsics:
    """Intrinsics для кадра фактического размера width×height.

    Калибровка того же размера — как есть; другого размера — масштабируется (fx, cx по ширине; fy, cy по
    высоте). Без калибровки: fx = fy = w / (2·tan(hfov/2)), cx = w/2, cy = h/2.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"frame size must be positive, got {width}x{height}")
    cal = cfg.intrinsics
    if cal is not None:
        if (cal.width, cal.height) == (width, height):
            return cal
        sx, sy = width / cal.width, height / cal.height
        log.warning(
            "camera.intrinsics calibrated for %dx%d, frame is %dx%d: scaling (sx=%.3f, sy=%.3f)",
            cal.width,
            cal.height,
            width,
            height,
            sx,
            sy,
        )
        return CameraIntrinsics(
            fx=cal.fx * sx,
            fy=cal.fy * sy,
            cx=cal.cx * sx,
            cy=cal.cy * sy,
            width=width,
            height=height,
            dist=cal.dist,
        )
    f = width / (2.0 * math.tan(math.radians(cfg.hfov_deg) / 2.0))
    return CameraIntrinsics(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0, width=width, height=height)


def resolve_source(cfg: SourceConfig, cli_value: str | None) -> SourceConfig:
    """Перекрыть источник значением `--source`: цифры → webcam, URL → url, иначе → file."""
    if cli_value is None:
        return cfg
    value = cli_value.strip()
    if not value:
        raise ConfigError("--source: must not be empty")
    if value.isdigit():
        return replace(cfg, type="webcam", webcam_index=int(value))
    if value.lower().startswith(URL_SCHEMES):
        return replace(cfg, type="url", url=value)
    return replace(cfg, type="file", file_path=value)
