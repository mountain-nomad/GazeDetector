"""Детектор объектов открытого словаря (этап 5, FR-4): YOLO-World из `ultralytics`.

Словарь — из `config.objects.prompts`: у label может быть несколько промптов-синонимов, все они — классы
детектора, и каждый отображается обратно в свой label. Фоновые промпты (`objects.detector.background_prompts`,
напр. person/hand) детектор тоже видит; с `agnostic_nms` такой класс выигрывает NMS у ложного «toy» на
человеке или руке, после чего фоновые боксы отбрасываются и наружу не выходят.

`ultralytics`/`torch` импортируются только при создании `YoloWorldDetector`: чистые функции модуля (словарь,
перевод выхода модели в `Detection`, выбор устройства) и тесты работают без них.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from src.config import ObjectPrompt, ObjectsConfig
from src.contracts import Detection, Frame

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- чистые функции


def build_vocabulary(
    prompts: Sequence[ObjectPrompt], background: Sequence[str] = ()
) -> tuple[list[str], list[str | None]]:
    """Классы детектора и их label: (тексты классов, label для каждого класса; None — фон).

    Порядок: промпты объектов в порядке конфига, затем фоновые. Повторы текста (без учёта регистра)
    не дублируются — конфиг их и так запрещает между разными label.
    """
    texts: list[str] = []
    labels: list[str | None] = []
    seen: set[str] = set()
    entries: list[tuple[str, str | None]] = [(t, p.label) for p in prompts for t in p.prompts]
    entries += [(t, None) for t in background]
    for text, label in entries:
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        texts.append(text)
        labels.append(label)
    if not any(label is not None for label in labels):
        raise ValueError("vocabulary has no object prompts")
    return texts, labels


def to_detections(
    xyxy: ArrayLike,
    cls: ArrayLike,
    conf: ArrayLike,
    class_labels: Sequence[str | None],
    min_conf: float,
    frame_size: tuple[int, int] | None = None,
) -> list[Detection]:
    """Выход модели (боксы xyxy в пикселях кадра, индексы классов, score) → `Detection`.

    Отбрасываются фоновые классы (label None), неизвестные индексы, score < min_conf и вырожденные боксы.
    `frame_size=(w, h)` — обрезка боксов по кадру. Результат отсортирован по убыванию score.
    """
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(cls).reshape(-1).astype(np.int64)
    scores = np.asarray(conf, dtype=np.float64).reshape(-1)
    if not (len(boxes) == len(classes) == len(scores)):
        raise ValueError(f"length mismatch: {len(boxes)} boxes, {len(classes)} classes, {len(scores)} scores")
    if frame_size is not None:
        w, h = frame_size
        boxes = boxes.copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0.0, float(w))
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0.0, float(h))
    result: list[Detection] = []
    for box, c, s in zip(boxes, classes, scores, strict=True):
        if not (0 <= c < len(class_labels)):
            continue
        label = class_labels[c]
        if label is None or not np.isfinite(s) or s < min_conf:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        if not (x2 > x1 and y2 > y1):
            continue
        result.append(Detection(bbox_px=(x1, y1, x2, y2), label=label, score=float(s)))
    result.sort(key=lambda d: d.score, reverse=True)
    return result


def resolve_device(
    requested: str, *, mps_ok: bool, cuda_ok: bool, key: str = "objects.detector.device"
) -> str:
    """'auto' → cuda > mps > cpu; явное устройство — как есть, если доступно, иначе cpu.

    `key` — ключ конфига для warning (этап 6 переиспользует для `depth.device`).
    """
    if requested == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if requested == "cuda" and not cuda_ok:
        log.warning("%s=cuda is not available, using cpu", key)
        return "cpu"
    if requested == "mps" and not mps_ok:
        log.warning("%s=mps is not available, using cpu", key)
        return "cpu"
    return requested


# --------------------------------------------------------------------------- YOLO-World


class YoloWorldDetector:
    """Реализация протокола `ObjectDetector` на ultralytics YOLO-World.

    Модель создаётся и классы задаются (`set_classes`) один раз в конструкторе, затем прогрев. Если прогрев
    или вызов на mps падает — переход на cpu с warning. Вызывать `detect` из одного потока.
    """

    def __init__(self, cfg: ObjectsConfig) -> None:
        self._cfg = cfg
        d = cfg.detector
        model_path = Path(d.model)
        models_dir = model_path.parent.resolve()
        models_dir.mkdir(parents=True, exist_ok=True)
        # Настройки ultralytics — в папке моделей проекта, а не в глобальном профиле пользователя: туда же
        # (weights_dir) уходят веса CLIP для set_classes. Переменную надо выставить до импорта ultralytics.
        os.environ.setdefault("YOLO_CONFIG_DIR", str(models_dir))
        import torch  # ленивый импорт: тесты модуля идут без torch/ultralytics
        from ultralytics import YOLO, settings

        # Телеметрия ultralytics выключена (кадры и так никуда не уходят).
        settings.update({"sync": False, "weights_dir": str(models_dir)})
        if d.threads > 0:
            torch.set_num_threads(d.threads)

        self.class_texts, self.class_labels = build_vocabulary(cfg.prompts, d.background_prompts)
        self.min_conf = min(d.conf, cfg.tracker.low_conf)
        """Детектор отдаёт и «low» детекции — вторая стадия ByteTrack продлевает ими треки."""

        if not model_path.is_file():
            log.info("object model %s not found, ultralytics will download it", model_path)
        self._model: Any = YOLO(str(model_path))
        t0 = time.perf_counter()
        self._model.set_classes(self.class_texts)
        log.info(
            "object classes (%d, set in %.1fs): %s",
            len(self.class_texts),
            time.perf_counter() - t0,
            ", ".join(
                f"{t}->{lb or '<bg>'}" for t, lb in zip(self.class_texts, self.class_labels, strict=True)
            ),
        )

        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        self.device = resolve_device(d.device, mps_ok=mps_ok, cuda_ok=torch.cuda.is_available())
        try:
            self._warmup()
        except Exception as e:  # любой сбой бэкенда (mps/cuda) → cpu
            if self.device == "cpu":
                raise
            log.warning(
                "object detector on %s failed (%s: %s), falling back to cpu", self.device, type(e).__name__, e
            )
            self.device = "cpu"
            self._warmup()
        log.info(
            "object detector: %s on %s, imgsz=%d, conf>=%.2f", model_path, self.device, d.imgsz, self.min_conf
        )

    def _predict(self, image: np.ndarray) -> Any:
        d = self._cfg.detector
        return self._model.predict(
            image,
            conf=self.min_conf,
            imgsz=d.imgsz,
            device=self.device,
            agnostic_nms=d.agnostic_nms,
            verbose=False,
            save=False,
        )

    def _warmup(self) -> None:
        img = np.zeros((self._cfg.detector.imgsz, self._cfg.detector.imgsz, 3), dtype=np.uint8)
        for _ in range(2):
            self._predict(img)

    def detect(self, frame: Frame) -> list[Detection]:
        try:
            results = self._predict(frame.image)
        except Exception as e:
            if self.device == "cpu":
                raise
            log.warning(
                "object detector on %s failed (%s: %s), falling back to cpu", self.device, type(e).__name__, e
            )
            self.device = "cpu"
            results = self._predict(frame.image)
        if not results:
            return []
        boxes = results[0].boxes
        h, w = frame.image.shape[:2]
        return to_detections(
            boxes.xyxy.cpu().numpy(),
            boxes.cls.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            self.class_labels,
            self.min_conf,
            frame_size=(w, h),
        )
