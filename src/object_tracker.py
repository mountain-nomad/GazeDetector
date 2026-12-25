"""Трекинг объектов (этап 5, FR-4): ByteTrack на numpy + фильтр боксов на лице.

Конвейер объектов: `detect` → `filter_face_overlap` (бокса лица у трекера нет, поэтому фильтр — отдельный
шаг до него) → `ByteTracker.update`.

ByteTrack (Zhang et al., 2022), упрощённо под наш случай (единицы объектов, ~5 Гц):
1. детекции делятся на high (score ≥ `detector.conf`) и low (`tracker.low_conf` ≤ score < high);
2. все треки ↔ high по IoU, жадно (объектов мало — Венгерский алгоритм не нужен);
3. оставшиеся подтверждённые треки ↔ low — low только продлевают треки, новых не создают;
4. несопоставленные high → новые неподтверждённые треки; ID выдаётся после `min_hits` попаданий;
   неподтверждённый трек без попадания в следующем вызове удаляется (шум не съедает ID);
5. подтверждённый трек хранится `lost_buffer_s` секунд после последнего попадания и может вернуться
   с тем же ID; наружу отдаётся ещё `hold_s` секунд с последним боксом.

Все времена — в секундах по `Frame.ts`, а не в кадрах: при 5 Гц (или ниже, если детектор не успевает)
поведение то же. Сопоставление не зависит от класса: открытый словарь мигает между «toy» и «ball» на
одном предмете; label трека — максимум накопленного (EMA) score по label, ID при смене label не меняется.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.config import TrackerConfig
from src.contracts import BBox, Detection, Frame, TrackedObject

log = logging.getLogger(__name__)

_LABEL_EMA = 0.3
"""Вес нового попадания в голосовании за label трека."""


def bbox_iou(a: BBox, b: BBox) -> float:
    """IoU двух боксов (x1, y1, x2, y2); 0 для непересекающихся и вырожденных."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def filter_face_overlap(
    detections: Sequence[Detection], face_bbox: BBox | None, iou_thr: float
) -> list[Detection]:
    """Убрать детекции, у которых IoU с боксом лица ≥ `iou_thr` (ложные объекты на лице).

    `face_bbox=None` (лица нет) — без изменений. `iou_thr=0` отключает фильтр.
    """
    if face_bbox is None or iou_thr <= 0:
        return list(detections)
    return [d for d in detections if bbox_iou(d.bbox_px, face_bbox) < iou_thr]


@dataclass(slots=True)
class _Track:
    bbox: BBox
    score: float
    first_ts: float
    last_ts: float
    frame_idx: int
    hits: int = 1
    track_id: int | None = None
    """None, пока трек не подтверждён."""
    label_votes: dict[str, float] = field(default_factory=dict)

    @property
    def confirmed(self) -> bool:
        return self.track_id is not None

    @property
    def label(self) -> str:
        return max(self.label_votes.items(), key=lambda kv: kv[1])[0]

    def vote(self, label: str, score: float) -> None:
        for k in self.label_votes:
            self.label_votes[k] *= 1.0 - _LABEL_EMA
        self.label_votes[label] = self.label_votes.get(label, 0.0) + _LABEL_EMA * score

    def hit(self, det: Detection, frame: Frame) -> None:
        self.bbox = det.bbox_px
        self.score = det.score
        self.last_ts = frame.ts
        self.frame_idx = frame.idx
        self.hits += 1
        self.vote(det.label, det.score)


def _greedy_match(
    tracks: Sequence[_Track], dets: Sequence[Detection], min_iou: float
) -> list[tuple[int, int]]:
    """Пары (индекс трека, индекс детекции) по убыванию IoU; подтверждённые треки — при равенстве первыми."""
    pairs: list[tuple[float, bool, int, int]] = []
    for ti, t in enumerate(tracks):
        for di, d in enumerate(dets):
            iou = bbox_iou(t.bbox, d.bbox_px)
            if iou >= min_iou:
                pairs.append((iou, t.confirmed, ti, di))
    pairs.sort(key=lambda p: (p[0], p[1]), reverse=True)
    used_t: set[int] = set()
    used_d: set[int] = set()
    result: list[tuple[int, int]] = []
    for _, _, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        result.append((ti, di))
    return result


class ByteTracker:
    """Реализация протокола `ObjectTracker` (ByteTrack, параметры в секундах)."""

    def __init__(self, cfg: TrackerConfig, high_conf: float) -> None:
        if cfg.low_conf > high_conf:
            raise ValueError("tracker.low_conf must be <= detector conf")
        self._cfg = cfg
        self._high = high_conf
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._last_ts: float | None = None
        self.tracks_created = 0
        """Сколько подтверждённых треков (ID) выдано."""
        self.longest_track_s = 0.0
        """Самое долгое время жизни подтверждённого трека (от первого до последнего попадания), с."""
        self.longest_track_desc = ""

    def reset(self) -> None:
        self._tracks.clear()
        self._last_ts = None

    def update(self, detections: Sequence[Detection], frame: Frame) -> list[TrackedObject]:
        cfg = self._cfg
        ts = frame.ts
        if self._last_ts is not None and ts < self._last_ts:
            log.info("tracker: time went backwards (%.3f < %.3f), reset", ts, self._last_ts)
            self.reset()
        self._last_ts = ts

        # Удалить потерянные дольше буфера.
        self._tracks = [t for t in self._tracks if ts - t.last_ts <= cfg.lost_buffer_s]

        high = [d for d in detections if d.score >= self._high]
        low = [d for d in detections if cfg.low_conf <= d.score < self._high]

        # Стадия 1: все треки ↔ high.
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for ti, di in _greedy_match(self._tracks, high, cfg.match_iou):
            self._tracks[ti].hit(high[di], frame)
            matched_t.add(ti)
            matched_d.add(di)

        # Стадия 2: оставшиеся подтверждённые треки ↔ low.
        rest = [ti for ti, t in enumerate(self._tracks) if ti not in matched_t and t.confirmed]
        for ri, di in _greedy_match([self._tracks[ti] for ti in rest], low, cfg.match_iou):
            ti = rest[ri]
            self._tracks[ti].hit(low[di], frame)
            matched_t.add(ti)

        # Неподтверждённые без попадания — удалить; новые high — неподтверждённые треки.
        kept: list[_Track] = [t for ti, t in enumerate(self._tracks) if t.confirmed or ti in matched_t]
        for di, d in enumerate(high):
            if di in matched_d:
                continue
            t = _Track(bbox=d.bbox_px, score=d.score, first_ts=ts, last_ts=ts, frame_idx=frame.idx)
            t.vote(d.label, d.score)
            kept.append(t)
        self._tracks = kept

        # Подтверждение и выход.
        out: list[TrackedObject] = []
        for t in self._tracks:
            if not t.confirmed and t.hits >= cfg.min_hits:
                t.track_id = self._next_id
                self._next_id += 1
                self.tracks_created += 1
                log.debug("tracker: new track #%d %s", t.track_id, t.label)
            if not t.confirmed:
                continue
            life = t.last_ts - t.first_ts
            if life > self.longest_track_s:
                self.longest_track_s = life
                self.longest_track_desc = f"{t.label}#{t.track_id}"
            if ts - t.last_ts <= cfg.hold_s:
                assert t.track_id is not None
                out.append(
                    TrackedObject(
                        track_id=t.track_id,
                        label=t.label,
                        bbox_px=t.bbox,
                        score=t.score,
                        frame_idx=t.frame_idx,
                        ts=t.last_ts,
                    )
                )
        out.sort(key=lambda o: o.track_id)
        return out
