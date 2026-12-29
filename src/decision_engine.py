"""Выбор цели взгляда (этап 7): решение по кадру и секундное окно (FR-6).

Чисто вычислительный модуль: без картинок и окон OpenCV, тестируется на синтетических векторах.

Кадр (`GazeDecisionEngine.decide`), обозначения PLAN.md §1:
- цели — робот (`T = robot.offset_m`, радиус `robot.radius_m`) и объекты **свежего** снапшота
  (`frame.ts − snapshot.ts <= objects.stale_after_s`) с заполненными `center_3d` и `radius_m`;
- `V_k = T_k − E`, `θ_k = angle(G, V_k)`, порог `θ_thr = min(θ_base + atan(r_k / |V_k|), θ_max)`;
- цель засчитана при `θ_k < θ_thr`; из засчитанных побеждает минимальный θ, иначе NONE; нет взгляда → NO_FACE.
- Кадр с морганием (`state='blink'`) тоже получает цель — по удержанному G (этап 4 держит G при моргании),
  чтобы HUD не мигал, — но в секундном окне не голосует.

Окно (`MajorityWindowAggregator`) — по `Frame.wall_ts`, длина `decision.window_s`:
1. доля кадров без лица `>= decision.no_face_ratio` → NO_FACE;
2. иначе голосуют кадры `state='face'`; голосов нет (одни моргания) → цель прошлой секунды с
   `confidence = 0` (ложные моргания при взгляде вниз не дают ложных смен цели), а если прошлой нет или она
   NO_FACE — NONE;
3. иначе — цель большинства по имени (`BALL`); ничья → цель прошлой секунды, если она среди равных, затем
   меньшая медиана θ (у NONE — +∞), затем по имени.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from src.config import DecisionConfig, RobotConfig
from src.contracts import (
    NO_FACE,
    NONE,
    ROBOT,
    Frame,
    FrameDecision,
    FrameState,
    GazeObs,
    ObjectsSnapshot,
    SecondResult,
    TrackedObject,
    Vec3,
    target_name,
)
from src.geometry import angle_between_deg

_MIN_DIST_M = 1e-6
"""Цель ближе к E — направление на неё не определено, цель пропускается."""


# --------------------------------------------------------------------------- чистые функции


def theta_threshold_deg(radius_m: float, dist_m: float, base_deg: float, max_deg: float) -> float:
    """Порог угла для цели радиуса `radius_m` на расстоянии `dist_m`: min(base + atan(r/d), max), градусы."""
    return min(base_deg + math.degrees(math.atan2(radius_m, dist_m)), max_deg)


def object_key(obj: TrackedObject) -> str:
    """Ключ объекта в `FrameDecision.thetas_deg`: `BALL#3`."""
    return f"{target_name(obj.label)}#{obj.track_id}"


def snapshot_age_s(snapshot: ObjectsSnapshot, frame_ts: float) -> float:
    """Возраст снапшота относительно кадра лица (по `snapshot.ts` — кадру детектора), сек."""
    return frame_ts - snapshot.ts


def snapshot_is_fresh(snapshot: ObjectsSnapshot, frame_ts: float, stale_after_s: float) -> bool:
    """Снапшот годен для решения, если он не старше `stale_after_s` (треки в `hold_s` годны вместе с ним)."""
    return snapshot_age_s(snapshot, frame_ts) <= stale_after_s


# --------------------------------------------------------------------------- решение по кадру


@dataclass(frozen=True, slots=True, eq=False)
class TargetDebug:
    """Одна цель кадра: для HUD и векторов V на оверлее (этап 8)."""

    key: str
    """'ROBOT' или 'BALL#3'."""
    name: str
    """Имя цели в выводе: 'ROBOT', 'BALL'."""
    track_id: int | None
    T: Vec3
    """Центр цели, м, координаты камеры."""
    dist_m: float
    """|V| = |T − E|."""
    theta_deg: float
    thr_deg: float
    hit: bool
    """θ < порога."""


@dataclass(frozen=True, slots=True, eq=False)
class DecisionDebug:
    targets: tuple[TargetDebug, ...] = ()
    objects_fresh: bool = False
    """Был ли снапшот объектов и годен ли он (не старше stale_after_s)."""
    snapshot_age_s: float | None = None
    n_without_3d: int = 0
    """Объектов свежего снапшота без center_3d/radius_m (пропущены)."""


@dataclass(frozen=True, slots=True, eq=False)
class _Target:
    key: str
    name: str
    track_id: int | None
    T: Vec3
    radius_m: float


class GazeDecisionEngine:
    """Реализует `DecisionEngine`: цель взгляда в одном кадре."""

    def __init__(self, robot: RobotConfig, decision: DecisionConfig, stale_after_s: float) -> None:
        self._robot = _Target(
            key=ROBOT,
            name=ROBOT,
            track_id=None,
            T=np.array(robot.offset_m, dtype=np.float64),
            radius_m=robot.radius_m,
        )
        self._base_deg = decision.theta_base_deg
        self._max_deg = decision.theta_max_deg
        self._stale_after_s = stale_after_s
        self.last_debug: DecisionDebug | None = None

    def decide(self, frame: Frame, gaze: GazeObs | None, objects: ObjectsSnapshot | None) -> FrameDecision:
        if gaze is None:
            self.last_debug = DecisionDebug()
            return FrameDecision(
                frame_idx=frame.idx,
                ts=frame.ts,
                wall_ts=frame.wall_ts,
                state="no_face",
                target=NO_FACE,
                track_id=None,
                theta_deg=None,
            )

        targets = [self._robot]
        fresh = False
        age: float | None = None
        n_without_3d = 0
        if objects is not None:
            age = snapshot_age_s(objects, frame.ts)
            fresh = snapshot_is_fresh(objects, frame.ts, self._stale_after_s)
            if fresh:
                for obj in objects.objects:
                    if obj.center_3d is None or obj.radius_m is None:
                        n_without_3d += 1
                        continue
                    targets.append(
                        _Target(
                            key=object_key(obj),
                            name=target_name(obj.label),
                            track_id=obj.track_id,
                            T=np.asarray(obj.center_3d, dtype=np.float64),
                            radius_m=float(obj.radius_m),
                        )
                    )

        E = np.asarray(gaze.E, dtype=np.float64)
        evaluated: list[TargetDebug] = []
        for t in targets:
            V = t.T - E
            dist = float(np.linalg.norm(V))
            if not math.isfinite(dist) or dist < _MIN_DIST_M:
                continue
            theta = angle_between_deg(gaze.G, V)
            thr = theta_threshold_deg(t.radius_m, dist, self._base_deg, self._max_deg)
            evaluated.append(
                TargetDebug(
                    key=t.key,
                    name=t.name,
                    track_id=t.track_id,
                    T=t.T,
                    dist_m=dist,
                    theta_deg=theta,
                    thr_deg=thr,
                    hit=theta < thr,
                )
            )

        hits = [t for t in evaluated if t.hit]
        winner = min(hits, key=lambda t: t.theta_deg) if hits else None
        state: FrameState = "blink" if gaze.is_blink else "face"
        self.last_debug = DecisionDebug(
            targets=tuple(evaluated), objects_fresh=fresh, snapshot_age_s=age, n_without_3d=n_without_3d
        )
        return FrameDecision(
            frame_idx=frame.idx,
            ts=frame.ts,
            wall_ts=frame.wall_ts,
            state=state,
            target=winner.name if winner is not None else NONE,
            track_id=winner.track_id if winner is not None else None,
            theta_deg=winner.theta_deg if winner is not None else None,
            thetas_deg={t.key: t.theta_deg for t in evaluated},
        )


# --------------------------------------------------------------------------- секундное окно


@dataclass(slots=True)
class _Window:
    index: int
    states: list[FrameState] = field(default_factory=list)
    votes: list[tuple[str, float | None]] = field(default_factory=list)
    """(цель, θ) кадров state='face'."""
    fps: list[float] = field(default_factory=list)


class MajorityWindowAggregator:
    """Реализует `SecondAggregator`: цель большинства за окно `decision.window_s` по `wall_ts`.

    Окно закрывается первым кадром следующего окна (`push` возвращает результат) или `flush()`. Окна без
    кадров (обрыв источника) строк не дают.
    """

    def __init__(self, decision: DecisionConfig) -> None:
        self._window_s = decision.window_s
        self._no_face_ratio = decision.no_face_ratio
        self._win: _Window | None = None
        self._prev_target: str | None = None

    @property
    def previous_target(self) -> str | None:
        """Цель последнего выданного результата."""
        return self._prev_target

    def window_index(self, wall_ts: float) -> int:
        return math.floor(wall_ts / self._window_s)

    def push(self, decision: FrameDecision, fps: float) -> SecondResult | None:
        k = self.window_index(decision.wall_ts)
        result: SecondResult | None = None
        if self._win is not None and self._win.index != k:
            result = self._close()
        if self._win is None:
            self._win = _Window(index=k)
        w = self._win
        w.states.append(decision.state)
        w.fps.append(float(fps))
        if decision.state == "face":
            w.votes.append((decision.target, decision.theta_deg))
        return result

    def flush(self) -> SecondResult | None:
        if self._win is None:
            return None
        return self._close()

    def _close(self) -> SecondResult:
        w = self._win
        assert w is not None
        self._win = None
        n = len(w.states)
        n_no_face = sum(1 for s in w.states if s == "no_face")
        theta: float | None = None
        if n_no_face / n >= self._no_face_ratio:
            target, confidence = NO_FACE, n_no_face / n
        elif not w.votes:
            prev = self._prev_target
            target = prev if prev is not None and prev != NO_FACE else NONE
            confidence = 0.0
        else:
            target, confidence, theta = self._majority(w.votes)
        self._prev_target = target
        return SecondResult(
            second=math.floor(w.index * self._window_s),
            target=target,
            theta_deg=theta,
            confidence=confidence,
            fps=float(np.mean(w.fps)),
            n_frames=n,
        )

    def _majority(self, votes: Sequence[tuple[str, float | None]]) -> tuple[str, float, float | None]:
        """(победитель, доля его голосов, медиана его θ)."""
        counts = Counter(name for name, _ in votes)
        thetas: dict[str, list[float]] = {}
        for name, theta in votes:
            if theta is not None:
                thetas.setdefault(name, []).append(theta)

        def median_theta(name: str) -> float:
            values = thetas.get(name)
            return float(np.median(values)) if values else math.inf

        best = max(counts.values())
        tied = sorted(name for name, c in counts.items() if c == best)
        if self._prev_target in tied:
            winner = self._prev_target
        else:
            winner = min(tied, key=lambda name: (median_theta(name), name))
        assert winner is not None
        theta = median_theta(winner)
        return winner, counts[winner] / len(votes), theta if math.isfinite(theta) else None
