"""Этап 7: цель по кадру, секундное окно, событие смены цели. Синтетические векторы, без mediapipe/torch.

Сцена: человек перед камерой, E = (0, 0, 0.8); робот = камера (offset 0); объекты между ними, ниже и правее.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.config import DecisionConfig, RobotConfig, load_config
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
    TargetChangeEvent,
    TrackedObject,
)
from src.decision_engine import (
    GazeDecisionEngine,
    MajorityWindowAggregator,
    object_key,
    snapshot_is_fresh,
    theta_threshold_deg,
)
from src.events import EventDispatcher

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
_IMG = np.zeros((4, 4, 3), dtype=np.uint8)

E = np.array([0.0, 0.0, 0.8])
ROBOT_T = np.array([0.0, 0.0, 0.0])
BALL_T = np.array([0.3, 0.25, 0.4])
"""|V| ≈ 0.56 м, ~44° от направления на робота."""

ROBOT_CFG = RobotConfig(offset_m=(0.0, 0.0, 0.0), radius_m=0.10)
DECISION = DecisionConfig(theta_base_deg=8.0, theta_max_deg=25.0, window_s=1.0, no_face_ratio=0.5)
STALE_S = 1.0


# --------------------------------------------------------------------------- помощники


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def rotated(direction: np.ndarray, deg: float) -> np.ndarray:
    """Единичный вектор ровно на `deg` градусов от `direction`."""
    u = unit(direction)
    w = unit(np.cross(u, np.array([0.0, 1.0, 0.0])))
    a = math.radians(deg)
    return math.cos(a) * u + math.sin(a) * w


def frame(wall_ts: float = 100.2, ts: float | None = None, idx: int = 0) -> Frame:
    return Frame(image=_IMG, ts=wall_ts if ts is None else ts, wall_ts=wall_ts, idx=idx, source_id="test")


def gaze(G: np.ndarray, *, blink: bool = False, conf: float = 1.0) -> GazeObs:
    return GazeObs(
        frame_idx=0, ts=0.0, E=E.copy(), G=unit(G), confidence=0.0 if blink else conf, is_blink=blink
    )


def look_at(T: np.ndarray, **kw: bool) -> GazeObs:
    return gaze(T - E, **kw)


def obj(track_id: int, label: str, center: np.ndarray | None, radius: float | None = 0.1) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        label=label,
        bbox_px=(0.0, 0.0, 10.0, 10.0),
        score=0.9,
        frame_idx=0,
        ts=0.0,
        center_3d=None if center is None else np.asarray(center, dtype=np.float64),
        radius_m=radius if center is not None else None,
        depth_source="size_prior" if center is not None else None,
    )


def snap(*objects: TrackedObject, ts: float = 100.2) -> ObjectsSnapshot:
    return ObjectsSnapshot(frame_idx=0, ts=ts, objects=tuple(objects))


@pytest.fixture
def engine() -> GazeDecisionEngine:
    return GazeDecisionEngine(ROBOT_CFG, DECISION, STALE_S)


@pytest.fixture
def agg() -> MajorityWindowAggregator:
    return MajorityWindowAggregator(DECISION)


def dec(wall_ts: float, state: FrameState, target: str, theta: float | None = None) -> FrameDecision:
    if state == "no_face":
        target, theta = NO_FACE, None
    return FrameDecision(
        frame_idx=0,
        ts=wall_ts,
        wall_ts=wall_ts,
        state=state,
        target=target,
        track_id=None,
        theta_deg=theta,
    )


def push_all(
    agg: MajorityWindowAggregator, decisions: list[FrameDecision], fps: float = 30.0
) -> list[SecondResult]:
    out = [agg.push(d, fps) for d in decisions]
    return [r for r in out if r is not None]


def window(second: int, *items: tuple[FrameState, str, float | None]) -> list[FrameDecision]:
    """Решения кадров, равномерно разложенные внутри секунды `second`."""
    n = len(items)
    return [dec(second + (i + 0.5) / n, s, t, th) for i, (s, t, th) in enumerate(items)]


# --------------------------------------------------------------------------- порог и свежесть


def test_threshold_formula_and_cap() -> None:
    assert theta_threshold_deg(0.1, 0.8, 8.0, 25.0) == pytest.approx(8.0 + math.degrees(math.atan(0.125)))
    assert theta_threshold_deg(1.0, 0.1, 8.0, 25.0) == 25.0
    # чем больше цель (или ближе), тем шире порог
    assert theta_threshold_deg(0.2, 1.0, 8.0, 25.0) > theta_threshold_deg(0.05, 1.0, 8.0, 25.0)
    assert theta_threshold_deg(0.1, 0.5, 8.0, 25.0) > theta_threshold_deg(0.1, 1.5, 8.0, 25.0)


def test_snapshot_freshness_boundary() -> None:
    s = snap(ts=10.0)
    assert snapshot_is_fresh(s, 11.0, 1.0)
    assert not snapshot_is_fresh(s, 11.01, 1.0)


def test_object_key() -> None:
    assert object_key(obj(3, "ball", BALL_T)) == "BALL#3"


# --------------------------------------------------------------------------- решение по кадру


def test_look_at_robot(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), look_at(ROBOT_T), snap(obj(3, "ball", BALL_T)))
    assert (d.state, d.target, d.track_id) == ("face", ROBOT, None)
    assert d.theta_deg == pytest.approx(0.0, abs=1e-6)
    assert set(d.thetas_deg) == {"ROBOT", "BALL#3"}
    assert d.thetas_deg["BALL#3"] > 40.0


def test_look_at_object(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), look_at(BALL_T), snap(obj(3, "ball", BALL_T)))
    assert (d.target, d.track_id) == ("BALL", 3)
    assert d.theta_deg == pytest.approx(0.0, abs=1e-6)


def test_look_past_everything(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), gaze(np.array([0.0, -1.0, 0.0])), snap(obj(3, "ball", BALL_T)))
    assert (d.state, d.target, d.track_id, d.theta_deg) == ("face", NONE, None, None)
    assert set(d.thetas_deg) == {"ROBOT", "BALL#3"}
    dbg = engine.last_debug
    assert dbg is not None and not any(t.hit for t in dbg.targets)


def test_two_candidates_smaller_theta_wins(engine: GazeDecisionEngine) -> None:
    ball, toy = np.array([0.10, 0.2, 0.4]), np.array([0.16, 0.2, 0.4])  # ~7.5° друг от друга
    objects = snap(obj(3, "ball", ball), obj(4, "toy", toy))
    d = engine.decide(frame(), look_at(np.array([0.14, 0.2, 0.4])), objects)
    dbg = engine.last_debug
    assert dbg is not None and {t.key for t in dbg.targets if t.hit} == {"BALL#3", "TOY#4"}
    assert (d.target, d.track_id) == ("TOY", 4)
    assert d.theta_deg == pytest.approx(d.thetas_deg["TOY#4"])
    assert d.thetas_deg["TOY#4"] < d.thetas_deg["BALL#3"]
    d = engine.decide(frame(), look_at(np.array([0.12, 0.2, 0.4])), objects)
    assert (d.target, d.track_id) == ("BALL", 3)


def test_threshold_grows_with_size(engine: GazeDecisionEngine) -> None:
    G = rotated(BALL_T - E, 12.0)  # 12° мимо центра мяча
    small = engine.decide(frame(), gaze(G), snap(obj(3, "ball", BALL_T, radius=0.01)))
    assert small.target == NONE  # порог 8 + 1.0°
    big = engine.decide(frame(), gaze(G), snap(obj(3, "ball", BALL_T, radius=0.15)))
    assert big.target == "BALL"  # порог 8 + 15°
    assert big.theta_deg == pytest.approx(12.0, abs=1e-6)


def test_threshold_is_capped_by_theta_max(engine: GazeDecisionEngine) -> None:
    huge = obj(3, "ball", BALL_T, radius=5.0)  # atan(r/|V|) ≈ 84° → порог упирается в 25°
    assert engine.decide(frame(), gaze(rotated(BALL_T - E, 24.0)), snap(huge)).target == "BALL"
    assert engine.decide(frame(), gaze(rotated(BALL_T - E, 26.0)), snap(huge)).target == NONE


def test_no_gaze_is_no_face(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(wall_ts=5.5, idx=7), None, snap(obj(3, "ball", BALL_T)))
    assert (d.state, d.target, d.track_id, d.theta_deg, d.thetas_deg) == ("no_face", NO_FACE, None, None, {})
    assert (d.frame_idx, d.wall_ts) == (7, 5.5)


def test_blink_frame_keeps_target_but_is_marked(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), look_at(BALL_T, blink=True), snap(obj(3, "ball", BALL_T)))
    assert (d.state, d.target) == ("blink", "BALL")


def test_zero_confidence_without_blink_still_votes(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), gaze(ROBOT_T - E, conf=0.0), None)
    assert (d.state, d.target) == ("face", ROBOT)


def test_stale_objects_are_ignored(engine: GazeDecisionEngine) -> None:
    f = frame(wall_ts=100.0, ts=50.0)
    stale = engine.decide(f, look_at(BALL_T), snap(obj(3, "ball", BALL_T), ts=50.0 - 1.5))
    assert stale.target == NONE and set(stale.thetas_deg) == {"ROBOT"}
    dbg = engine.last_debug
    assert dbg is not None and not dbg.objects_fresh and dbg.snapshot_age_s == pytest.approx(1.5)
    fresh = engine.decide(f, look_at(BALL_T), snap(obj(3, "ball", BALL_T), ts=50.0 - 0.5))
    assert fresh.target == "BALL"
    # граница включительно: ровно stale_after_s — ещё годен
    edge = engine.decide(f, look_at(BALL_T), snap(obj(3, "ball", BALL_T), ts=50.0 - STALE_S))
    assert edge.target == "BALL"


def test_objects_without_3d_are_skipped(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), look_at(BALL_T), snap(obj(3, "ball", None), obj(4, "toy", BALL_T)))
    assert (d.target, d.track_id) == ("TOY", 4)
    assert set(d.thetas_deg) == {"ROBOT", "TOY#4"}
    assert engine.last_debug is not None and engine.last_debug.n_without_3d == 1


def test_without_snapshot_only_robot(engine: GazeDecisionEngine) -> None:
    d = engine.decide(frame(), look_at(BALL_T), None)
    assert d.target == NONE and set(d.thetas_deg) == {"ROBOT"}


def test_robot_offset_from_config_is_the_target() -> None:
    offset = np.array([0.0, -0.08, 0.0])  # лицо робота на 8 см выше камеры
    eng = GazeDecisionEngine(RobotConfig(offset_m=(0.0, -0.08, 0.0), radius_m=0.1), DECISION, STALE_S)
    d = eng.decide(frame(), look_at(offset), None)
    assert d.target == ROBOT and d.theta_deg == pytest.approx(0.0, abs=1e-6)


def test_engine_from_repo_config() -> None:
    cfg = load_config(REPO_CONFIG)
    eng = GazeDecisionEngine(cfg.robot, cfg.decision, cfg.objects.stale_after_s)
    assert eng.decide(frame(), look_at(ROBOT_T), None).target == ROBOT


# --------------------------------------------------------------------------- секундное окно


def test_majority_confidence_and_median_theta(agg: MajorityWindowAggregator) -> None:
    w = window(
        10,
        *(("face", ROBOT, th) for th in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)),
        *(("face", "BALL", 1.0) for _ in range(3)),
        ("blink", "BALL", 1.0),
    )
    assert push_all(agg, w, fps=30.0) == []
    res = agg.push(dec(11.1, "face", ROBOT, 1.0), 20.0)
    assert res is not None
    assert (res.second, res.target, res.n_frames) == (10, ROBOT, 10)
    assert res.confidence == pytest.approx(6 / 9)  # моргание не голосует
    assert res.theta_deg == pytest.approx(4.5)
    assert res.fps == pytest.approx(30.0)


def test_none_wins_with_no_theta(agg: MajorityWindowAggregator) -> None:
    push_all(agg, window(3, ("face", NONE, None), ("face", NONE, None), ("face", ROBOT, 4.0)))
    res = agg.flush()
    assert res is not None and (res.target, res.theta_deg) == (NONE, None)
    assert res.confidence == pytest.approx(2 / 3)


def test_same_label_objects_vote_together(engine: GazeDecisionEngine, agg: MajorityWindowAggregator) -> None:
    other = np.array([-0.3, 0.25, 0.4])
    objects = snap(obj(3, "ball", BALL_T), obj(5, "ball", other))
    decisions = []
    for i, T in enumerate([BALL_T, BALL_T, other, other, ROBOT_T, ROBOT_T, ROBOT_T]):
        decisions.append(engine.decide(frame(wall_ts=7.0 + i / 10, ts=100.2), look_at(T), objects))
    assert {d.track_id for d in decisions if d.target == "BALL"} == {3, 5}
    push_all(agg, decisions)
    res = agg.flush()
    assert res is not None and res.target == "BALL" and res.confidence == pytest.approx(4 / 7)


def test_window_follows_wall_ts_not_ts(agg: MajorityWindowAggregator) -> None:
    a = FrameDecision(
        frame_idx=0, ts=5.0, wall_ts=20.9, state="face", target=ROBOT, track_id=None, theta_deg=1.0
    )
    b = FrameDecision(
        frame_idx=1, ts=5.0, wall_ts=21.0, state="face", target=NONE, track_id=None, theta_deg=None
    )
    assert agg.push(a, 30.0) is None
    res = agg.push(b, 30.0)
    assert res is not None and (res.second, res.target) == (20, ROBOT)


def test_second_is_floor_of_window_start(agg: MajorityWindowAggregator) -> None:
    agg.push(dec(1767000000.7, "face", ROBOT, 1.0), 30.0)
    res = agg.flush()
    assert res is not None and res.second == 1767000000


def test_no_face_ratio_boundary(agg: MajorityWindowAggregator) -> None:
    # 5 из 10 без лица при no_face_ratio 0.5 → NO_FACE (граница включительно)
    push_all(
        agg,
        window(0, *(("no_face", NO_FACE, None) for _ in range(5)), *(("face", ROBOT, 2.0) for _ in range(5))),
    )
    res = agg.flush()
    assert res is not None and (res.target, res.theta_deg) == (NO_FACE, None)
    assert res.confidence == pytest.approx(0.5)
    # 4 из 10 → большинство среди кадров с лицом
    push_all(
        agg,
        window(1, *(("no_face", NO_FACE, None) for _ in range(4)), *(("face", ROBOT, 2.0) for _ in range(6))),
    )
    res = agg.flush()
    assert res is not None and res.target == ROBOT and res.confidence == pytest.approx(1.0)


def test_only_blinks_holds_previous_target(agg: MajorityWindowAggregator) -> None:
    push_all(agg, window(0, *(("face", "BALL", 3.0) for _ in range(5))))
    push_all(agg, window(1, *(("blink", NONE, None) for _ in range(5))))
    res = agg.flush()
    assert res is not None
    assert (res.second, res.target, res.confidence, res.theta_deg) == (1, "BALL", 0.0, None)
    assert agg.previous_target == "BALL"


def test_only_blinks_without_previous_is_none(agg: MajorityWindowAggregator) -> None:
    push_all(agg, window(0, *(("blink", ROBOT, 1.0) for _ in range(5))))
    res = agg.flush()
    assert res is not None and (res.target, res.confidence) == (NONE, 0.0)


def test_only_blinks_after_no_face_is_none(agg: MajorityWindowAggregator) -> None:
    push_all(agg, window(0, *(("no_face", NO_FACE, None) for _ in range(5))))
    push_all(agg, window(1, ("blink", ROBOT, 1.0), ("blink", ROBOT, 1.0), ("no_face", NO_FACE, None)))
    res = agg.flush()
    assert res is not None and (res.target, res.confidence) == (NONE, 0.0)


def test_empty_window(agg: MajorityWindowAggregator) -> None:
    assert agg.flush() is None  # окна нет вовсе
    push_all(agg, window(10, ("face", ROBOT, 1.0), ("face", ROBOT, 1.0)))
    # 5 секунд без кадров (обрыв источника): строк за них нет, закрывается только окно 10
    res = agg.push(dec(15.5, "face", "BALL", 2.0), 30.0)
    assert res is not None and res.second == 10
    last = agg.flush()
    assert last is not None and (last.second, last.target, last.n_frames) == (15, "BALL", 1)
    assert agg.flush() is None


def test_tie_prefers_previous_target(agg: MajorityWindowAggregator) -> None:
    push_all(agg, window(0, ("face", "BALL", 9.0)))
    push_all(
        agg, window(1, *(("face", ROBOT, 1.0) for _ in range(3)), *(("face", "BALL", 9.0) for _ in range(3)))
    )
    res = agg.flush()
    assert res is not None and res.target == "BALL" and res.confidence == pytest.approx(0.5)


def test_tie_without_previous_prefers_smaller_median_theta(agg: MajorityWindowAggregator) -> None:
    push_all(
        agg,
        window(0, ("face", ROBOT, 5.0), ("face", ROBOT, 5.0), ("face", "BALL", 3.0), ("face", "BALL", 3.0)),
    )
    res = agg.flush()
    assert res is not None and res.target == "BALL"


def test_tie_with_none_prefers_real_target() -> None:
    agg = MajorityWindowAggregator(DECISION)
    push_all(agg, window(0, ("face", NONE, None), ("face", "TOY", 12.0)))
    res = agg.flush()
    assert res is not None and res.target == "TOY"


def test_window_length_from_config() -> None:
    agg = MajorityWindowAggregator(DecisionConfig(8.0, 25.0, window_s=2.0, no_face_ratio=0.5))
    assert agg.push(dec(10.1, "face", ROBOT, 1.0), 30.0) is None
    assert agg.push(dec(11.9, "face", ROBOT, 1.0), 30.0) is None  # то же окно [10, 12)
    res = agg.push(dec(12.0, "face", NONE), 30.0)
    assert res is not None and (res.second, res.n_frames) == (10, 2)


# --------------------------------------------------------------------------- события


class RecordingSink:
    def __init__(self) -> None:
        self.seconds: list[SecondResult] = []
        self.events: list[TargetChangeEvent] = []

    def on_second(self, result: SecondResult) -> None:
        self.seconds.append(result)

    def on_change(self, event: TargetChangeEvent) -> None:
        self.events.append(event)


def result(second: int, target: str) -> SecondResult:
    return SecondResult(second=second, target=target, theta_deg=None, confidence=1.0, fps=30.0, n_frames=30)


def test_event_only_on_change() -> None:
    sink = RecordingSink()
    disp = EventDispatcher([sink])
    returned = [disp.publish(result(i, t)) for i, t in enumerate([ROBOT, ROBOT, "BALL", "BALL", NONE])]
    assert len(sink.seconds) == 5
    assert [(e.second, e.previous, e.current) for e in sink.events] == [(2, ROBOT, "BALL"), (4, "BALL", NONE)]
    assert returned[0] is None  # первая секунда — не смена
    assert [e is not None for e in returned] == [False, False, True, False, True]
    assert disp.n_changes == 2 and disp.n_seconds == 5
    assert disp.target_counts == {ROBOT: 2, "BALL": 2, NONE: 1}


def test_end_to_end_three_seconds(engine: GazeDecisionEngine, agg: MajorityWindowAggregator) -> None:
    """30 FPS: секунда на робота, секунда на мяч с морганиями, секунда без лица → ROBOT, BALL, NO_FACE."""
    sink = RecordingSink()
    disp = EventDispatcher([sink])
    for i in range(90):
        t = i / 30
        f = frame(wall_ts=1000.0 + t, ts=t, idx=i)
        objects = snap(obj(3, "ball", BALL_T), ts=t)  # свежий снапшот
        if t < 1.0:
            g: GazeObs | None = look_at(ROBOT_T)
        elif t < 2.0:
            g = look_at(BALL_T, blink=(i % 10 == 0))
        else:
            g = None
        r = agg.push(engine.decide(f, g, objects), 30.0)
        if r is not None:
            disp.publish(r)
    last = agg.flush()
    assert last is not None
    disp.publish(last)
    assert [(r.second, r.target) for r in sink.seconds] == [(1000, ROBOT), (1001, "BALL"), (1002, NO_FACE)]
    assert sink.seconds[1].confidence == pytest.approx(1.0)  # моргания не голосуют, но и не мешают
    assert [(e.previous, e.current) for e in sink.events] == [(ROBOT, "BALL"), ("BALL", NO_FACE)]
