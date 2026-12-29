"""Диагностика детектора объектов (доработка этапа 5): почему не находится предмет (вилка в руке).

    python -m evaluation.probe_detector capture                 # съёмка кадров по фазам (окно с подсказками)
    python -m evaluation.probe_detector analyze                 # прогон вариантов детектора, отчёт
    python -m evaluation.probe_detector analyze --variants s640 s960

`capture` пишет кадры (PNG, незеркальные) и `index.csv` (file, phase) в `recordings/fork_probe/` — папка в
.gitignore; кадры с лицом, удалить после диагностики. Фазы `fork_*` — предмет в кадре, `neg_*` — без
предметов (проверка ложных срабатываний).

`analyze` гоняет YOLO-World с порогом 0.01 в нескольких вариантах (модель, imgsz, agnostic NMS, фоновые
промпты, промпты-«путаники» knife/spoon/...) и пишет `report.md` + контактные листы `sheet_<variant>.jpg`.
Вариант `confusers` отвечает на вопрос «найдена как другой класс?».
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import load_config
from src.object_detector import build_vocabulary

OUT_DIR = Path("recordings/fork_probe")
TARGET = "fork"
CONFUSERS = ("knife", "spoon", "toothbrush", "pen", "chopsticks", "spatula")
FORK_SYNONYMS = ("fork", "metal fork", "table fork", "silver fork")
CONF_PROBE = 0.01

PHASES: tuple[tuple[str, str], ...] = (
    ("fork_050", "FORK in hand ~0.5 m from camera. Rotate it slowly"),
    ("fork_080", "FORK ~0.8 m from camera. Rotate it slowly"),
    ("fork_100", "FORK ~1.0 m from camera. Rotate it slowly"),
    ("fork_130", "FORK ~1.3 m from camera (move back). Rotate it slowly"),
    ("fork_160", "FORK ~1.6 m from camera (move back). Rotate it slowly"),
    ("neg_hand", "NO objects: empty open hand in front of camera, move it"),
    ("neg_scene", "NO objects: just sit, hands down"),
)
"""Фазы `fork_NNN` — расстояние вилки до камеры, см."""
PREP_S = 6.0
SHOTS = 10
SHOT_EVERY_S = 0.5


# --------------------------------------------------------------------------- capture


def capture(out: Path, index: int) -> None:
    cfg = load_config()
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.source.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.source.height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open webcam {index}")
    rows: list[tuple[str, str]] = []
    try:
        for phase, hint in PHASES:
            t_phase = time.monotonic()
            shots = 0
            next_shot = t_phase + PREP_S
            while shots < SHOTS:
                ok, img = cap.read()
                if not ok:
                    continue
                now = time.monotonic()
                if now >= next_shot:
                    name = f"{phase}_{shots:02d}.png"
                    cv2.imwrite(str(out / name), img)
                    rows.append((name, phase))
                    shots += 1
                    next_shot = now + SHOT_EVERY_S
                view = cv2.flip(img, 1)
                left = next_shot - now if shots == 0 else 0.0
                status = f"get ready {left:.0f}s" if shots == 0 else f"capturing {shots}/{SHOTS}"
                for i, text in enumerate((f"[{phase}] {hint}", status, "q: abort")):
                    org = (20, 40 + 36 * i)
                    cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("probe capture", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("aborted")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        with (out / "index.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "phase"])
            w.writerows(rows)
    print(f"saved {len(rows)} frames to {out}")


# --------------------------------------------------------------------------- analyze


@dataclass(frozen=True)
class Variant:
    name: str
    model: str
    imgsz: int
    agnostic: bool = True
    background: bool = True
    confusers: bool = False
    fork_prompts: tuple[str, ...] = ("fork",)


def variants(model_s: str) -> dict[str, Variant]:
    model_m = str(Path(model_s).with_name(Path(model_s).name.replace("v8s", "v8m")))
    vs = [
        Variant("s640", model_s, 640),
        Variant("s640_noagn", model_s, 640, agnostic=False),
        Variant("s640_nobg", model_s, 640, background=False),
        Variant("s640_confusers", model_s, 640, confusers=True),
        Variant("s640_synonyms", model_s, 640, fork_prompts=FORK_SYNONYMS),
        Variant("s960", model_s, 960),
        Variant("s1280", model_s, 1280),
        Variant("m640", model_m, 640),
        Variant("m960", model_m, 960),
    ]
    return {v.name: v for v in vs}


@dataclass(frozen=True)
class Det:
    text: str
    kind: str
    """Label объекта из конфига, 'bg' (фон) или 'confuser'."""
    label: str
    conf: float
    box: tuple[float, float, float, float]

    @property
    def size(self) -> tuple[float, float]:
        return self.box[2] - self.box[0], self.box[3] - self.box[1]


class World:
    """YOLO-World с произвольным словарём (как YoloWorldDetector, но отдаёт все классы)."""

    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._classes: dict[str, list[str]] = {}

    def model(self, path: str, classes: list[str]) -> Any:
        models_dir = Path(path).parent.resolve()
        os.environ.setdefault("YOLO_CONFIG_DIR", str(models_dir))
        from ultralytics import YOLO, settings

        settings.update({"sync": False, "weights_dir": str(models_dir)})
        if path not in self._models:
            self._models[path] = YOLO(path)
        if self._classes.get(path) != classes:
            self._models[path].set_classes(classes)
            self._classes[path] = classes
        return self._models[path]


def vocabulary(v: Variant) -> tuple[list[str], list[tuple[str, str]]]:
    """Тексты классов и (kind, label) для каждого: словарь конфига с подменой промптов вилки."""
    cfg = load_config()
    prompts = [p for p in cfg.objects.prompts]
    texts, labels = build_vocabulary(prompts, cfg.objects.detector.background_prompts if v.background else ())
    meta: list[tuple[str, str]] = [("obj", lb) if lb is not None else ("bg", "bg") for lb in labels]
    # промпты вилки — из варианта
    keep = [(t, m) for t, m in zip(texts, meta, strict=True) if m != ("obj", TARGET)]
    out_t = [t for t, _ in keep] + list(v.fork_prompts)
    out_m = [m for _, m in keep] + [("obj", TARGET)] * len(v.fork_prompts)
    if v.confusers:  # путаники, которых нет в словаре конфига (spoon уже объект — он и так виден)
        known = {t.casefold() for t in out_t}
        extra = [c for c in CONFUSERS if c.casefold() not in known]
        out_t += extra
        out_m += [("confuser", c) for c in extra]
    return out_t, out_m


def run_variant(
    world: World, v: Variant, frames: Sequence[tuple[str, str, np.ndarray]], device: str
) -> tuple[dict[str, list[Det]], list[float]]:
    texts, meta = vocabulary(v)
    m = world.model(v.model, texts)
    kw = dict(
        conf=CONF_PROBE, imgsz=v.imgsz, device=device, agnostic_nms=v.agnostic, verbose=False, max_det=100
    )
    for _ in range(2):
        m.predict(frames[0][2], **kw)
    result: dict[str, list[Det]] = {}
    times: list[float] = []
    for name, _, img in frames:
        t0 = time.perf_counter()
        r = m.predict(img, **kw)[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        b = r.boxes
        dets = []
        for box, c, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy(), strict=True):
            kind, label = meta[int(c)]
            dets.append(Det(texts[int(c)], kind, label, float(s), tuple(float(x) for x in box)))  # type: ignore[arg-type]
        dets.sort(key=lambda d: d.conf, reverse=True)
        result[name] = dets
    return result, times


def best(dets: Sequence[Det], label: str) -> Det | None:
    return next((d for d in dets if d.kind == "obj" and d.label == label), None)


def classify(dets: Sequence[Det], hit_conf: float) -> str:
    """hit | a (вилка ниже порога) | b (другой класс выше вилки) | c (нет)."""
    fork = best(dets, TARGET)
    if fork is not None and fork.conf >= hit_conf:
        return "hit"
    other = next((d for d in dets if d.kind == "confuser"), None)
    if other is not None and other.conf >= 0.1 and (fork is None or other.conf > fork.conf):
        return f"b:{other.label}"
    if fork is not None:
        return "a"
    return "c"


def draw_sheet(path: Path, frames: Sequence[tuple[str, str, np.ndarray]], res: dict[str, list[Det]]) -> None:
    tiles = []
    for name, _, img in frames:
        canvas = img.copy()
        for d in res[name]:
            if d.conf < 0.05:
                continue
            color = {"obj": (0, 200, 0) if d.label == TARGET else (0, 200, 255), "bg": (160, 160, 160)}.get(
                d.kind, (255, 0, 255)
            )
            x1, y1, x2, y2 = (int(v) for v in d.box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                canvas,
                f"{d.text} {d.conf:.2f}",
                (x1, max(30, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                color,
                3,
                cv2.LINE_AA,
            )
        tile = cv2.resize(canvas, (480, 270))
        cv2.putText(tile, name, (6, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    cols = 5
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def analyze(out: Path, names: Sequence[str] | None, device: str, sheets: bool) -> None:
    cfg = load_config()
    hit_conf = cfg.objects.detector.conf
    low_conf = cfg.objects.tracker.low_conf
    with (out / "index.csv").open(encoding="utf-8") as f:
        index = [(r["file"], r["phase"]) for r in csv.DictReader(f)]
    frames = [(n, ph, cv2.imread(str(out / n))) for n, ph in index]
    fork_frames = [f for f in frames if f[1].startswith("fork")]
    neg_frames = [f for f in frames if f[1].startswith("neg")]
    all_v = variants(cfg.objects.detector.model)
    chosen = [all_v[n] for n in (names or list(all_v))]
    world = World()
    lines = [
        f"# Probe: {TARGET}, {len(fork_frames)} frames with it, {len(neg_frames)} without; device {device}",
        f"hit = {TARGET} >= {hit_conf} (detector.conf), low = >= {low_conf} (tracker.low_conf); "
        "FP = any object label on neg frames",
        "",
    ]
    fork_phases = sorted({ph for _, ph in index if ph.startswith("fork")})
    cols = ["variant", "hit", "low", *(f"{ph[5:]} cm" for ph in fork_phases)]
    cols += ["median best conf", "FP>=conf", "FP>=low", "ms avg", "ms p95"]
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    per_frame: list[str] = []
    for v in chosen:
        res, times = run_variant(world, v, frames, device)
        if sheets:
            draw_sheet(out / f"sheet_{v.name}.jpg", frames, res)
        confs = [(b.conf if (b := best(res[n], TARGET)) else 0.0) for n, _, _ in fork_frames]

        def rate(
            fs: Sequence[tuple[str, str, np.ndarray]], thr: float, res: dict[str, list[Det]] = res
        ) -> str:
            k = sum(1 for n, _, _ in fs if (b := best(res[n], TARGET)) and b.conf >= thr)
            return f"{k}/{len(fs)}"

        def by_phase(ph: str, res: dict[str, list[Det]] = res) -> str:
            """`k/n m0.xx` — найдено ≥ conf и медиана лучшей уверенности вилки в фазе."""
            fs = [f for f in fork_frames if f[1] == ph]
            c = [(b.conf if (b := best(res[n], TARGET)) else 0.0) for n, _, _ in fs]
            return f"{rate(fs, hit_conf)} m{statistics.median(c):.2f}" if fs else "-"

        def fp(thr: float, res: dict[str, list[Det]] = res) -> str:
            k = sum(1 for n, _, _ in neg_frames if any(d.kind == "obj" and d.conf >= thr for d in res[n]))
            return f"{k}/{len(neg_frames)}"

        cells = [v.name, rate(fork_frames, hit_conf), rate(fork_frames, low_conf)]
        cells += [by_phase(ph) for ph in fork_phases]
        cells += [f"{statistics.median(confs):.2f}", fp(hit_conf), fp(low_conf)]
        cells += [f"{statistics.mean(times):.0f}", f"{np.percentile(times, 95):.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
        if v.name in ("s640", "s640_confusers"):
            per_frame += [
                "",
                f"## per frame: {v.name}",
                "",
                "| frame | class | fork conf | fork box wxh | top-3 |",
                "|---|---|---|---|---|",
            ]
            for n, _, _ in frames:
                b = best(res[n], TARGET)
                top = ", ".join(
                    f"{d.text} {d.conf:.2f} ({d.size[0]:.0f}x{d.size[1]:.0f})" for d in res[n][:3]
                )
                size = f"{b.size[0]:.0f}x{b.size[1]:.0f}" if b else "-"
                per_frame.append(
                    f"| {n} | {classify(res[n], hit_conf)} | {b.conf if b else 0:.2f} | {size} | {top} |"
                )
    report = out / "report.md"
    report.write_text("\n".join(lines + per_frame) + "\n", encoding="utf-8")
    print(f"report: {report}")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m evaluation.probe_detector")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", type=Path, default=OUT_DIR)
    c.add_argument("--webcam", type=int, default=0)
    a = sub.add_parser("analyze")
    a.add_argument("--out", type=Path, default=OUT_DIR)
    a.add_argument("--variants", nargs="*")
    a.add_argument("--device", default="mps")
    a.add_argument("--no-sheets", action="store_true")
    args = p.parse_args()
    if args.cmd == "capture":
        capture(args.out, args.webcam)
    else:
        analyze(args.out, args.variants, args.device, not args.no_sheets)


if __name__ == "__main__":
    main()
