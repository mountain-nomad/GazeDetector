# CLAUDE.md — Gazer

Real-time gaze target detection for the Moxie robot: once per second report whether the person in front of
the camera looks at ROBOT, at a detected object (BALL, TOY, …), at NONE, or NO_FACE.

> `/Users/nurbek/Desktop/CLAUDE.md` describes a different project (histogram benchmark) — ignore it here.

## Start here

1. [docs/PLAN.md](docs/PLAN.md) — the plan: method, architecture, conventions, stages with Definition of Done,
   rules for agents. **Read your stage's section before writing code.**
2. [src/contracts.py](src/contracts.py) — shared dataclasses and protocols between modules. Do not change silently.
3. [config.yaml](config.yaml) — the single config file; nothing (object classes, thresholds, paths) is hard-coded.
4. [Moxie_Gaze_Tracking_TT.pdf](Moxie_Gaze_Tracking_TT.pdf) — the original technical task.

## Workflow

The "main" chat assigns and accepts stages; each stage is implemented in a separate chat and ends with the
report template from PLAN.md §5. Only the main chat changes stage statuses in PLAN.md.

## Conventions (short version — details in PLAN.md §2)

- OpenCV camera frame (X right, Y down, Z forward), robot camera at origin. Meters, degrees.
- Process the non-mirrored frame; mirror only for display.
- Python 3.11, typed code, run from repo root: `python -m src.main`, imports `from src.contracts import ...`.
- Frames stay in memory; no video saved unless `debug.enabled` and `debug.save_video`.
- `cv2.imshow` only from the main thread (macOS).

## Commands

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.main                       # webcam (once stage 1 is done)
python -m src.main --source video.mp4    # file
ruff check . && ruff format --check .
pytest
```
