## Отчёт: этап 6 — Depth Estimation

Отчёт составлен главным чатом по итогам ревью: чат этапа отчёт не оставил. Ветка `feature/stage_SIX_DEPTH`.

### Сделано

- `src/depth_estimator.py` (новый): `MonoDepthEstimator` реализует протокол `DepthEstimator`.
  - **Size prior:** `Z = typical_size_m / max(w/fx, h/fy)` — это сразу Z центра предмета. Бокс у края кадра
    считается обрезанным, σ такой оценки ×2.
  - **Monocular:** Depth Anything V2 Small (`DepthAnythingModel`, transformers). Своя предобработка на cv2,
    короткая сторона входа `depth.input_size` = 364. Модель отдаёт обратную глубину `d ≈ a/Z + b`.
  - **Масштаб и сдвиг** подгоняются по якорям того же кадра: лицо (Z точки E, d — медиана карты вокруг
    проекции E) и объекты с необрезанным боксом (их size prior). Отбор согласных якорей — по парам, как
    RANSAC. Для каждого объекта фит leave-one-out, без его собственного якоря. Один якорь → `b = 0`, σ ×2.
  - **Поверхность → центр:** `Z_c = Z_s / (1 − ang/2 · cos φ)`.
  - **Fused:** среднее в ln Z с весами 1/σ²; расхождение больше `max_disagreement` → size prior.
  - **Сглаживание:** One Euro по ln Z отдельно на каждый `track_id`. Треки в `hold_s` не пересчитываются.
  - Модель запускается раз в `every_n_steps` шагов; монокулярная Z трека годна `mono_keep_s`.
  - Сбой mps → cpu с warning. Ошибка модели → size prior.
- `src/object_pipeline.py`: `ObjectsInput` (кадр, бокс лица, intrinsics, поза того же кадра); глубина
  считается в `run_once` после трекера; статистика `depth_ms`.
- `src/main.py`:
  - `objects.submit` перенесён после позы головы;
  - HUD: строка `DEPTH` (время, a, b, число якорей, d и Z лица) и `s/m` по трекам; в списке объектов —
    Z и источник;
  - итог при выходе: `depth: ...` и `depth track ...` (медианы Z, size prior, monocular, источники).
- `src/overlay.py`: подпись `BALL #3 0.62 0.84m`.
- `src/object_detector.py`: `resolve_device(..., key=)` переиспользуется для `depth.device`.
- `config.yaml`: секция `depth` (`cache_dir: models/hf`, `input_size`, σ оценок, `max_disagreement`,
  сглаживание по треку и др.). Новые объекты: `mug`, `apple`, `spoon`, `bottle` (0.32 м).
- `requirements.txt`: `transformers==5.27.1`.
- `evaluation/probe_detector.py`: диагностика детектора (почему не находится вилка в руке) — доработка
  этапа 5. Кадры пишет в `recordings/fork_probe/` (в .gitignore).
- Тесты: `tests/test_depth_estimator.py` (фит с `b ≠ 0`, выбросы, fused, hold, every_n, ошибки модели,
  сглаживание), дополнены `test_object_pipeline.py` и `test_config.py`.

### Ревью (главный чат)

- `pytest`: 240 passed, в том числе с заблокированными torch/ultralytics/transformers; `ruff` чистый.
- Модель на mps: **55 мс** на кадр 1280×720 (avg, p95 57 мс). Шаг детектор + глубина ~110–120 мс из 200 мс
  при 5 Гц.
- Исправлено: `test_new_object_only_via_config` добавлял `bottle`, который теперь есть в `config.yaml` →
  тест берёт отсутствующий label `umbrella`.
- Контракты не менялись.
- **Известная слабость** (записана в PLAN, этап 6): при двух якорях (лицо + один объект) сдвиг `b` решается
  точно из одной оценки size prior. На синтетике (`d = 1/Z + 0.8`) ошибка якоря ±20% даёт для объекта на
  1.2 м от 0.68 до 2.47 м или None. Грубые промахи ловит `max_disagreement`, умеренные (~−20%) проходят.

### Приёмка

Пользователь проверил вживую и подтвердил: «всё работает». **Числа рулетки (0.5 / 1.0 / 1.5 м) и значения
`a`, `b` не записаны** — пункт DoD «±25%» подтверждён только устно. Повторить замер на этапе 9 (evaluate)
вместе с калибровкой камеры; по нему решить вопрос обусловленности `b`.
