## Отчёт: этап 5 — Object Detection & Tracking

Детальный план: [PLAN.md](PLAN.md). Ветка `feature/stage_FIVE_OBJECTS`.

### Сделано

- `src/object_detector.py` — `YoloWorldDetector` (ultralytics YOLO-World `yolov8s-worldv2`). Классы задаются
  через `set_classes` один раз при старте. Синонимы-промпты сводятся к одному label. Фоновые промпты
  (`person`, `hand`) детектор видит и с `agnostic_nms` побеждает ими ложный «toy» на человеке, но наружу их
  не отдаёт. `device: auto` → cuda > mps > cpu; если прогрев или вызов на mps/cuda падает — откат на cpu с
  warning. Чистые функции `build_vocabulary`, `to_detections`, `resolve_device` работают без ultralytics.
- `src/object_tracker.py` — свой ByteTrack на numpy (`ByteTracker`) и `filter_face_overlap` (шаг между
  детектором и трекером). Параметры в секундах по `Frame.ts`. Сопоставление не зависит от класса, label трека
  выбирается голосованием (EMA score). ID выдаётся после `min_hits` попаданий. Потерянный трек хранится
  `lost_buffer_s` и отдаётся с последним боксом ещё `hold_s`. `TrackedObject.ts/frame_idx` — кадр последнего
  попадания детектора.
- `src/object_pipeline.py` — `ObjectPipeline`, поток `objects`. `submit(frame, face_bbox)` за O(1) кладёт
  кадр в слот, поток берёт самый свежий кадр по сетке `1/rate_hz`, `latest()` отдаёт последний
  `ObjectsSnapshot`. `run_once` — тот же шаг синхронно (для `--offline` этапа 8). Ошибка детектора не роняет
  поток.
- `src/main.py` — кадр и бокс лица передаются в поток сразу после MediaPipe. В HUD строки
  `OBJ … Hz det … ms dev … n= age` и список `label#id`. Флаг `--no-objects`. Итоговая строка `objects:` (Гц,
  мс детектора avg/p95, создано треков, самый долгий трек).
- `src/overlay.py` — боксы рисуются в сцене (незеркальные координаты, цвет по label, серые при устаревшем
  снапшоте), подписи `BALL #3 0.62` — после зеркалирования через `mirror_box` (x → w − 1 − x).
- Тесты: `test_object_detector.py`, `test_object_tracker.py`, `test_object_pipeline.py`, `test_overlay.py`,
  дополнен `test_config.py`. Все идут без ultralytics/torch (проверено с заблокированным импортом).

### Как запустить

```bash
pip install -r requirements.txt      # ultralytics, torch, clip (закреплены)
python -m src.main                   # лицо + объекты; первый запуск качает ~25 МБ YOLO + ~354 МБ CLIP в models/
python -m src.main --no-objects      # без детектора (база для сравнения FPS лица)
```

### DoD

- [x] ≥5 Гц на CPU ноутбука (Apple M4, вебкамера 1280×720, 30 с): `device: cpu` — **5.0 Гц**, детектор
      63 мс avg / 66 мс p95. На `mps` — **5.0 Гц**, 42 мс avg / 47 мс p95. Мощности хватает на ~15–25 Гц,
      частоту ограничивает `rate_hz`.
- [~] FPS лица падает ≤20%: без лица в кадре 29.3 FPS (`--no-objects`) против 29.2 FPS с объектами (mps),
      время `face process` 4.3 против 4.0 мс. Это потолок камеры 30 FPS. **Нужен прогон с человеком в
      кадре** (MediaPipe с лицом тяжелее, поток объектов делит с ним CPU): `--no-objects` и с объектами по
      60 с, сравнить `avg fps` и `face process`.
- [~] ID неподвижного объекта ≥10 с: тест трекера (12 с, 5 Гц, 30% пропусков, шум бокса, часть low-score
      детекций → один ID). Сквозной прогон YOLO-World + трекер на `bus.jpg` с шумом сенсора, 60 кадров по
      5 Гц: один трек `bus#1` 11.8 с, люди (фон `person`) наружу не вышли. **Нужна живая проверка с
      мячом/игрушкой** и скриншот оверлея (подписи не перевёрнуты).
- [x] Новый объект только через `config.yaml`: label `bus` в копии конфига сразу детектировался и
      трекался, `test_new_object_only_via_config`. Живую проверку с `cup` стоит сделать вместе с пунктом выше.
- [x] `ruff check .`, `ruff format --check .`, `pytest` (208 passed) — чисто. `git status` после
      скачивания моделей чистый (всё в `models/`).

### Отклонения от плана/контрактов

- `src/contracts.py` не менялся.
- **Свой ByteTrack вместо `supervision`.** Тесты идут без внешних пакетов, параметры заданы в секундах,
  сопоставление не зависит от класса. `supervision` в зависимостях нет.
- **Новый файл `src/object_pipeline.py`** (поток объектов). В структуре PLAN §3 его нет. Этап 8 его
  переиспользует.
- **Конфиг.** `objects.detector.model` теперь `models/yolov8s-worldv2.pt` (раньше корень). Новые ключи
  `detector.agnostic_nms`, `background_prompts`, `threads`; `tracker.low_conf`, `match_iou`,
  `lost_buffer_s`, `min_hits`, `hold_s`. Новая валидация: `tracker.type ∈ {bytetrack}`,
  `low_conf ≤ conf`, `hold_s ≤ lost_buffer_s`, один текст промпта не может принадлежать двум label/фону.
- **Настройки ultralytics.** До импорта выставляется `YOLO_CONFIG_DIR=models/`. Файл настроек
  (`models/Ultralytics/settings.json`) и `weights_dir` (CLIP `models/clip/ViT-B-32.pt`) — внутри проекта,
  глобальный профиль пользователя не трогается. Телеметрия выключена (`sync: False`).
- **Зависимости.** `ultralytics==8.4.255`, `torch==2.16.0`, `torchvision==0.29.2`, `clip` закреплён
  git-коммитом. Без него ultralytics ставит пакет через pip во время работы. В секции этапа 6 строка
  `# torch` теперь лишняя: torch уже закреплён в этапе 5.
- `objects.detector.conf` — порог «high» ByteTrack. Модель вызывается с `min(conf, tracker.low_conf)`,
  детекции ниже `conf` только продлевают треки.

### Открытые вопросы и риски

- Живые пункты DoD (FPS лица с человеком в кадре, ID реального мяча ≥10 с, скриншот подписей, ложный «toy»
  на лице/руке, `cup`) не проверены: при прогонах перед камерой никого не было.
- `threads: 4` выбран без замера с лицом. Если FPS лица просядет больше 20% на `device: cpu` — уменьшить
  `threads` или `imgsz`. На mps нагрузка на CPU меньше.
- Фон `hand` + `agnostic_nms` может подавить настоящий объект в руке, если «hand» уверенней. Проверить живьём
  с мячом в руке; при необходимости убрать `hand` из `background_prompts`.
- Первый запуск качает ~380 МБ (CLIP — основная часть) и до ~2.5 мин висит на `set_classes`. Дальше старт
  ~2 с.
- Лицензия ultralytics — AGPL-3.0 (как в PLAN §6).
- Оффлайн-режим (`realtime_file_playback: false`): объекты пока асинхронны, детерминизм — этап 8 через
  `ObjectPipeline.run_once`.

---

### Приёмка (главный чат)

Ревью: `pytest` 208 passed (в том числе с заблокированными ultralytics/torch/clip), `ruff` чистый; прогон на
файле с детектором — 5.1 Гц, детектор 45 мс avg / 60 мс p95, ошибок нет. Пользователь проверил вживую
(FPS лица, стабильность ID, подписи, ложные срабатывания, новый объект через конфиг) и подтвердил: «всё
работает». Числа живого прогона не записаны; база без объектов: 29.4 FPS, лицо 6.5 мс — сравнить на этапе 8.
Важно для запуска: из `.venv` (в conda `base` нет ultralytics → `ModuleNotFoundError`, выход с кодом 2).
