# Этап 5. Object Detection & Tracking — план реализации

Ветка `feature/stage_FIVE_OBJECTS` (уже создана; в рабочем дереве — правка docs/PLAN.md главным чатом, её не трогаем).
По образцу прошлых этапов этот план копируется в `docs/stage_5/PLAN.md`, итог — `docs/stage_5/REPORT.md`
(шаблон отчёта из PLAN.md §5).

## Context

Нужен второй конвейер из архитектуры PLAN.md §1. Он находит объекты открытого словаря из `config.yaml`
(YOLO-World) и даёт им стабильные ID (ByteTrack). Выход — `TrackedObject` без 3D (3D добавит этап 6).
Подсказки главного чата требуют пять вещей. Детектор работает в своём потоке и не тормозит лицо (не более −20% FPS).
Фильтр лица стоит между детектором и трекером. Параметры трекера заданы в секундах, при 5 Гц ID держится ≥10 с.
Подписи на оверлее рисуются после зеркалирования. Веса лежат в `models/`, импорты ленивые, тесты идут без
`ultralytics`, на mps при сбое — откат на cpu, версии зафиксированы.

Факты из кода: `OpenCVVideoSource.read_latest()` отдаёт кадр **одному** потребителю, значит кадры в объектный
поток передаёт главный цикл (вместе с bbox лица этого же кадра). `scipy`/`supervision`/`ultralytics` в .venv нет.
Модели качаются по образцу `face_landmarks.ensure_model`. Все ключи конфига обязательны (PLAN §5 п.6).

## Ключевое решение: свой ByteTrack (numpy) вместо `supervision`

Алгоритм тот же: две стадии сопоставления, high/low score, буфер потерянных треков. Почему свой:
- тесты трекера идут без внешних пакетов, `supervision` не нужен как зависимость;
- параметры прямо в секундах по `Frame.ts`, а не в кадрах с пересчётом. Это работает и тогда, когда
  фактическая частота ниже `rate_hz`;
- сопоставление не зависит от класса, label трека выбирается голосованием по score. Открытый словарь
  мигает между «toy» и «ball», и при сопоставлении по классу ID менялся бы.
Сопоставление жадное по IoU (объектов единицы, Венгерский алгоритм и scipy не нужны). Расхождение с
текстом PLAN («supervision или model.track») описать в отчёте.

## Файлы

### `src/object_detector.py` (новый)
- `build_vocabulary(prompts, background) -> (class_texts: list[str], class_labels: list[str | None])`:
  чистая функция. Синонимы-промпты → один label, фоновые промпты → `None`.
- `to_detections(xyxy, cls, conf, class_labels, min_conf) -> list[Detection]`: чистая функция на numpy.
  Отбрасывает фоновые классы и всё ниже `min_conf`, ограничивает бокс кадром.
- `resolve_device(requested, *, mps_ok, cuda_ok) -> str`: чистая функция. `auto` → cuda > mps > cpu.
- `YoloWorldDetector(cfg: ObjectsConfig)` реализует `ObjectDetector`:
  - `ultralytics` импортируется только в `__init__`. Перед импортом выключить телеметрию
    (`settings.update({"sync": False})`). `torch.set_num_threads(cfg.detector.threads)`, если threads > 0.
  - `YOLO(cfg.detector.model)`, путь `models/yolov8s-worldv2.pt`. Ultralytics сам скачивает известный
    asset по указанному пути; проверить, что файл попадает в `models/`, а не в корень.
  - `set_classes(class_texts)` вызывается **один раз**. Затем прогрев: `predict` на чёрном кадре
    `imgsz×imgsz`. Если на mps прогрев или `predict` бросает исключение → `log.warning`, переход на cpu,
    повтор прогрева.
  - `detect(frame)`: `model.predict(frame.image, conf=min(conf, tracker.low_conf), imgsz, device,
    agnostic_nms=cfg.detector.agnostic_nms, verbose=False, save=False)` → `to_detections`. С
    `agnostic_nms` фоновый «person/hand» выигрывает NMS у ложного «toy» на том же месте, затем
    отбрасывается.
  - Где ultralytics хранит CLIP-энкодер для `set_classes` (обычно `~/.cache/clip`, плюс он может сам ставить
    пакет `clip` через pip во время работы): проверить при установке. Пакет закрепить в requirements.txt,
    чтобы он не ставился в рантайме. Веса энкодера по возможности класть в `models/`, иначе описать в отчёте.

### `src/object_tracker.py` (новый)
- `filter_face_overlap(dets, face_bbox, iou_thr) -> list[Detection]`: чистая функция, шаг между детектором
  и трекером. `face_bbox=None` → без изменений. `bbox_iou(a, b)` здесь же (или в `geometry.py`).
- `ByteTracker(cfg: TrackerConfig, high_conf: float)` реализует `ObjectTracker.update(detections, frame)`:
  1. high = score ≥ `high_conf` (= `detector.conf`), low = `low_conf` ≤ score < high;
  2. активные + потерянные треки ↔ high по IoU ≥ `match_iou`, жадно;
  3. оставшиеся треки ↔ low (порог IoU тот же);
  4. несопоставленные high → новые треки (tentative). Трек подтверждается после `min_hits` попаданий,
     ID выдаётся при подтверждении, чтобы шум не съедал номера;
  5. трек удаляется, если `frame.ts − last_seen_ts > lost_buffer_s`.
  - Выход: подтверждённые треки, которые обновлены в этом кадре или потеряны не дольше `hold_s` (с
    последним боксом). `TrackedObject.ts/frame_idx` — кадр последнего попадания детектора (для
    `stale_after_s`), `score` — последний.
  - Label трека — argmax накопленного score по label (EMA), смена label не меняет ID.
  - Бокс трека — последний сопоставленный (сглаживание не нужно, есть `hold`).
  - Счётчики для итогового лога: создано треков, максимальное время жизни трека в секундах.

### `src/object_pipeline.py` (новый, поток объектов; этап 8 его переиспользует)
- `ObjectPipeline(detector, tracker, cfg)`: `start()`, `stop()` (join с таймаутом, как в `video_source`),
  `submit(frame, face_bbox)` (O(1): перезаписывает слот «последний кадр» под `Condition`, ничего не
  ждёт), `latest() -> ObjectsSnapshot | None` (под `Lock`), `stats` (Гц по `FpsMeter`, мс детектора avg/p95,
  число ошибок).
- Цикл потока: ждать новый кадр → выдержать период `1/rate_hz` от начала прошлого запуска → взять
  последний кадр → `detect` → `filter_face_overlap` → `tracker.update` → опубликовать
  `ObjectsSnapshot(frame.idx, frame.ts, tuple(objs))`. Исключение детектора: `log.exception`, пауза, поток
  не падает.
- `run_once(frame, face_bbox)` — тот же шаг синхронно (для `--offline` этапа 8 и тестов).

### `src/config.py` + `config.yaml` (новые ключи, все обязательные, с комментариями)
```yaml
objects:
  detector:
    model: models/yolov8s-worldv2.pt   # путь изменён (веса в models/), смысл тот же
    conf: 0.25                 # порог «high» ByteTrack: создаёт треки
    imgsz: 640
    rate_hz: 5
    device: auto
    agnostic_nms: true         # новый: один класс на область — фон перебивает ложный «toy»
    background_prompts: ["person", "hand"]   # новый: детектор видит, наружу не отдаёт
    threads: 4                 # новый: torch.set_num_threads; 0 = по умолчанию torch
  tracker:
    type: bytetrack            # choices: ("bytetrack",)
    low_conf: 0.1              # новый: вторая стадия ByteTrack
    match_iou: 0.3
    lost_buffer_s: 2.0         # потерянный трек живёт столько секунд (не кадров)
    min_hits: 2
    hold_s: 0.6                # потерянный трек ещё отдаётся с последним боксом
```
Валидация: `low_conf ≤ conf`; один и тот же текст промпта у двух label или в фоне → `ConfigError`.
Датаклассы `DetectorConfig`, `TrackerConfig` расширить, `_parse_objects` дополнить.

### `src/overlay.py`
- `render(..., objects: Sequence[TrackedObject] = (), objects_stale: bool = False)`.
- `_draw_scene`: прямоугольники боксов в незеркальных координатах. Цвет по label (стабильный хеш), серый,
  если снапшот устарел.
- После зеркалирования, до HUD: `_draw_object_labels(canvas, objects, mirrored)` — текст `BALL #3 0.62` у
  левого верхнего угла. При зеркале x бокса = `w − 1 − x2` (чистая функция `mirror_box_x`, с тестом).

### `src/main.py`
- Флаг `--no-objects` (для замера DoD «FPS лица −≤20%»). По умолчанию объекты включены. Если детектор не
  создаётся (нет ultralytics или ошибка модели), `log.error` и выход 2, как у лица.
- В цикле сразу после `face_detector.process(frame)`: `pipeline.submit(frame, face.bbox_px if face else None)`.
  Для оверлея `snap = pipeline.latest()`, устаревший, если `frame.ts − snap.ts > stale_after_s`.
- HUD-строка: `OBJ 5.0 Hz det 120 ms  n=2  age 0.15 s  dev mps`. Строка в статус-лог `--no-display`.
- Итоговый лог при выходе: Гц объектов avg, мс детектора avg/p95, создано треков, самый долгий трек, с
  (для DoD «ID ≥10 с»). FPS лица avg уже печатается.
- `pipeline.stop()` в `finally` до `source.stop()`.

### `requirements.txt`
Секция «этап 5»: `ultralytics==<ставится сейчас>` (тянет torch/torchvision, их версии тоже закрепить),
CLIP-пакет, который требует YOLO-World. `supervision` не нужен, закомментированную строку убрать.
Ставить в `.venv` (Python 3.11, numpy 2.x). Проверить, что `mediapipe` и `opencv` не понижаются;
ultralytics тянет `opencv-python`, а здесь стоят и `-python`, и `-contrib`, следить за конфликтом.

## Тесты (без ultralytics/torch)
- `tests/test_object_detector.py`: синонимы → один label, фон → None, порядок классов. `to_detections`:
  фон отброшен, порог conf, обрезка по кадру. `resolve_device`. Модуль импортируется без ultralytics.
- `tests/test_object_tracker.py`: IoU; `filter_face_overlap`. Неподвижный объект при 5 Гц 12 с с
  пропуском ~30% детекций и шумом бокса → один ID. Пропуск > `lost_buffer_s` → новый ID. Два объекта
  не меняются ID. Детекция low score продлевает трек, но не создаёт новый. Label мигает toy/ball → ID и
  итоговый label стабильны. `ts/frame_idx` — кадра детекции. `hold_s` отдаёт потерянный трек.
- `tests/test_object_pipeline.py`: фейковый детектор со `sleep(0.15)`. `submit` с частотой 30 Гц
  занимает < 1 мс. Снапшоты публикуются не чаще `rate_hz`. Исключение детектора не убивает поток.
  `stop()` завершает поток. `run_once` синхронен.
- `tests/test_config.py`: новые ключи, дубликаты промптов, `low_conf > conf` → ошибка.
- `tests/test_overlay.py` (или в существующем): `mirror_box_x`.

## Проверка (DoD)
1. `ruff check . && ruff format --check . && pytest` — зелёные.
2. Скачивание: первый запуск кладёт `yolov8s-worldv2.pt` в `models/`, `git status` чистый.
3. Гц: `python -m src.main` 60 с с мячом и игрушкой → в итоге объекты ≥5 Гц. Отдельно `device: cpu` → ≥5 Гц.
4. FPS лица: 60 с `--no-objects` против 60 с с объектами, сравнить avg FPS и `face process` мс. Падение
   ≤20%. Если больше: уменьшить `threads` или `imgsz` и записать в отчёт.
5. ID: неподвижный мяч ≥10 с → в итоге «longest track ≥10 s», ID на оверлее не меняется. Скриншот
   оверлея: боксы, label, ID читаются (не перевёрнуты).
6. Лицо и рука: держать игрушку у лица, смотреть, нет ли ложного «toy» на лице или руке.
7. Новый объект: добавить в `config.yaml` `{label: cup, prompts: ["cup", "mug"], typical_size_m: 0.10}` →
   CUP появляется без правок кода.
8. Отчёт `docs/stage_5/REPORT.md` и ответ в чате по шаблону PLAN §5. В нём отклонения: свой ByteTrack,
   новый файл `object_pipeline.py`, новые ключи конфига, путь модели, где лежит CLIP.
