# Этап 2. MediaPipe Face Landmarks — детальный план

Общий план: [../PLAN.md](../PLAN.md) §4, этап 2. Контракты: [../../src/contracts.py](../../src/contracts.py).
Статус в общей таблице меняет только главный чат.

## 1. Цель и границы

**Цель.** Лицо, глаза, радужки, моргание (FR-2): `FaceLandmarkDetector.process(frame) -> FaceLandmarks | None`.
Это вход для этапов 3 (поза головы, точка E) и 4 (вектор взгляда G).

**Входит:** `src/face_landmarks.py` (новый), `tests/test_face_landmarks.py` (новый); встраивание в
`src/main.py` (`run()`) и отрисовка в `src/overlay.py` (`Overlay._draw_scene`); новые ключи `face.*` в
`config.yaml` и `src/config.py`; `mediapipe` в `requirements.txt`.

**Не входит:** 3D, поза головы, PnP, метрическая глубина (этап 3); направление взгляда (этап 4);
вынос лица в отдельный поток (этап 8 — лицо и так работает в главном потоке). `src/contracts.py` не меняется.

## 2. Модуль `src/face_landmarks.py`

### 2.1 `MediaPipeFaceDetector(cfg: FaceConfig)` — реализует протокол `FaceLandmarkDetector`

- Tasks API: `mediapipe.tasks.python.vision.FaceLandmarker`, `running_mode=VIDEO`,
  `num_faces=face.max_faces`, `output_face_blendshapes=True`, `output_facial_transformation_matrixes=False`
  (матрица рассчитана на виртуальную камеру MediaPipe, этапу 3 не нужна), пороги
  `min_face_detection_confidence / min_face_presence_confidence / min_tracking_confidence` из конфига.
  Устаревший `mp.solutions.face_mesh` не используется.
- Модель `face_landmarker.task` по пути `face.model_path`. Если файла нет и `face.model_url` непуст —
  скачивается один раз (во временный файл рядом, затем `os.replace`; запись в лог). Если `model_url` пуст —
  `FileNotFoundError` с понятным сообщением; `main` пишет ошибку и выходит с кодом 2.
- `process(frame)`:
  1. BGR → RGB (`cv2.cvtColor`), `mp.Image(ImageFormat.SRGB, data=rgb)`;
  2. `ts_ms = max(int(frame.ts * 1000), last_ts_ms + 1)` — VIDEO-режим требует строго возрастающих
     timestamps (одинаковый `ts` или сброс времени файла не роняют детектор);
  3. `detect_for_video(img, ts_ms)`; нет лиц → `None`;
  4. точки всех лиц → пиксели; выбор ближнего лица; blendshapes ближнего лица → моргание;
  5. `FaceLandmarks(frame_idx=frame.idx, ts=frame.ts, landmarks_px, bbox_px, blink_left, blink_right,
     is_blink, blendshapes)`.
- `close()` и контекстный менеджер (`with`).

### 2.2 Чистые функции (тестируются без модели)

| Функция | Что делает |
|---|---|
| `landmarks_to_px(norm, w, h)` | `(N,3)` нормированные → `float32 (N,3)`: `x·w`, `y·h`, `z·w` (z в масштабе x, как в контракте). |
| `bbox_from_landmarks(px, w, h)` | `(x1, y1, x2, y2)` по min/max точек, обрезка по кадру. |
| `face_size_px(px)` | Диагональ bbox точек лица — мера близости. |
| `select_nearest(faces_px)` | Индекс лица с наибольшим `face_size_px`. Диагональ bbox устойчивее к повороту головы, чем межзрачковое расстояние (оно сжимается при повороте). |
| `blink_state(blendshapes, thr)` | `(left, right, is_blink)`; `is_blink = (left + right)/2 > thr`. Среднее, а не `max`: подмигивание одним глазом и прищур при взгляде вниз реже дают ложное «моргание». Нет ключа → 0. |
| `next_ts_ms(ts, last)` | `max(int(ts·1000), last + 1)`. |

### 2.3 Константы топологии модели (не конфиг)

Сверены с `FaceLandmarksConnections` в mediapipe 1.4.0:

- `RIGHT_EYE` = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246}
- `LEFT_EYE` = {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466}
- `RIGHT_IRIS` = 468 (центр), 469–472 (контур); `LEFT_IRIS` = 473 (центр), 474–477.
- «Left/right» — глаза **человека**: на незеркальном кадре левый глаз человека справа (`x(473) > x(468)`).
  Проверяется вживую.

### 2.4 Дальние лица: поиск и ведение во фрагменте кадра (`RoiSelector`) — добавлено по ходу этапа

**Проблема (замер).** Внутренний детектор лиц FaceLandmarker (BlazeFace short-range) сжимает весь кадр до
128×128. На 1280×720 при HFOV 70° лицо не находится уже с ~1.1 м (ширина лица < ~130 px): 0 из 150 кадров
на 1.16–1.72 м. Однажды найденное лицо при этом ведётся и дальше, так что слабое место — первичная детекция.
ТЗ требует дистанцию 0.5–1.5 м.

**Решение.** В MediaPipe подаётся фрагмент кадра; точки переводятся обратно в координаты кадра
(`landmarks_to_px(..., offset)`, z — в масштабе ширины фрагмента). Логика `RoiSelector` (чистая, тестируется
без модели):
- поиск (лица нет): фрагменты `W/zoom × H/zoom` с перекрытием ≥50% (`search_rois`) и полный кадр через один:
  `roi1, full, roi2, full, …`. Фрагменты — от центра кадра, после потери лица — сначала тот, где оно велось,
  затем по удалённости от его последнего положения;
- ведение: фрагмент стабилен (трекеру MediaPipe нужен неизменный вход), перецентрируется, когда лицо ближе
  `edge_margin` к краю; лицо больше `max_face_fraction` фрагмента → полный кадр; на полном кадре лицо ведётся
  без изменений;
- «нет ли человека ближе»: пока лицо ведётся во фрагменте, раз в `full_check_s` второй экземпляр
  FaceLandmarker (режим IMAGE, не сбивает трекер) смотрит полный кадр; лицо крупнее ведомого в
  `nearer_face_ratio` раз → фрагмент переносится на него (`focus`).

Новые ключи `face.roi.*`: `search_zoom` (2.0; 1.0 — выключить), `edge_margin` (0.1), `max_face_fraction`
(0.5), `full_check_s` (1.0), `nearer_face_ratio` (1.25). Контракт `FaceLandmarks` не меняется.

## 3. Изменения в других модулях

- **`config.yaml` + `src/config.py` (`FaceConfig`, `FaceRoiConfig`, `_parse_face`)** — новые обязательные
  ключи с комментариями: `model_url` (строка, может быть пустой), `min_detection_confidence`,
  `min_presence_confidence`, `min_tracking_confidence` (0..1, в YAML 0.5), секция `roi` (§2.4).
  Смысл существующих ключей не меняется.
- **`src/main.py`:** детектор создаётся в `main()` после конфига, закрывается в `finally`.
  В `run()` на месте комментария «Этапы 2–8» — `face = face_detector.process(frame)` с замером
  `perf_counter`. `RunStats` копит `face_found` и времена `process`; при выходе лог
  `face: found X/Y frames, process avg/p95 ms (≈N FPS)` — это замер DoD «≥15 FPS только лица».
  HUD: строка `FACE ok` / `NO FACE`, время `process`, текущий фрагмент `roi WxH+x+y`, `blink L/R` и флаг `BLINK`.
  В `--no-display` статус-лог раз в 5 с дополнен долей кадров с лицом и временем `process`.
- **`src/overlay.py`:** `render(..., face=None)` → `_draw_scene(canvas, face)`; порядок
  «сцена → зеркало → HUD» не меняется. Рисуются: тонкий bbox лица, точки контуров век
  (зелёные, при моргании красные), окружности радужек по 4 точкам контура и их центры (жёлтые).
- **`requirements.txt`:** `mediapipe` в секции «этап 2–4».

## 4. Тесты — `tests/test_face_landmarks.py`

Без модели: `landmarks_to_px` (масштаб, dtype, форма), `bbox_from_landmarks` (обрезка по кадру),
`select_nearest` (большее лицо побеждает), `blink_state` (порог, среднее, отсутствующие ключи),
`next_ts_ms` (одинаковые и убывающие `ts`), константы индексов (сверка с `FaceLandmarksConnections`),
`search_rois` (покрытие кадра, порядок от центра), `RoiSelector` (чередование при поиске, стабильность,
перецентрирование, возврат на полный кадр, поиск от последнего положения, `focus`, смена размера кадра).

С моделью (`skipif`, если файла модели нет): чёрный кадр и шум → `None` без исключений; несколько кадров
подряд с одинаковым `ts` не роняют VIDEO-режим; `with`/`close()`.

## 5. Проверка по DoD

1. `ruff check . && ruff format --check . && pytest`.
2. `python -m src.main --no-display` на вебкамере 1280×720 → итоговый лог: доля кадров с лицом,
   `process` avg/p95 мс и FPS лицевого конвейера (цель ≥15).
3. `python -m src.main` — точки век и радужек на месте, при моргании `BLINK` и красные веки.
4. Нет лица → `NO FACE`, без исключений.
5. Два лица: кадр с лицом и его уменьшенная копия, склеенные в памяти (на диск не пишутся) → выбрано
   большее. Вживую с двумя людьми — проверка для пользователя.
6. Дистанция: кадр, уменьшенный внутри чёрного холста 1280×720 (имитация удаления), на одном и том же
   буфере из 150 кадров в памяти — с ROI и без.
