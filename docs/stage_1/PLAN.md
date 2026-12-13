# Этап 1. Камера и OpenCV — детальный план

Общий план: [../PLAN.md](../PLAN.md) §4, этап 1. Контракты: [../../src/contracts.py](../../src/contracts.py).
Ветка: `feature/stage_ONE_CAMERA`. Статус в общей таблице меняет только главный чат.

## 1. Цель и границы

**Цель.** Сменяемый источник кадров (FR-1: вебкамера / видеофайл / URL, timestamp на каждом кадре,
автопереподключение) + каркас приложения, на который этапы 2–8 навешивают свои модули.

**Входит:** `src/config.py`, `src/video_source.py`, `src/timing.py` (новый), `src/overlay.py` (начальный),
`src/main.py` (каркас), `tests/test_config.py`, `tests/test_video_source.py`.

**Не входит:** лицо/взгляд/объекты (этапы 2–6), объектный поток и `--offline` для evaluate (этап 8),
калибровка камеры (этап 9). `src/contracts.py` не меняется.

## 2. Модули

### 2.1 `src/config.py` — типизированный конфиг

- Frozen-датаклассы на каждую секцию `config.yaml`: `SourceConfig` (+ `ReconnectConfig`), `CameraConfig`,
  `RobotConfig`, `FaceConfig`, `GazeConfig` (+ `SmoothingConfig`, `EyeGainConfig`), `ObjectsConfig`
  (+ `DetectorConfig`, `TrackerConfig`, `ObjectPrompt`), `DepthConfig`, `DecisionConfig`, `OutputConfig`
  (+ `EventsConfig`), `DebugConfig`; корень — `AppConfig`.
- `load_config(path: str | Path = "config.yaml") -> AppConfig`.
- Валидация (ошибка `ConfigError` с путём ключа, напр. `source.reconnect.max_delay_s`):
  - `source.type ∈ {webcam, file, url}`; `width, height, fps > 0`; `0 < initial_delay_s ≤ max_delay_s`;
  - `0 < camera.hfov_deg < 180`; если `camera.intrinsics` задан — все поля, `fx, fy > 0`;
  - `objects.prompts`: label уникальны, проходят `target_name()` (не `robot`/`none`/`no_face`), `prompts` непусты;
  - `depth.method ∈ {size_prior, monocular, fused}`; `decision.theta_base_deg ≤ theta_max_deg`.
- Неизвестные ключи → `logging.warning`, не ошибка (следующие этапы добавляют свои ключи и расширяют
  датаклассы).
- `intrinsics_for(cfg: CameraConfig, width: int, height: int) -> CameraIntrinsics`:
  - есть калибровка и размер совпадает → как есть;
  - размер отличается → `fx, cx` масштабируются по `width/w_cal`, `fy, cy` — по `height/h_cal` + warning;
  - нет калибровки → `fx = fy = w / (2·tan(hfov/2))`, `cx = w/2`, `cy = h/2`.
  Вызывается **по фактическому размеру кадра** (камера может не дать запрошенные 1280×720).
- `resolve_source(cfg: SourceConfig, cli_value: str | None) -> SourceConfig`: `None` → как в конфиге;
  только цифры → `webcam` с этим индексом; `rtsp://`, `rtmp://`, `http://`, `https://` → `url`; иначе → `file`.

### 2.2 `src/video_source.py` — `OpenCVVideoSource`

Реализует протокол `VideoSource`. Конструктор: `OpenCVVideoSource(cfg: SourceConfig)`.

**Потоки.** Один фоновый daemon-поток захвата. Слот «последний кадр» = одна ссылка на `Frame` +
`threading.Condition`. Новый кадр перезаписывает слот (старый выбрасывается, считается в `dropped`).
`read_latest(timeout)` ждёт на условии, пока в слоте не появится кадр с `idx` больше последнего отданного,
и возвращает его; по таймауту — `None`.

```
capture thread:                                 consumer (main thread):
  open() ──fail──► backoff sleep ──► open()       frame = src.read_latest(0.05)
    │ ok                                          if frame is None: draw placeholder
    ▼                                             else: process + overlay
  read() ──fail(live)──► release ► backoff ...
    │ ok                     └─(file) EOF ► finished=True, stop
    ▼
  make Frame(ts, wall_ts, idx) ► slot (notify)
```

**Открытие.**
- webcam: `cv2.VideoCapture(index, CAP_AVFOUNDATION)` на macOS (`CAP_ANY` на прочих), выставить
  `FRAME_WIDTH/HEIGHT`, `FPS`, `BUFFERSIZE=1`.
- url: `cv2.VideoCapture(url, CAP_FFMPEG)` с `CAP_PROP_OPEN_TIMEOUT_MSEC` / `CAP_PROP_READ_TIMEOUT_MSEC`
  (если атрибуты есть в сборке OpenCV), `BUFFERSIZE=1`.
- file: проверка существования пути, `cv2.VideoCapture(path)`; fps из `CAP_PROP_FPS` (fallback 30).
- Открылся, но первый `read()` неудачен → считается неудачным открытием.

**Время** (PLAN §2):
- live: `ts = time.monotonic()`, `wall_ts = time.time()` — берутся сразу после `read()`.
- file: `t = CAP_PROP_POS_MSEC / 1000`; если `t` не конечно или не больше предыдущего — `t = idx / fps`.
  `ts = wall_ts = t`. Гарантия строгого возрастания `ts` (нужна MediaPipe VIDEO на этапе 2): при совпадении
  сдвиг на 1 мкс.
- `idx` — порядковый номер прочитанного кадра у источника, растёт монотонно и через переподключения.

**Режимы файла.**
- `realtime_file_playback: true` — поток захвата выдерживает темп медиа-времени (`sleep` до
  `start_mono + (t − t0)`); медленный потребитель пропускает кадры.
- `false` (оффлайн) — поток захвата ждёт на условии, пока потребитель заберёт текущий кадр: ни одного
  пропуска, скорость = скорость потребителя.
- Конец файла → `finished = True`, поток завершается; `read_latest` после выдачи последнего кадра сразу
  возвращает `None`. Повтор файла по кругу не делаем.

**Переподключение.**
- Неудачное открытие (любой тип, включая отсутствующий файл) или неудачный `read()` live-источника →
  `is_connected = False`, `release()`, ожидание `delay`, повтор. `delay` начинается с `initial_delay_s`,
  удваивается до `max_delay_s`, сбрасывается после первого успешного кадра.
- Ожидание прерываемо (`threading.Event.wait`), чтобы `stop()` не ждал весь backoff.
- Каждая попытка — `logging.warning` с номером попытки и задержкой; для webcam на macOS при первой неудаче —
  подсказка выдать доступ к камере терминалу / VS Code.
- Исключения в потоке захвата ловятся и логируются, поток продолжает цикл переподключения.
- Счётчики для отладки: `reconnects`, `dropped`, `frame_size` (фактический `(w, h)` или `None`).

**Остановка.** `stop()`: выставить событие, разбудить ожидающих, `join(timeout)`, `release()`;
идемпотентен. Поддержка `with OpenCVVideoSource(...) as src:`.

**`source_id`:** `webcam:0`, `file:sample.mp4`, `url:<host>` (без логина/пароля из URL).

### 2.3 `src/timing.py` — `FpsMeter` (новый файл)

`FpsMeter(window_s=1.0)`: `tick(t: float | None = None)`, свойство `fps` — число тиков в скользящем окне /
длительность окна. Нужен оверлею сейчас и этапам 7–8 (`SecondAggregator.push(..., fps)`).

### 2.4 `src/overlay.py` — начальный оверлей

- `HudInfo` (датакласс): `fps`, `connected`, `source_id`, `frame_size`, `status_text` (опционально).
- `Overlay(cfg: OutputConfig)`; `render(image | None, hud, fallback_size) -> np.ndarray`:
  1. копия кадра (или серая заглушка `fallback_size` с надписью «NO SIGNAL — RECONNECTING…»);
  2. геометрия в координатах исходного кадра — пока пусто, сюда добавляют этапы 2–7;
  3. `cv2.flip(..., 1)`, если `mirror_display`;
  4. HUD поверх уже зеркального изображения (иначе текст был бы перевёрнут): FPS, статус
     (зелёный `CONNECTED` / красный `RECONNECTING`), `source_id`, разрешение.
- Без `cv2.imshow` — только рисование; показ делает `main.py`.

### 2.5 `src/main.py` — каркас

- CLI: `--source` (индекс / путь / URL, перекрывает `source.*`), `--config` (по умолчанию `config.yaml`),
  `--no-display` (без окна — для проверок; выход по Ctrl+C или концу файла).
- Цикл главного потока: `read_latest(0.05)` → `FpsMeter.tick()` → `Overlay.render` → `cv2.imshow` →
  `cv2.waitKey(1)`. Окно перерисовывается и без новых кадров (заглушка), чтобы оставаться отзывчивым.
- Выход: `q` / `Esc`, закрытие окна (`getWindowProperty(..., WND_PROP_VISIBLE) < 1`), Ctrl+C,
  `source.finished`. В `finally`: `source.stop()`, `cv2.destroyAllWindows()`, лог итогов (кадров, средний FPS,
  переподключений, пропущено).
- `cv2.imshow` / `waitKey` — только здесь, в главном потоке. `VideoWriter` нигде в `src/` не используется.
- Структура `main()` → `run(cfg, source, display)` — этап 8 добавит потоки, не переписывая каркас.

## 3. Конфиг и зависимости

- Новые ключи — только при необходимости, с комментарием. Кандидат:
  `source.reconnect.read_timeout_s: 5.0` (таймаут open/read для url). Смысл существующих ключей не меняется.
- `requirements.txt`: хватает `numpy`, `opencv-python`, `pyyaml` (секция этапа 0–1).

## 4. Тесты

`tests/test_config.py`:
- репозиторный `config.yaml` грузится, типы полей верные;
- fallback intrinsics: 1280×720, 70° → `fx = fy ≈ 914.0`, `cx = 640`, `cy = 360`;
- масштабирование калибровки 1280×720 → 640×360 (fx, cx пополам);
- ошибки: дубль label, label `robot`, `max_delay_s < initial_delay_s`, неизвестный `source.type`;
- неизвестный ключ → warning, не ошибка;
- `resolve_source`: `"0"`, `"rtsp://…"`, `"https://…"`, `"video.mp4"`, `None`.

`tests/test_video_source.py` (синтетический mp4 из `cv2.VideoWriter` в `tmp_path` — тестовые данные, не
запись людей; номер кадра закодирован яркостью):
- оффлайн: получены все N кадров по порядку, `ts` строго растёт, затем `finished` и `read_latest → None`;
- realtime + медленный потребитель: кадров получено меньше N, `idx` растёт, `dropped > 0`;
- несуществующий файл: `is_connected = False`, без исключений; файл появляется → источник подключается
  сам и отдаёт кадры (проверка переподключения без рестарта);
- `stop()` завершает поток (в том числе во время backoff) и идемпотентен;
- `FpsMeter` на синтетических временах.

## 5. Приёмка (DoD) и как проверяется

| DoD | Проверка |
|---|---|
| `python -m src.main` — вебкамера, `--source path.mp4` — файл | ручной запуск обоих; файл завершается сам |
| На оверлее FPS и статус соединения; выход по `q`/`Esc` | ручной запуск, скриншот; зеркальное окно, текст читается |
| Недоступность источника → переподключение без рестарта | авто: тест «файл появляется позже»; вручную: `--source rtsp://127.0.0.1:9/none` → `RECONNECTING`, backoff 0.5→1→2→4→5 с в логе, без падения; вебкамера — занять другим приложением / отключить внешнюю и вернуть |
| Видео нигде не сохраняется | `grep -rn VideoWriter src` — пусто |
| Качество | `ruff check src tests evaluation` чистый, `pytest` зелёный |

## 6. Риски

- **Права macOS на камеру** — без них `VideoCapture` не открывается; обрабатывается как переподключение,
  в логе подсказка.
- **Встроенная камера MacBook** не всегда отключаема «на ходу» — переподключение вебкамеры проверяем через
  занятие другим приложением или внешнюю USB-камеру; автотестом — через файл.
- **Фактическое разрешение/FPS** могут отличаться от запрошенных — intrinsics по фактическому кадру,
  разрешение видно на HUD.
- **Зависание `read()` на RTSP** — таймауты OpenCV; даже без них зависает только поток захвата, главный
  поток продолжает рисовать заглушку.
- **`CAP_PROP_POS_MSEC`** у некоторых кодеков даёт 0 / неточные значения — fallback `idx / fps`.

## 7. Сдача

`docs/stage_1/REPORT.md` по шаблону PLAN.md §5 (с цифрами FPS, фактическим разрешением, результатами
проверки переподключения) — тот же текст в конце чата для переноса в главный чат.
