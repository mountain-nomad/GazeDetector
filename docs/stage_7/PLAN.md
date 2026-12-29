# Этап 7. Decision Engine — план реализации

Ветка `feature/stage_SEVEN_DECISION` от свежего `main` (PR #7 этапа 6 уже смержен; локальный `main` отстаёт —
сначала `git checkout main && git pull`). По образцу прошлых этапов этот план копируется в
`docs/stage_7/PLAN.md`, итог — `docs/stage_7/REPORT.md` (шаблон отчёта из PLAN.md §5).

## Context

Этапы 1–6 дают на каждый кадр взгляд `GazeObs (E, G)` и последний `ObjectsSnapshot` с 3D-центрами объектов.
Не хватает самого ответа ТЗ (FR-6, FR-8). Нужно выбирать цель в каждом кадре (ROBOT / объект / NONE / NO_FACE),
раз в секунду выдавать цель большинства, писать лог по секундам и отправлять событие при смене цели.
Контракты уже зафиксированы в `src/contracts.py`: `FrameDecision`, `SecondResult`, `TargetChangeEvent` и
протоколы `DecisionEngine`, `SecondAggregator`, `EventSink`. **Контракты не меняются, новых ключей конфига и
новых зависимостей нет.**

Решения пользователя (этот чат):
1. Секунда, где лицо есть, но все кадры — моргания (голосов нет) → **держать цель прошлой секунды**,
   `confidence = 0`. Если прошлой секунды нет или она была NO_FACE → NONE. Так ложные моргания при взгляде
   вниз не дают ложных событий BALL→NONE→BALL.
2. **Минимально встроить в `main.py`.** Добавляются решение на каждый кадр, окно, CSV-лог, строка в
   консоли раз в секунду, строки в HUD и итог при выходе. Векторы C/V на оверлее и подсветка цели — этап 8.

## 1. `src/decision_engine.py` (новый, без OpenCV-окон и картинок)

Переиспользуется `src.geometry.angle_between_deg` и `src.contracts.target_name`.

- `theta_threshold_deg(radius_m, dist_m, base_deg, max_deg) = min(base + deg(atan2(r, d)), max)` — формула
  из PLAN §1.
- `object_key(obj) -> "BALL#3"` — ключ для `FrameDecision.thetas_deg`. Ключ робота — `"ROBOT"`.
- `snapshot_is_fresh(snap, frame_ts, stale_after_s)`: `frame_ts − snap.ts <= stale_after_s`. Свежесть
  считается по `snapshot.ts` (итог этапа 5), а не по `TrackedObject.ts`: объекты в `hold_s` годны.
- `TargetDebug` (key, name, track_id, T, dist_m, theta_deg, thr_deg, hit) и `DecisionDebug` (targets,
  objects_fresh, snapshot_age_s, n_without_3d) — через `engine.last_debug`, как в прошлых модулях. Нужны для
  HUD сейчас и для векторов V на оверлее на этапе 8.
- `GazeDecisionEngine(robot: RobotConfig, decision: DecisionConfig, stale_after_s: float)` реализует
  `DecisionEngine.decide(frame, gaze, objects) -> FrameDecision`:
  - `gaze is None` → `state="no_face"`, `target=NO_FACE`, без θ.
  - Цели: робот (`T = robot.offset_m`, `r = robot.radius_m`) и объекты **свежего** снапшота, у которых
    заполнены `center_3d` и `radius_m` (остальные пропускаются, их число — в debug).
  - Для каждой цели: `V = T − E`, при `|V| ≈ 0` цель пропускается; `θ = angle(G, V)`;
    `thr = theta_threshold_deg(r, |V|, ...)`; цель засчитана, если `θ < thr`. Из засчитанных побеждает
    минимальный θ, иначе NONE. В `thetas_deg` — θ всех целей.
  - `state = "blink"`, если `gaze.is_blink`, иначе `"face"`. Цель на кадре с морганием всё равно
    считается по удержанному G (этап 4 держит G при моргании), чтобы HUD не мигал. Голосовать такой кадр
    не будет.
  - `gaze.confidence == 0` без моргания (глаза слишком малы → G по позе головы) голосует как обычный кадр.
    Порог по confidence — возможная настройка этапа 9, в отчёт.
  - `FrameDecision.ts / wall_ts / frame_idx` берутся из `frame`.
- `MajorityWindowAggregator(decision: DecisionConfig)` реализует `SecondAggregator`:
  - Окно: `k = floor(wall_ts / window_s)`, `second = floor(k · window_s)`. Решение с другим `k` (в том числе
    скачок назад) закрывает текущее окно, `push` возвращает результат и открывает новое. Пустые окна
    (кадров не было, например при обрыве источника) строк не дают. `flush()` закрывает текущее окно,
    если в нём есть кадры, иначе возвращает None.
  - Закрытие окна (n кадров, `n_nf` без лица):
    1. Если `n_nf / n >= no_face_ratio` → NO_FACE, `confidence = n_nf / n`, θ = None.
    2. Иначе голосуют кадры `state == "face"`. Голосов нет (одни моргания) → правило удержания (решение 1).
    3. Иначе побеждает цель большинства **по имени** (`BALL`; два мяча с разными ID дают общие голоса).
       Ничья → цель прошлой секунды, если она среди равных; иначе меньшая медиана θ (у NONE это +∞);
       иначе по имени. `confidence` — доля голосов победителя, `theta_deg` — медиана θ победителя по
       кадрам, где он выиграл (для NONE — None).
  - `fps` — среднее значений, переданных в `push` за окно; `n_frames = n`.

## 2. `src/events.py` (новый)

- `format_time(second, relative)`: для live — местное `YYYY-MM-DD HH:MM:SS`, для файла — `HH:MM:SS` от
  начала файла.
- `CsvLogSink(path, *, relative_time)` (FR-8). Создаёт каталог, открывает файл на дозапись, заголовок
  пишется, если файл пуст:
  `time,second,target,theta_deg,confidence,fps,n_frames`. Колонки из PLAN — первые; `second` — ключ окна для
  сверки с разметкой `recordings/*.labels.csv` на этапе 9; `n_frames` — для отладки. `flush` после каждой
  строки, чтобы лог переживал падение. θ пишется пустым, если его нет. `close()`.
- `ConsoleSink(relative_time)`: на каждую секунду строка в лог, как в PLAN §1:
  `19:30:01  ROBOT  θ 4.2  conf 0.83  fps 29.8  n 30`.
- `CallbackSink(on_second=None, on_change=None)` — функции в роли `EventSink`. Это точка расширения
  («callback; позже WebSocket/MQTT»). При `output.events.callback: true` `main.py` подключает его с
  `on_change`, который пишет `EVENT 19:30:03 ROBOT -> BALL (θ 5.1, conf 0.70)`.
- `EventDispatcher(sinks)`:
  - `publish(result) -> TargetChangeEvent | None`: `on_second` всем стокам; если цель отличается от
    прошлой опубликованной, создаёт `TargetChangeEvent` и вызывает `on_change` всем.
  - **Первая секунда события не даёт** (сменять нечего).
  - Исключение в стоке не роняет главный цикл и другие стоки: первое пишется с traceback, следующие
    только считаются.
  - Счётчики: `n_seconds`, `n_changes`, `target_counts` — для итога при выходе.
  - `close()` закрывает стоки, у которых есть `close`.

## 3. `src/main.py` (мелкая правка, этап 8 доделает)

- `main()`: стоки `[CsvLogSink(cfg.output.log_path, relative_time=src_cfg.type == "file"), ConsoleSink(...)]`
  + `CallbackSink(on_change=_log_change_event)` при `cfg.output.events.callback`. `EventDispatcher`
  передаётся в `run(..., events=...)`.
- `run()`: создаёт `GazeDecisionEngine(cfg.robot, cfg.decision, cfg.objects.stale_after_s)` и
  `MajorityWindowAggregator(cfg.decision)`. `snap = objects.latest()` выносится из блока `if display`.
  После взгляда на каждом кадре:
  `decision = engine.decide(frame, gaze, snap)` → `aggregator.push(decision, fps_meter.fps(now))` →
  при результате `events.publish(result)`, а результат запоминается как `last_result`. В `finally`:
  `aggregator.flush()` → `publish`, затем `events.close()`. Последняя неполная секунда тоже попадает в
  лог, её видно по `n_frames`.
  - Лицо есть, но поза не нашлась → `gaze is None` → кадр NO_FACE (PnP отказывает редко); в отчёт.
- HUD и строка статуса `--no-display`: `_decision_lines(decision, engine.last_debug, last_result)`:
  - `TARGET BALL#3  θ 5.2/12.1` (+ `BLINK`) — решение кадра, θ/порог;
  - `θ: ROBOT 14.2/13.7  BALL#3 5.2/12.1*` — все цели, `*` у засчитанных; без свежего снапшота — `objs stale`;
  - `SECOND 19:30:01 ROBOT conf 0.83 θ 4.2` — последний секундный результат.
- Итог при выходе: `decision: N s — ROBOT a, BALL b, NONE c, NO_FACE d; changes m; log <path>`.
- Docstring `main.py`: добавить этап 7.

## 4. `config.yaml` — только комментарии

Ключи и их смысл не меняются. Уточнить комментарии:
- `output.log_path`: дозапись, заголовок у нового файла, колонки;
- `output.events.callback`: что именно делает;
- `decision`: секунда из одних морганий удерживает прошлую цель.

## 5. Тесты

`tests/test_decision.py` — синтетические векторы, без mediapipe и torch. Конфиг — `load_config(REPO_CONFIG)`,
как в других тестах. Сцена: `E = (0, 0, 0.8)`, робот в начале координат, объекты перед человеком. Пункты DoD:
- взгляд на робота → ROBOT (θ ≈ 0); на объект → BALL с `track_id`; мимо всего → NONE (θ None, `thetas_deg`
  со всеми ключами `ROBOT`, `BALL#3`);
- два засчитанных кандидата → побеждает меньший θ;
- порог растёт с размером: при одном и том же угле маленький радиус не засчитан, большой засчитан;
  ограничение `theta_max`;
- только моргания: окно из одних blink → удержание цели прошлой секунды с `confidence 0`; без прошлой → NONE;
  после NO_FACE → NONE;
- пустое окно: `flush()` без кадров → None; разрыв в несколько секунд строк не даёт;
- NO_FACE: доля `≥ no_face_ratio` (граница включительно) → NO_FACE, ниже → большинство среди лиц;
- протухшие объекты: снапшот старше `stale_after_s` игнорируется (взгляд на мяч → NONE), свежий учитывается;
  объекты без `center_3d` пропускаются;
- событие только при смене: последовательность ROBOT, ROBOT, BALL, BALL, NONE через `EventDispatcher` с
  записывающим стоком даёт 2 события с верными `previous/current`, первая секунда — без события.

Плюс: большинство, `confidence`, медиана θ, ничья; окно по `wall_ts`, а не по `ts`; `second = floor`;
`fps` — среднее.

`tests/test_events.py`:
- CSV: заголовок один раз при дозаписи, формат строк, пустой θ;
- `format_time` для live и для файла;
- сток с исключением не мешает остальным;
- `CallbackSink`.

## 6. Проверка

1. `ruff check . && ruff format --check . && pytest` — весь набор зелёный (на этапе 6 было 240 тестов +
   новые).
2. Вживую `python -m src.main`: взгляд в камеру → строки `ROBOT` в консоли; на мяч → `BALL`; в сторону →
   `NONE`; уйти из кадра → `NO_FACE`. Строки `EVENT ...` появляются только при смене цели.
   `logs/gaze_log.csv` — одна строка в секунду. HUD показывает θ/порог по целям.
3. Файл: `python -m src.main --source <video> --no-display` → время в логе `HH:MM:SS` от начала файла,
   в конце — итог `decision: ...`.
4. Отчёт `docs/stage_7/REPORT.md` по шаблону §5. В него входят отклонения: колонки CSV `second` и `n_frames`
   сверх PLAN, правило удержания при морганиях, кадр без позы = NO_FACE, первая секунда без события.
   Коммит и PR — только по просьбе пользователя.

## Файлы

Новые: `src/decision_engine.py`, `src/events.py`, `tests/test_decision.py`, `tests/test_events.py`,
`docs/stage_7/PLAN.md`, `docs/stage_7/REPORT.md`.
Правки: `src/main.py` (встраивание), `config.yaml` (только комментарии).
Не трогаем: `src/contracts.py`, `src/config.py`, `docs/PLAN.md` (статусы — главный чат).
