# Этап 3. 3D-геометрия и Head Pose — детальный план

Общий план: [../PLAN.md](../PLAN.md) §4, этап 3. Контракты: [../../src/contracts.py](../../src/contracts.py).
Ветка: `feature/stage_THREE_HEAD_POSE` (от `feature/stage_TWO_FACE_LANDMARKS`). Статус в общей таблице
меняет только главный чат.

## 1. Цель и границы

**Цель.** Поза головы и метрическая точка `E` (FR-2):
`HeadPoseEstimator.estimate(face, cam) -> HeadPose | None`. Это вход для взгляда (этап 4: `G = R·eye_dir`,
начало луча в `E`), глубины объектов (этап 6: `face_anchor` — метрическая Z лица) и решения (этап 7).

**Входит:** `src/face_topology.py` (новый, первым делом), `src/geometry.py`, `src/head_pose.py`,
`src/filters.py` (новый: One Euro), `tests/test_geometry.py`, `tests/test_head_pose.py`,
`tests/test_face_topology.py`; встраивание в `src/main.py` и `src/overlay.py`; новая секция `head_pose`
в `config.yaml` и `src/config.py`.

**Не входит:** направление взгляда по радужке (этап 4), калибровка камеры (этап 9), потоки (этап 8).
`src/contracts.py` не меняется. Новых зависимостей нет (numpy, opencv уже есть).

## 2. Системы координат

- Камера — как в OpenCV: X вправо, Y вниз, Z вперёд (к человеку), метры.
- Голова — система канонической модели лица MediaPipe (`canonical_face_model`), переведённая в метры:
  X — в сторону левого глаза человека (на незеркальном кадре вправо), Y — вверх, Z — из лица вперёд.
  Примеры точек: кончик носа 1 = (0, −0.0113, 0.0748); внешние уголки глаз 33/263 = (∓0.0445, 0.0266, 0.0317).
- `HeadPose.R` — поворот голова → камера, `t` — начало системы головы в камере.
  Человек смотрит в камеру ⇔ `R ≈ diag(1, −1, −1)`, `forward = R·(0, 0, 1) ≈ (0, 0, −1) ≈ −E/|E|`.

## 3. Модули

### 3.1 `src/face_topology.py` — топология модели без mediapipe

- Перенос из `face_landmarks.py`: `N_LANDMARKS`, `RIGHT_EYE`, `LEFT_EYE`, `RIGHT_IRIS(_CENTER)`,
  `LEFT_IRIS(_CENTER)` (left/right — глаза человека).
- Новое: `RIGHT_EYE_CORNERS = (33, 133)`, `LEFT_EYE_CORNERS = (263, 362)` (внешний, внутренний); `PNP_LANDMARKS` — 31 жёсткая точка
  (лоб, брови, переносица, нос, уголки глаз, скулы, виски; **без** губ, подбородка и век — они двигаются);
  `CANONICAL_POINTS_M` — их координаты в метрах. Источник чисел — `geometry_pipeline_metadata_landmarks.binarypb`
  из `models/face_landmarker.task` (вершины в см); тест сверяет константы с бандлом.
- `EYE_CENTER_HEAD_M` — точка между глазами в системе головы (середина середин уголков глаз).
- `face_landmarks.py` и `overlay.py` импортируют отсюда. Тогда `geometry.py`, `head_pose.py`,
  `gaze_estimator.py` и их тесты не тянут MediaPipe (проверяется тестом в подпроцессе).

### 3.2 `src/geometry.py` — чистая математика (numpy + cv2, без окон)

| Функция | Что делает |
|---|---|
| `normalize(v)` | Единичный вектор; нулевой → `ValueError`. |
| `angle_between_deg(a, b)` | Угол между векторами, косинус клипуется в [−1, 1]. |
| `project(P, cam)` | 3D (N,3) или (3,) → пиксели (пинхол, без дисторсии). |
| `backproject(u, v, Z, cam)` | Пиксель + глубина Z → 3D-точка. Обратна `project`. |
| `undistort_px(pts, cam)` | Пиксели с дисторсией → идеальный пинхол (`cv2.undistortPoints(P=K)`); без дисторсии — как есть. |
| `solve_pnp(model, image, cam, init)` | `(R, t, rms_px)` или `None`. Холодный старт — `SOLVEPNP_SQPNP`, далее `SOLVEPNP_ITERATIVE` с приближением прошлого кадра. Точки уже без дисторсии. |
| `euler_to_rotation`, `rotation_to_euler_deg` | ZYX: `R = Rz(roll)·Ry(yaw)·Rx(pitch)`, градусы. |
| `head_angles_deg(R)` | yaw/pitch/roll головы относительно «смотрит в камеру» (для HUD). |

### 3.3 `src/head_pose.py` — `PnPHeadPoseEstimator(face_cfg, hp_cfg)`

`estimate(face, cam)`:
1. Точки `PNP_LANDMARKS` и радужек → `undistort_px`.
2. `solve_pnp` по `CANONICAL_POINTS_M`. Нет решения, точка за камерой или
   `rms / face_size_px > head_pose.max_reproj_rel` → `None`. Приближение — поза прошлого кадра, если
   с него прошло меньше `head_pose.reset_after_s`.
3. Три оценки глубины точки глаз (чистые функции):
   - **iris**: у каждого глаза диаметр = max двух диаметров контура (сжатие от ракурса уменьшает только
     один), глаза с `d_px < min_iris_px` не берутся; `Z = fx·face.iris_diameter_m / mean(d_px)`;
   - **ipd**: `Z = face.ipd_m·hypot(fx·(dx − a·dz), fy·(dy − b·dz)) / ipd_px`, где `d = R[:, 0]` — ось
     «правый глаз → левый» в камере, `(a, b)` — луч на середину между радужками. Учитывает поворот головы
     и перспективу вне оси камеры (без члена `a·dz` при yaw 25° и X/Z = 0.17 ошибка ≈ 8% — найдено на
     синтетике по ходу этапа);
   - **pnp**: Z точки `R·EYE_CENTER_HEAD_M + t` (масштаб — средняя каноническая голова).
4. `fuse_depths`: взвешенное среднее `ln Z`, вес `1/σ²`,
   `σ² = depth_rel_sigma[src]² + (landmark_noise_px / size_px)²` (для pnp — только первый член; `size_px`
   — диаметр радужки или IPD в px). `depth_method` ≠ `fused` → только этот источник; если он недоступен —
   откат на fused. `depth_source` — фактический источник: `iris` / `ipd` / `pnp` / `fused`.
5. Сглаживание: One Euro по `ln Z` (`head_pose.smoothing`), сброс после паузы > `reset_after_s`.
6. `E = backproject(середина центров радужек, Z)`; `t = t_pnp·Z/Z_pnp` (решение PnP масштабируется,
   проекция модели при этом не меняется); `forward = normalize(R·(0,0,1))`.
7. Частные оценки (iris/ipd/pnp, rms) — в `last_debug` для HUD и логов (вне контракта).

### 3.4 `src/filters.py` — `OneEuroFilter`

Классический One Euro (Casiez et al., 2012) для скаляра или numpy-вектора: `min_cutoff` (Гц), `beta`,
`d_cutoff = 1 Гц`; `reset()`. Этап 4 переиспользует его для `G` (`gaze.smoothing`).

## 4. Конфиг — новая секция `head_pose`

```yaml
head_pose:
  depth_method: fused       # iris | ipd | pnp | fused
  landmark_noise_px: 0.7
  depth_rel_sigma: {iris: 0.05, ipd: 0.07, pnp: 0.12}
  min_iris_px: 4.0
  max_reproj_rel: 0.05
  reset_after_s: 0.5
  smoothing: {min_cutoff: 1.0, beta: 1.0}
```
Датаклассы `HeadPoseConfig`, `DepthSigmaConfig`, `HeadPoseSmoothingConfig` в `src/config.py`, поле
`AppConfig.head_pose`. Используются и существующие `face.iris_diameter_m`, `face.ipd_m` (смысл не меняется).

## 5. Встраивание

- `src/main.py`: estimator создаётся в `main()`; в `run()` после лица — `pose = head_pose.estimate(face, cam)`
  с замером времени. `RunStats`: `pose_found`, время позы. HUD: `Z`, источник и частные оценки, yaw/pitch/roll
  головы, угол `forward` / `−E` («face→cam»). Статус-лог `--no-display` и итог — то же.
- `src/overlay.py`: импорт топологии из `face_topology`; `render(..., pose=None, cam=None)` рисует точку E и
  оси головы (проекция `E + 0.1 м · ось`). Порядок «сцена → зеркало → HUD» сохраняется.

## 6. Тесты

- `tests/test_geometry.py`: `angle_between_deg`, `normalize`, `project ↔ backproject`, Эйлер туда-обратно,
  `undistort_px` без дисторсии; **синтетический PnP**: модель + известные R, t → проекция (+шум 0.5 px) →
  `solve_pnp`, сетка yaw ±45°, pitch ±30°, roll ±20°, Z 0.4–1.6 м → ошибка поворота < 2°.
- `tests/test_head_pose.py`: синтетические `FaceLandmarks` (проекция модели + радужки диаметром 11.7 мм) →
  Z ±3%, `depth_source`, «смотрит в камеру» → angle(forward, −E) < 1°; `fuse_depths`; режимы
  `depth_method`; мусорные точки → `None`; сглаживание и сброс; One Euro.
- `tests/test_face_topology.py`: индексы против `FaceLandmarksConnections` (перенос из тестов этапа 2),
  `CANONICAL_POINTS_M` против бандла модели (skipif нет модели), импорт `src.head_pose` / `src.geometry`
  не загружает mediapipe (подпроцесс).
- `tests/test_config.py`: валидация новой секции.

## 7. Проверка по DoD

1. `ruff check . && ruff format --check . && pytest`.
2. `python -m src.main --no-display` (вебкамера 1280×720): FPS лица+позы, время позы.
3. Имитация дистанции (кадры в памяти, уменьшение внутри холста 1280×720, как на этапе 2): Z должна
   расти пропорционально коэффициенту уменьшения; согласие источников.
4. Вживую (пользователь, рулетка): Z на 0.5 / 1.0 / 1.5 м ±15%; взгляд в камеру → `face→cam` < 10°.
