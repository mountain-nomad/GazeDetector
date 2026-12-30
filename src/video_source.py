"""Источник кадров (этап 1, FR-1): вебкамера, видеофайл или URL — один класс `OpenCVVideoSource`.

Фоновый поток захвата читает `cv2.VideoCapture` и кладёт кадр в слот «последний кадр»; старый
непрочитанный кадр выбрасывается (`dropped`). `read_latest()` отдаёт только ещё не отданный кадр.

Время (docs/PLAN.md §2):
- live (webcam/url): `ts = time.monotonic()`, `wall_ts = time.time()`;
- файл: `ts = wall_ts` = медиа-время кадра (сек от начала файла).
`ts` строго возрастает (нужно MediaPipe в режиме VIDEO).

Файл: `realtime_file_playback=True` — темп медиа-времени, медленный потребитель пропускает кадры;
`False` — оффлайн, поток захвата ждёт потребителя, кадры не теряются. Конец файла → `finished`.

Сбой открытия или чтения → `is_connected=False`, `release()`, повтор с экспоненциальным backoff
(`source.reconnect`); исключения наружу не выходят. `VideoCapture` открывается и освобождается только в
потоке захвата.

Сторож (этап 8, только live): `cap.read()` на зависшей вебкамере/потоке может блокировать поток захвата
навсегда. Поток `watchdog[...]` следит за временем последнего кадра; нет кадров дольше
`source.reconnect.read_timeout_s` → `is_connected=False`, `stalls += 1` и источник переоткрывается в
**новом** потоке захвата (следующее поколение). Зависший поток брошен (daemon): когда `read()` вернётся,
он увидит чужое поколение, сам освободит свой `VideoCapture` (в своём потоке — `release()` AVFoundation из
чужого потока на macOS может зависнуть) и выйдет, не трогая общее состояние.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from pathlib import Path
from types import TracebackType
from urllib.parse import urlsplit

import cv2
import numpy as np
from numpy.typing import NDArray

from src.config import SourceConfig
from src.contracts import Frame

log = logging.getLogger(__name__)

_MIN_TS_STEP = 1e-6
"""Минимальный шаг ts, если источник отдал одинаковое/меньшее время."""
_DEFAULT_FILE_FPS = 30.0
_JOIN_TIMEOUT_S = 3.0


def make_source_id(cfg: SourceConfig) -> str:
    """'webcam:0', 'file:sample.mp4', 'url:host:port/path' (без логина/пароля)."""
    if cfg.type == "webcam":
        return f"webcam:{cfg.webcam_index}"
    if cfg.type == "file":
        return f"file:{Path(cfg.file_path).name}"
    parts = urlsplit(cfg.url)
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    return f"url:{host}{port}{parts.path}"


class OpenCVVideoSource:
    """Реализация протокола `VideoSource` на `cv2.VideoCapture`."""

    def __init__(self, cfg: SourceConfig) -> None:
        self._cfg = cfg
        self._source_id = make_source_id(cfg)
        self._cond = threading.Condition()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        """Текущий поток захвата (последнего поколения)."""
        self._watchdog: threading.Thread | None = None

        # Состояние, разделяемое с потребителем и сторожем (под self._cond).
        self._slot: Frame | None = None
        self._eof = False
        self._connected = False
        self._gen = 0
        """Поколение потока захвата: общее состояние меняет только поток текущего поколения."""
        self._last_frame_mono: float | None = None
        """monotonic-время последнего кадра (или подключения) текущего поколения — для сторожа."""

        # Счётчики (пишет только поток захвата).
        self.frames_read = 0
        """Всего прочитано кадров у источника."""
        self.dropped = 0
        """Кадров, перезаписанных в слоте до того, как их забрал потребитель."""
        self.reconnects = 0
        """Сколько раз соединение восстановлено после потери."""
        self.failed_attempts = 0
        """Неудачных попыток открыть источник."""
        self.stalls = 0
        """Сколько раз сторож счёл live-источник зависшим (нет кадров дольше read_timeout_s)."""
        self.frame_size: tuple[int, int] | None = None
        """Фактический (width, height) последнего кадра."""

        self._idx = 0
        self._last_ts = -math.inf
        self._permission_hint_shown = False

    # ------------------------------------------------------------------ протокол VideoSource

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def finished(self) -> bool:
        """Файл дочитан до конца и последний кадр уже отдан потребителю. У live-источника всегда False."""
        with self._cond:
            return self._eof and self._slot is None

    def start(self) -> None:
        if self._thread is not None:
            if self._stop_evt.is_set():
                raise RuntimeError("OpenCVVideoSource cannot be restarted after stop()")
            return
        with self._cond:
            thread = self._new_capture_locked(reconnected=False)
        if thread is not None:
            thread.start()
        if self._cfg.type != "file":  # файл не зависает, а оффлайн-режим законно ждёт потребителя
            self._watchdog = threading.Thread(
                target=self._watch, name=f"watchdog[{self._source_id}]", daemon=True
            )
            self._watchdog.start()

    def read_latest(self, timeout: float | None = None) -> Frame | None:
        """Новый (ещё не отданный) кадр; None по таймауту, после конца файла или после stop()."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._slot is not None or self._eof or self._stop_evt.is_set(), timeout
            )
            frame = self._slot
            if frame is not None:
                self._slot = None
                self._cond.notify_all()  # разбудить поток захвата в оффлайн-режиме
            return frame

    def stop(self) -> None:
        """Остановить поток захвата и освободить камеру/файл. Можно вызывать повторно."""
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
            threads = (self._thread, self._watchdog)  # брошенные (зависшие) потоки не ждём: они daemon
        for thread in threads:
            if thread is not None and thread is not threading.current_thread():
                thread.join(_JOIN_TIMEOUT_S)
                if thread.is_alive():
                    log.warning(
                        "%s: thread %s did not stop in %.1fs", self._source_id, thread.name, _JOIN_TIMEOUT_S
                    )

    def __enter__(self) -> OpenCVVideoSource:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # ------------------------------------------------------------------ сторож (этап 8)

    def _new_capture_locked(self, *, reconnected: bool) -> threading.Thread | None:
        """Под `_cond`: следующее поколение и его поток захвата (запустить после выхода из-под блокировки)."""
        if self._stop_evt.is_set():
            return None
        self._gen += 1
        self._last_frame_mono = None
        thread = threading.Thread(
            target=self._run,
            args=(self._gen, reconnected),
            name=f"capture[{self._source_id}]#{self._gen}",
            daemon=True,
        )
        self._thread = thread
        return thread

    def _watch(self) -> None:
        timeout = self._cfg.reconnect.read_timeout_s
        period = min(0.25, timeout / 4.0)
        while not self._stop_evt.wait(period):
            with self._cond:
                last = self._last_frame_mono
                silent = time.monotonic() - last if last is not None else 0.0
                if not (self._connected and silent > timeout):
                    continue
                self._connected = False
                thread = self._new_capture_locked(reconnected=True)
            self.stalls += 1
            log.warning(
                "%s: no frames for %.1fs, capture is hung: reopening in a new thread (stall %d)",
                self._source_id,
                silent,
                self.stalls,
            )
            if thread is not None:
                thread.start()

    # ------------------------------------------------------------------ поток захвата

    def _current(self, gen: int) -> bool:
        """Поток поколения `gen` ещё актуален (не брошен сторожем и не остановлен)."""
        return gen == self._gen and not self._stop_evt.is_set()

    def _run(self, gen: int, ever_connected: bool) -> None:
        rc = self._cfg.reconnect
        delay = rc.initial_delay_s
        while self._current(gen):
            got_frames = False
            cap: cv2.VideoCapture | None = None
            try:
                cap = self._open()
                if cap is not None:
                    got_frames = self._read_loop(cap, gen, reconnected=ever_connected)
            except Exception:  # поток захвата не должен падать
                log.exception("%s: unexpected error in capture thread", self._source_id)
            finally:
                if cap is not None:
                    cap.release()
                self._set_connected(gen, False)

            if self._stop_evt.is_set():
                break
            if gen != self._gen:
                log.info("%s: abandoned capture thread #%d exited", self._source_id, gen)
                break
            if got_frames:
                ever_connected = True
                delay = rc.initial_delay_s
                if self._cfg.type == "file":
                    self._mark_eof()
                    log.info("%s: end of file after %d frames", self._source_id, self.frames_read)
                    break
                log.warning("%s: stream lost, reconnecting in %.1fs", self._source_id, delay)
            else:
                self.failed_attempts += 1
                log.warning(
                    "%s: cannot open source (attempt %d), retry in %.1fs",
                    self._source_id,
                    self.failed_attempts,
                    delay,
                )
                self._maybe_permission_hint()
            if self._stop_evt.wait(delay):
                break
            if not got_frames:
                delay = min(delay * 2.0, rc.max_delay_s)
        with self._cond:
            self._cond.notify_all()

    def _open(self) -> cv2.VideoCapture | None:
        cfg = self._cfg
        if cfg.type == "file":
            if not Path(cfg.file_path).is_file():
                log.debug("%s: file %s does not exist", self._source_id, cfg.file_path)
                return None
            cap = cv2.VideoCapture(cfg.file_path)
        elif cfg.type == "webcam":
            backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
            cap = cv2.VideoCapture(cfg.webcam_index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
                cap.set(cv2.CAP_PROP_FPS, cfg.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            timeout_ms = int(cfg.reconnect.read_timeout_s * 1000)
            params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms]
            try:
                cap = cv2.VideoCapture(cfg.url, cv2.CAP_FFMPEG, params)
            except cv2.error:
                cap = cv2.VideoCapture(cfg.url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _read_loop(self, cap: cv2.VideoCapture, gen: int, *, reconnected: bool) -> bool:
        """Читать кадры до сбоя/конца файла/stop/смены поколения. True, если прочитан хоть один кадр."""
        is_file = self._cfg.type == "file"
        realtime = is_file and self._cfg.realtime_file_playback
        file_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
        if not (math.isfinite(file_fps) and file_fps > 0):
            file_fps = _DEFAULT_FILE_FPS
        file_frame_no = 0
        play_start: float | None = None  # monotonic-время, соответствующее медиа-времени 0
        got = False

        while self._current(gen):
            ok, image = cap.read()
            if not ok or image is None:
                return got
            now_mono, now_wall = time.monotonic(), time.time()

            t: float  # время кадра до приведения к строго возрастающему (под блокировкой в _publish)
            wall_ts: float | None  # None → wall_ts = ts (файл)
            if is_file:
                pos_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                t = pos_s if math.isfinite(pos_s) and pos_s > self._last_ts else file_frame_no / file_fps
                wall_ts = None
                file_frame_no += 1
            else:
                t, wall_ts = now_mono, now_wall

            if not got:
                got = True
                h, w = image.shape[:2]
                if not self._set_connected(gen, True):
                    return got
                if reconnected:
                    self.reconnects += 1
                log.info("%s: connected, frame %dx%d", self._source_id, w, h)

            if realtime:
                if play_start is None:
                    play_start = now_mono - t
                if self._stop_evt.wait(max(0.0, play_start + t - time.monotonic())):
                    return got

            if not self._publish(gen, image, t, wall_ts):
                return got
        return got

    def _make_frame(self, image: NDArray[np.uint8], ts: float, wall_ts: float) -> Frame:
        h, w = image.shape[:2]
        self.frame_size = (w, h)
        frame = Frame(image=image, ts=ts, wall_ts=wall_ts, idx=self._idx, source_id=self._source_id)
        self._idx += 1
        self.frames_read += 1
        return frame

    def _monotonic_ts(self, t: float) -> float:
        t = max(t, self._last_ts + _MIN_TS_STEP)
        self._last_ts = t
        return t

    def _publish(self, gen: int, image: NDArray[np.uint8], t: float, wall_ts: float | None) -> bool:
        """Положить кадр в слот, если поколение `gen` текущее. False — поток брошен или остановлен.

        Кадр (idx, строго возрастающий ts) создаётся под блокировкой: брошенный поток, вернувшийся из
        `read()` одновременно со сменой поколения, не испортит счётчики.
        """
        offline = self._cfg.type == "file" and not self._cfg.realtime_file_playback
        with self._cond:
            if offline:
                self._cond.wait_for(lambda: self._slot is None or not self._current(gen))
            if not self._current(gen):
                return False
            ts = self._monotonic_ts(t)
            frame = self._make_frame(image, ts, ts if wall_ts is None else wall_ts)
            if self._slot is not None:
                self.dropped += 1
            self._slot = frame
            self._last_frame_mono = time.monotonic()
            self._cond.notify_all()
            return True

    def _set_connected(self, gen: int, value: bool) -> bool:
        """Статус соединения меняет только текущее поколение; False — поколение уже не текущее."""
        with self._cond:
            if gen != self._gen:
                return False
            self._connected = value
            if value:
                self._last_frame_mono = time.monotonic()  # отсчёт сторожа — от подключения
            return True

    def _mark_eof(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def _maybe_permission_hint(self) -> None:
        if self._cfg.type == "webcam" and sys.platform == "darwin" and not self._permission_hint_shown:
            self._permission_hint_shown = True
            log.warning(
                "macOS: if the camera never opens, allow camera access for your terminal / VS Code in "
                "System Settings → Privacy & Security → Camera"
            )
