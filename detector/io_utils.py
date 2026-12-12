"""Ввод/вывод: чтение и запись файлов, фоновые потоки для видео и сохранения."""
from __future__ import annotations

import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .config import IMG_EXT, VID_EXT


@dataclass(frozen=True)
class Item:
    path: Path
    rel: Path  # путь относительно исходной папки

    @property
    def is_video(self) -> bool:
        return self.path.suffix.lower() in VID_EXT


def collect_files(src: Path, recursive: bool) -> List[Item]:
    if src.is_file():
        return [Item(src, Path(src.name))]
    it = src.rglob("*") if recursive else src.iterdir()
    exts = IMG_EXT | VID_EXT
    return [Item(f, f.relative_to(src))
            for f in sorted(it) if f.is_file() and f.suffix.lower() in exts]


def read_image(path: Path) -> Optional[np.ndarray]:
    """Чтение, устойчивое к не-ASCII путям (кириллица в Windows)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img)
    if not ok:
        raise IOError(f"Не удалось закодировать {path}")
    buf.tofile(str(path))


class AsyncSaver:
    """Сохраняет картинки в фоне; число ожидающих задач ограничено (экономия памяти)."""

    def __init__(self, workers: int):
        self._pool = ThreadPoolExecutor(workers)
        self._pending: deque = deque()
        self._limit = workers * 4

    def submit(self, path: Path, img: np.ndarray) -> None:
        self._pending.append(self._pool.submit(write_image, path, img))
        while len(self._pending) > self._limit:
            self._pending.popleft().result()

    def close(self) -> None:
        try:
            while self._pending:
                self._pending.popleft().result()
        finally:
            self._pool.shutdown()


class FrameReader:
    """Чтение кадров в отдельном потоке, чтобы декодирование не простаивало вместе с GPU."""

    def __init__(self, source, is_cam: bool = False):
        self.is_cam = is_cam
        self.cap = cv2.VideoCapture(int(source) if is_cam else str(source))
        self.opened = self.cap.isOpened()
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.opened else 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) if self.opened else (0, 0)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.opened else 0
        # у камеры очередь короткая и старые кадры отбрасываются — минимальная задержка
        self._q: queue.Queue = queue.Queue(maxsize=2 if is_cam else 32)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "FrameReader":
        self._thread.start()
        return self

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return
            except queue.Full:
                if self.is_cam:  # камера: выбрасываем самый старый кадр
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        pass

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    break
                self._put(frame)
        finally:
            self._put(None)  # сигнал конца потока

    def __iter__(self):
        while True:
            frame = self._q.get()
            if frame is None:
                return
            yield frame

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2)
        self.cap.release()


class VideoSink:
    """Запись видео в фоновом потоке с ограниченной очередью."""

    def __init__(self, path: Path, fps: float, size):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._w.isOpened():
            raise IOError(f"Не удалось создать видеофайл {path}")
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            frame = self._q.get()
            if frame is None:
                return
            self._w.write(frame)

    def write(self, frame: np.ndarray) -> None:
        self._q.put(frame)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
        self._w.release()
