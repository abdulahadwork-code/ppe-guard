"""Video sources with background capture and automatic reconnection.

For live sources (webcam / RTSP / HTTP) a reader thread keeps only the newest
frame, so slow inference never builds up latency. Files are read sequentially
so no frames are skipped when analysing a recording.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def parse_source(source: str | int) -> str | int:
    s = str(source).strip()
    return int(s) if s.isdigit() else s


def is_live(source: str | int) -> bool:
    src = parse_source(source)
    if isinstance(src, int):
        return True
    return src.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://"))


class VideoSource:
    def __init__(self, source: str | int, reconnect_delay: float = 3.0, max_reconnects: int | None = None):
        self.source = parse_source(source)
        self.live = is_live(source)
        self.reconnect_delay = reconnect_delay
        self.max_reconnects = max_reconnects
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._read_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        self.connected = False
        self.fps = 0.0
        self.frame_count = 0

    def _open(self) -> bool:
        if not self.live and not Path(str(self.source)).exists():
            self.error = f"File not found: {self.source}"
            return False
        cap = cv2.VideoCapture(self.source)
        if isinstance(self.source, str) and self.source.lower().startswith("rtsp"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            self.error = f"Cannot open source {self.source!r}"
            return False
        self._cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.connected, self.error = True, None
        return True

    def start(self) -> "VideoSource":
        if not self._open():
            raise ConnectionError(self.error)
        if self.live:
            self._thread = threading.Thread(target=self._reader, name=f"capture-{self.source}", daemon=True)
            self._thread.start()
        return self

    def _reader(self) -> None:
        attempts = 0
        while not self._stop.is_set():
            assert self._cap is not None
            ok, frame = self._cap.read()
            if ok:
                attempts = 0
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                continue
            self.connected = False
            log.warning("Lost stream %s; reconnecting in %.1fs", self.source, self.reconnect_delay)
            self._cap.release()
            while not self._stop.is_set():
                attempts += 1
                if self.max_reconnects is not None and attempts > self.max_reconnects:
                    self.error = f"Gave up reconnecting to {self.source!r}"
                    self._stop.set()
                    return
                time.sleep(self.reconnect_delay)
                if self._open():
                    log.info("Reconnected to %s", self.source)
                    break

    def read(self, timeout: float = 5.0) -> np.ndarray | None:
        """Next frame, or None at end of file / timeout / stop."""
        if not self.live:
            if self._cap is None:
                return None
            ok, frame = self._cap.read()
            return frame if ok else None
        deadline = time.monotonic() + timeout
        while not self._stop.is_set() and time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None and self._frame_id != self._read_id:
                    self._read_id = self._frame_id
                    return self._frame.copy()
            time.sleep(0.005)
        return None

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
        self.connected = False

    def __enter__(self) -> "VideoSource":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.release()
