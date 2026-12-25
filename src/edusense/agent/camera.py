"""Always-fresh webcam frames.

Webcams deliver frames at their own rate (often 30 fps) into a small driver
queue. The agent only analyses a few frames per second, so a plain
`VideoCapture.read()` returns the oldest queued frame, which lags real time.
`CAP_PROP_BUFFERSIZE` would shrink that queue, but several backends (including
macOS AVFoundation) ignore it. Instead, a background thread reads continuously
and keeps only the newest frame.
"""

from __future__ import annotations

import threading
import time
from typing import Protocol

import numpy as np


class Capture(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


class LatestFrameReader:
    def __init__(self, capture: Capture) -> None:
        self._capture = capture
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0  # increments with every new frame
        self._read_seq = 0  # seq of the frame last returned by read()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped.is_set():
            ok, frame = self._capture.read()
            if not ok:
                time.sleep(0.01)  # camera hiccup: don't spin
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return the newest frame not returned before, or (False, None) if none arrived yet."""
        with self._lock:
            if self._frame is None or self._seq == self._read_seq:
                return False, None
            self._read_seq = self._seq
            return True, self._frame

    def release(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=2)
        self._capture.release()
