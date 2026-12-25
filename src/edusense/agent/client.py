"""HTTP client the agent uses to talk to the EduSense API.

Samples are buffered and sent in batches: one request per few seconds instead of
one per frame. Failed sends are retried with exponential backoff, and the buffer
is kept (up to a cap) so a short network blip loses no data.

By default `add()` sends a batch as soon as one is full, which blocks the caller
while the API is slow or down. The webcam agent calls `start_background_uploads()`
instead, so sending (and retrying) happens on a separate thread and never stalls
frame capture.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime

import httpx

from edusense.scoring import FrameSignal

log = logging.getLogger(__name__)


class EduSenseClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        batch_size: int = 20,
        max_buffer: int = 5000,
        retries: int = 3,
        backoff_seconds: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=5.0, transport=transport
        )
        self.batch_size = batch_size
        self._buffer: deque[dict] = deque(maxlen=max_buffer)
        self._retries = retries
        self._backoff = backoff_seconds
        self.session_id: str | None = None
        self._lock = threading.Lock()  # guards _buffer
        self._send_lock = threading.Lock()  # one flush at a time
        self._auto_flush = True
        self._uploader: threading.Thread | None = None
        self._stop_uploader = threading.Event()

    # -- session lifecycle -------------------------------------------------
    def start_session(self, name: str, student: str | None = None) -> str:
        resp = self._http.post("/api/sessions", json={"name": name, "student": student})
        resp.raise_for_status()
        self.session_id = resp.json()["id"]
        return self.session_id

    def end_session(self) -> None:
        self.stop_background_uploads()
        self.flush()
        if self.session_id:
            self._http.post(f"/api/sessions/{self.session_id}/end").raise_for_status()

    # -- samples -----------------------------------------------------------
    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._buffer)

    def add(self, signal: FrameSignal, ts: datetime) -> None:
        sample = {"ts": ts.isoformat(), **signal.model_dump(mode="json")}
        with self._lock:
            if len(self._buffer) == self._buffer.maxlen:
                log.warning("Sample buffer full; dropping the oldest sample")
            self._buffer.append(sample)
            full = len(self._buffer) >= self.batch_size
        if full and self._auto_flush:
            self.flush()

    def flush(self) -> bool:
        """Send everything buffered. Returns False if the API stayed unreachable."""
        if self.session_id is None:
            return True
        with self._send_lock:
            while True:
                with self._lock:
                    if not self._buffer:
                        return True
                    n = min(self.batch_size, len(self._buffer))
                    batch = [self._buffer.popleft() for _ in range(n)]
                # The lock is released while sending, so add() never waits on the network.
                # A 4xx is raised by _send and the batch is dropped: resending can't fix it.
                if not self._send(batch):
                    self._requeue(batch)  # keep the data; the next flush tries again
                    return False

    def _requeue(self, batch: list[dict]) -> None:
        with self._lock:
            merged = batch + list(self._buffer)
            if len(merged) > self._buffer.maxlen:
                log.warning("Sample buffer full; dropping the oldest samples")
            # A deque built with maxlen keeps the newest items.
            self._buffer = deque(merged, maxlen=self._buffer.maxlen)

    # -- background uploads ------------------------------------------------
    def start_background_uploads(self, interval_seconds: float = 5.0) -> None:
        """Send buffered samples from a separate thread every `interval_seconds`."""
        if self._uploader is not None:
            return
        self._auto_flush = False
        self._stop_uploader.clear()

        def run() -> None:
            while not self._stop_uploader.wait(interval_seconds):
                try:
                    self.flush()
                except Exception:
                    log.exception("Upload failed; the batch was rejected by the API")

        self._uploader = threading.Thread(target=run, name="edusense-uploader", daemon=True)
        self._uploader.start()

    def stop_background_uploads(self) -> None:
        if self._uploader is None:
            return
        self._stop_uploader.set()
        self._uploader.join()
        self._uploader = None
        self._auto_flush = True

    def _send(self, batch: list[dict]) -> bool:
        url = f"/api/sessions/{self.session_id}/samples"
        for attempt in range(self._retries + 1):
            try:
                resp = self._http.post(url, json={"samples": batch})
                if resp.status_code < 500:
                    resp.raise_for_status()  # 4xx is our bug: don't retry, surface it
                    return True
                log.warning("API returned %s", resp.status_code)
            except httpx.TransportError as exc:
                log.warning("API unreachable: %s", exc)
            if attempt < self._retries:
                time.sleep(self._backoff * 2**attempt)
        return False

    def close(self) -> None:
        self.stop_background_uploads()
        self._http.close()
