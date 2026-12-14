"""HTTP client the agent uses to talk to the EduSense API.

Samples are buffered and sent in batches: one request per few seconds instead of
one per frame. Failed sends are retried with exponential backoff, and the buffer
is kept (up to a cap) so a short network blip loses no data.
"""

from __future__ import annotations

import logging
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

    # -- session lifecycle -------------------------------------------------
    def start_session(self, name: str, student: str | None = None) -> str:
        resp = self._http.post("/api/sessions", json={"name": name, "student": student})
        resp.raise_for_status()
        self.session_id = resp.json()["id"]
        return self.session_id

    def end_session(self) -> None:
        self.flush()
        if self.session_id:
            self._http.post(f"/api/sessions/{self.session_id}/end").raise_for_status()

    # -- samples -----------------------------------------------------------
    @property
    def pending(self) -> int:
        return len(self._buffer)

    def add(self, signal: FrameSignal, ts: datetime) -> None:
        if len(self._buffer) == self._buffer.maxlen:
            log.warning("Sample buffer full; dropping the oldest sample")
        self._buffer.append({"ts": ts.isoformat(), **signal.model_dump(mode="json")})
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> bool:
        """Send everything buffered. Returns False if the API stayed unreachable."""
        if not self._buffer or self.session_id is None:
            return True
        while self._buffer:
            batch = [self._buffer[i] for i in range(min(self.batch_size, len(self._buffer)))]
            if not self._send(batch):
                return False  # keep the data; the next flush tries again
            for _ in batch:
                self._buffer.popleft()
        return True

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
        self._http.close()
