from datetime import UTC, datetime

import httpx
import pytest

from edusense.agent.client import EduSenseClient
from edusense.scoring import FrameSignal

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class FakeAPI:
    """Records requests; fails the first `fail_times` sample uploads."""

    def __init__(self, fail_times: int = 0, fail_with: int | None = 503):
        self.batches: list[list[dict]] = []
        self.fail_times = fail_times
        self.fail_with = fail_with

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/sessions":
            return httpx.Response(201, json={"id": "s1"})
        if request.url.path.endswith("/samples"):
            if self.fail_times > 0:
                self.fail_times -= 1
                if self.fail_with is None:
                    raise httpx.ConnectError("down", request=request)
                return httpx.Response(self.fail_with)
            body = httpx.Response(200, content=request.content).json()
            self.batches.append(body["samples"])
            return httpx.Response(202, json={"accepted": len(body["samples"])})
        return httpx.Response(200, json={})


def make(api: FakeAPI, **kw) -> EduSenseClient:
    c = EduSenseClient("http://api", transport=httpx.MockTransport(api), backoff_seconds=0, **kw)
    c.start_session("test")
    return c


def test_sends_in_batches():
    api = FakeAPI()
    c = make(api, batch_size=3)
    for _ in range(7):
        c.add(FrameSignal(face_detected=True), NOW)
    assert [len(b) for b in api.batches] == [3, 3]
    assert c.pending == 1
    c.end_session()
    assert [len(b) for b in api.batches] == [3, 3, 1]


def test_retries_server_errors_then_succeeds():
    api = FakeAPI(fail_times=2)
    c = make(api, batch_size=2, retries=3)
    c.add(FrameSignal(face_detected=True), NOW)
    c.add(FrameSignal(face_detected=False), NOW)
    assert len(api.batches) == 1
    assert c.pending == 0


@pytest.mark.parametrize("fail_with", [503, None])  # HTTP 503, then a dropped connection
def test_keeps_buffer_when_api_down(fail_with):
    api = FakeAPI(fail_times=10, fail_with=fail_with)
    c = make(api, batch_size=2, retries=1)
    c.add(FrameSignal(face_detected=True), NOW)
    c.add(FrameSignal(face_detected=True), NOW)
    assert c.pending == 2  # nothing lost
    api.fail_times = 0
    assert c.flush()
    assert c.pending == 0


def test_client_error_is_raised_not_retried():
    api = FakeAPI(fail_times=1, fail_with=422)
    c = make(api, batch_size=1, retries=3)
    with pytest.raises(httpx.HTTPStatusError):
        c.add(FrameSignal(face_detected=True), NOW)


def test_buffer_is_capped():
    api = FakeAPI(fail_times=1000)
    c = make(api, batch_size=1000, max_buffer=5, retries=0)
    for _ in range(8):
        c.add(FrameSignal(face_detected=True), NOW)
    assert c.pending == 5
