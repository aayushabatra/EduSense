import threading
import time

import numpy as np

from edusense.agent.camera import LatestFrameReader


class FakeCapture:
    """Produces numbered frames as fast as it is read, like a webcam queue."""

    def __init__(self, fail: bool = False):
        self.count = 0
        self.fail = fail
        self.released = threading.Event()

    def read(self):
        if self.fail:
            return False, None
        time.sleep(0.001)
        self.count += 1
        return True, np.full((2, 2), self.count, dtype=np.int64)

    def release(self):
        self.released.set()


def wait_for_frame(reader, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ok, frame = reader.read()
        if ok:
            return frame
        time.sleep(0.005)
    raise AssertionError("no frame arrived")


def test_returns_newest_frame_not_queued_one():
    cap = FakeCapture()
    reader = LatestFrameReader(cap)
    try:
        wait_for_frame(reader)
        time.sleep(0.1)  # the camera produces many frames meanwhile
        frame = wait_for_frame(reader)
        assert int(frame[0, 0]) >= cap.count - 2  # close to the newest, not frame 2
    finally:
        reader.release()


def test_same_frame_is_not_returned_twice():
    cap = FakeCapture()
    reader = LatestFrameReader(cap)
    try:
        first = wait_for_frame(reader)
        second = wait_for_frame(reader)
        assert int(second[0, 0]) > int(first[0, 0])
    finally:
        reader.release()


def test_no_frame_when_camera_fails():
    cap = FakeCapture(fail=True)
    reader = LatestFrameReader(cap)
    time.sleep(0.05)
    assert reader.read() == (False, None)
    reader.release()
    assert cap.released.is_set()
