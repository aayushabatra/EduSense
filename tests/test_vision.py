import numpy as np
import pytest

from edusense.vision.analyzer import Box, FaceAnalyzer, head_offset
from edusense.vision.emotion import softmax


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        (Box(270, 190, 100, 100), 0.0),  # centred in 640x480
        (Box(430, 190, 100, 100), 0.5),  # halfway to the right edge
        (Box(590, 190, 100, 100), 1.0),  # centre on the right edge
        (Box(-50, -50, 100, 100), 1.0),  # top-left corner
    ],
)
def test_head_offset(box, expected):
    assert head_offset(box, 640, 480) == pytest.approx(expected)


def test_blank_frame_has_no_face():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    signal = FaceAnalyzer().analyze(frame)
    assert signal.face_detected is False
    assert signal.eyes_visible is False


def test_noise_frame_has_no_face():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    assert FaceAnalyzer().analyze(frame).face_detected is False


def test_softmax_is_a_distribution():
    p = softmax(np.array([1.0, 2.0, 3.0, 1000.0]))
    assert p.sum() == pytest.approx(1.0)
    assert np.argmax(p) == 3
