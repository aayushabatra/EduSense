import pytest
from pydantic import ValidationError

from edusense.scoring import Emotion, FrameSignal, engagement_score, is_attentive


def test_no_face_scores_zero():
    assert engagement_score(FrameSignal(face_detected=False, eyes_visible=True)) == 0.0


def test_ideal_frame_scores_one():
    assert (
        engagement_score(FrameSignal(face_detected=True, eyes_visible=True, head_offset=0)) == 1.0
    )


def test_eyes_add_to_score():
    without = engagement_score(FrameSignal(face_detected=True, eyes_visible=False))
    with_eyes = engagement_score(FrameSignal(face_detected=True, eyes_visible=True))
    assert with_eyes - without == pytest.approx(0.3)


@pytest.mark.parametrize(("offset", "expected"), [(0.0, 1.0), (0.25, 0.9), (0.5, 0.8), (1.0, 0.8)])
def test_head_offset_reduces_score_until_cap(offset, expected):
    signal = FrameSignal(face_detected=True, eyes_visible=True, head_offset=offset)
    assert engagement_score(signal) == pytest.approx(expected)


def test_negative_emotion_scales_score_down():
    neutral = FrameSignal(face_detected=True, eyes_visible=True, emotion=Emotion.NEUTRAL)
    anger = FrameSignal(face_detected=True, eyes_visible=True, emotion=Emotion.ANGER)
    assert engagement_score(anger) == pytest.approx(engagement_score(neutral) * 0.8)


def test_score_always_in_range():
    for face in (True, False):
        for eyes in (True, False):
            for offset in (0.0, 0.3, 1.0):
                for emotion in [None, *Emotion]:
                    s = FrameSignal(
                        face_detected=face, eyes_visible=eyes, head_offset=offset, emotion=emotion
                    )
                    assert 0.0 <= engagement_score(s) <= 1.0


def test_attentive_threshold():
    assert is_attentive(0.6)
    assert not is_attentive(0.59)


def test_offset_out_of_range_rejected():
    with pytest.raises(ValidationError):
        FrameSignal(face_detected=True, head_offset=1.5)
