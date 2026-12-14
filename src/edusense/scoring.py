"""Engagement scoring.

The agent sends raw per-frame signals; the server turns them into an engagement
score with this module. Keeping the formula on the server means it can change
without redeploying every agent, and every stored score uses the same version.

The score is a transparent heuristic in [0, 1], not a trained model:

* no face in frame                -> 0.0 (student absent or turned away)
* frontal face present            -> base 0.5
* eyes visible                    -> +0.3
* face near the centre of frame   -> up to +0.2 (falls off as the head drifts)
* emotion (if an emotion model ran) scales the result: negative, low-arousal
  states reduce it slightly.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

SCORING_VERSION = 1
ATTENTIVE_THRESHOLD = 0.6

FACE_BASE = 0.5
EYES_BONUS = 0.3
CENTER_BONUS = 0.2
# Offset (0 = centre, 1 = frame edge) at which the centring bonus reaches zero.
MAX_USEFUL_OFFSET = 0.5


class Emotion(StrEnum):
    """The eight FER+ emotion classes."""

    NEUTRAL = "neutral"
    HAPPINESS = "happiness"
    SURPRISE = "surprise"
    SADNESS = "sadness"
    ANGER = "anger"
    DISGUST = "disgust"
    FEAR = "fear"
    CONTEMPT = "contempt"


EMOTION_WEIGHT: dict[Emotion, float] = {
    Emotion.NEUTRAL: 1.0,
    Emotion.HAPPINESS: 1.0,
    Emotion.SURPRISE: 1.0,
    Emotion.SADNESS: 0.85,
    Emotion.FEAR: 0.85,
    Emotion.ANGER: 0.8,
    Emotion.DISGUST: 0.8,
    Emotion.CONTEMPT: 0.8,
}


class FrameSignal(BaseModel):
    """What the vision agent observed in one frame."""

    face_detected: bool
    eyes_visible: bool = False
    head_offset: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Distance of face centre from frame centre: 0 = centred, 1 = at the edge.",
    )
    emotion: Emotion | None = None
    emotion_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


def engagement_score(signal: FrameSignal) -> float:
    """Return an engagement score in [0, 1] for one frame."""
    if not signal.face_detected:
        return 0.0

    score = FACE_BASE
    if signal.eyes_visible:
        score += EYES_BONUS
    centring = 1.0 - min(signal.head_offset / MAX_USEFUL_OFFSET, 1.0)
    score += CENTER_BONUS * centring

    if signal.emotion is not None:
        score *= EMOTION_WEIGHT[signal.emotion]

    return round(min(max(score, 0.0), 1.0), 4)


def is_attentive(score: float) -> bool:
    return score >= ATTENTIVE_THRESHOLD
