"""Per-frame face analysis with OpenCV.

Pipeline for one frame:
  BGR frame -> grayscale + histogram equalisation
            -> Haar frontal-face detection (largest face = the student)
            -> eye detection inside the upper half of that face
            -> head offset from the frame centre
            -> optional emotion classification on the face crop

A frontal-face cascade only fires on faces turned roughly towards the camera,
so "face detected" already means "facing the screen".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from edusense.scoring import FrameSignal
from edusense.vision.emotion import EmotionClassifier


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


def head_offset(face: Box, frame_w: int, frame_h: int) -> float:
    """Normalised distance of the face centre from the frame centre.

    0.0 when centred, 1.0 when the face centre sits on a frame edge (or corner).
    """
    cx, cy = face.center
    dx = abs(cx - frame_w / 2) / (frame_w / 2)
    dy = abs(cy - frame_h / 2) / (frame_h / 2)
    return round(min(max(dx, dy), 1.0), 4)


def _load_cascade(name: str) -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    if cascade.empty():
        raise RuntimeError(f"Could not load OpenCV cascade {name!r}")
    return cascade


class FaceAnalyzer:
    def __init__(
        self,
        emotion_classifier: EmotionClassifier | None = None,
        min_face_fraction: float = 0.08,
    ) -> None:
        self._faces = _load_cascade("haarcascade_frontalface_default.xml")
        self._eyes = _load_cascade("haarcascade_eye_tree_eyeglasses.xml")
        self._emotion = emotion_classifier
        # Ignore faces smaller than this fraction of the frame height (people in the background).
        self._min_face_fraction = min_face_fraction

    def detect_face(self, gray: np.ndarray) -> Box | None:
        h = gray.shape[0]
        min_side = max(int(h * self._min_face_fraction), 24)
        found = self._faces.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side)
        )
        if len(found) == 0:
            return None
        return max((Box(*map(int, f)) for f in found), key=lambda b: b.area)

    def eyes_visible(self, gray: np.ndarray, face: Box) -> bool:
        # Eyes sit in the upper half of the face; searching only there avoids
        # false positives on nostrils and mouth corners.
        upper = gray[face.y : face.y + face.h // 2, face.x : face.x + face.w]
        min_side = max(face.w // 8, 8)
        eyes = self._eyes.detectMultiScale(
            upper, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side)
        )
        return len(eyes) >= 1

    def analyze(self, frame_bgr: np.ndarray) -> FrameSignal:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        face = self.detect_face(gray)
        if face is None:
            return FrameSignal(face_detected=False)

        emotion = confidence = None
        if self._emotion is not None:
            crop = gray[face.y : face.y + face.h, face.x : face.x + face.w]
            emotion, confidence = self._emotion.predict(crop)

        frame_h, frame_w = gray.shape[:2]
        return FrameSignal(
            face_detected=True,
            eyes_visible=self.eyes_visible(gray, face),
            head_offset=head_offset(face, frame_w, frame_h),
            emotion=emotion,
            emotion_confidence=confidence,
        )
