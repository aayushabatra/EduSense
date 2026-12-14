"""Facial emotion classification with the FER+ CNN (ONNX), run through OpenCV's DNN module.

FER+ takes a 64x64 grayscale face and returns scores for 8 emotions. Running it
with cv2.dnn avoids a heavy deep-learning runtime dependency.
Download the model with scripts/download_models.sh.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from edusense.scoring import Emotion

# Output order of the FER+ model.
FERPLUS_CLASSES: tuple[Emotion, ...] = (
    Emotion.NEUTRAL,
    Emotion.HAPPINESS,
    Emotion.SURPRISE,
    Emotion.SADNESS,
    Emotion.ANGER,
    Emotion.DISGUST,
    Emotion.FEAR,
    Emotion.CONTEMPT,
)
INPUT_SIZE = 64


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


class EmotionClassifier:
    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Emotion model not found at {path}. Run scripts/download_models.sh "
                "or start the agent with --no-emotion."
            )
        self._net = cv2.dnn.readNetFromONNX(str(path))

    def predict(self, face_gray: np.ndarray) -> tuple[Emotion, float]:
        """Classify a grayscale face crop. Returns (emotion, probability)."""
        resized = cv2.resize(face_gray, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32)
        blob = resized.reshape(1, 1, INPUT_SIZE, INPUT_SIZE)
        self._net.setInput(blob)
        probs = softmax(self._net.forward().flatten())
        idx = int(np.argmax(probs))
        return FERPLUS_CLASSES[idx], round(float(probs[idx]), 4)
