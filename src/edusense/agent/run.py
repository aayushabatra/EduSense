"""Command-line webcam agent.

    edusense-agent --api http://localhost:8000 --name "DSA revision"

Reads the webcam, analyses a few frames per second, and streams the signals to
the API. Press q in the preview window (or Ctrl+C) to stop.
"""

from __future__ import annotations

import argparse
import logging
import signal
import time
from datetime import UTC, datetime

import cv2

from edusense.agent.camera import LatestFrameReader
from edusense.agent.client import EduSenseClient
from edusense.scoring import engagement_score
from edusense.vision.analyzer import FaceAnalyzer
from edusense.vision.emotion import EmotionClassifier

log = logging.getLogger("edusense.agent")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EduSense webcam agent")
    p.add_argument("--api", default="http://localhost:8000", help="EduSense API base URL")
    p.add_argument("--api-key", default=None, help="Value for the X-API-Key header")
    p.add_argument("--name", default="Study session", help="Session name")
    p.add_argument("--student", default=None, help="Student name or ID")
    p.add_argument("--camera", type=int, default=0, help="Webcam index")
    p.add_argument("--fps", type=float, default=2.0, help="Frames analysed per second")
    p.add_argument("--model", default="models/emotion-ferplus-8.onnx", help="FER+ ONNX model")
    p.add_argument("--no-emotion", action="store_true", help="Skip emotion classification")
    p.add_argument("--preview", action="store_true", help="Show a live preview window")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    emotion = None if args.no_emotion else EmotionClassifier(args.model)
    analyzer = FaceAnalyzer(emotion_classifier=emotion)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    camera = LatestFrameReader(capture)

    client = EduSenseClient(args.api, api_key=args.api_key)
    session_id = client.start_session(args.name, args.student)
    client.start_background_uploads()
    log.info("Session %s started. Dashboard: %s/?session=%s", session_id, args.api, session_id)

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    interval = 1.0 / args.fps
    try:
        while not stop:
            started = time.monotonic()
            ok, frame = camera.read()
            if not ok:  # no new frame yet (camera warming up or stalled)
                time.sleep(0.02)
                continue

            sig = analyzer.analyze(frame)
            client.add(sig, datetime.now(UTC))

            if args.preview:
                label = f"engagement {engagement_score(sig):.2f}"
                if sig.emotion:
                    label += f" | {sig.emotion.value}"
                cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
                cv2.imshow("EduSense", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            time.sleep(max(0.0, interval - (time.monotonic() - started)))
    finally:
        camera.release()
        if args.preview:
            cv2.destroyAllWindows()
        client.end_session()
        client.close()
        log.info("Session %s ended", session_id)


if __name__ == "__main__":
    main()
