"""Fill a running API with a simulated 20-minute session, for demos and screenshots.

    python scripts/seed_demo.py --api http://localhost:8000

The simulated student starts focused, drifts mid-session (looking away, leaving
the frame), then refocuses, so the dashboard shows a realistic curve.
"""

from __future__ import annotations

import argparse
import math
import random
from datetime import UTC, datetime, timedelta

from edusense.agent.client import EduSenseClient
from edusense.scoring import Emotion, FrameSignal


def simulated_signal(t: float, total: float, rng: random.Random) -> FrameSignal:
    progress = t / total
    # Focus is high, dips between 45% and 70% of the session, then recovers.
    focus = 0.9 - 0.55 * math.exp(-(((progress - 0.57) / 0.1) ** 2))
    if rng.random() > focus * 1.05:
        return FrameSignal(face_detected=False)
    offset = min(abs(rng.gauss(0, 0.25 * (1.6 - focus))), 1.0)
    emotion = rng.choices(
        [Emotion.NEUTRAL, Emotion.HAPPINESS, Emotion.SURPRISE, Emotion.SADNESS, Emotion.CONTEMPT],
        weights=[70 * focus, 12, 4, 10 * (1 - focus), 6 * (1 - focus)],
    )[0]
    return FrameSignal(
        face_detected=True,
        eyes_visible=rng.random() < 0.6 + 0.35 * focus,
        head_offset=round(offset, 3),
        emotion=emotion,
        emotion_confidence=round(rng.uniform(0.55, 0.95), 3),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--api-key", default=None)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = random.Random(args.seed)
    total = args.minutes * 60
    start = datetime.now(UTC) - timedelta(seconds=total)

    client = EduSenseClient(args.api, api_key=args.api_key, batch_size=200)
    sid = client.start_session("Data Structures: Graphs lecture", student="demo-student")
    steps = int(total * args.fps)
    for i in range(steps):
        t = i / args.fps
        client.add(simulated_signal(t, total, rng), start + timedelta(seconds=t))
    client.end_session()
    client.close()
    print(f"Seeded {steps} samples into session {sid}")
    print(f"Open {args.api}/?session={sid}")


if __name__ == "__main__":
    main()
