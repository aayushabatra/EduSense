"""Aggregations over stored samples."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from edusense.api.models import Sample
from edusense.api.schemas import EmotionShare, SessionSummary, TimelinePoint


def _as_utc(ts: datetime) -> datetime:
    # SQLite returns naive datetimes; treat them as UTC like everything we store.
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def session_summary(db: Session, session_id: str) -> SessionSummary:
    row = db.execute(
        select(
            func.count(Sample.id),
            func.avg(Sample.engagement),
            func.avg(case((Sample.attentive, 1.0), else_=0.0)),
            func.avg(case((Sample.face_detected, 1.0), else_=0.0)),
            func.min(Sample.ts),
            func.max(Sample.ts),
        ).where(Sample.session_id == session_id)
    ).one()
    count, avg_eng, attention, presence, first, last = row

    emotion_rows = db.execute(
        select(Sample.emotion, func.count())
        .where(Sample.session_id == session_id, Sample.emotion.is_not(None))
        .group_by(Sample.emotion)
        .order_by(func.count().desc())
    ).all()
    total_emotions = sum(n for _, n in emotion_rows)

    def r(x: float | None) -> float | None:
        return None if x is None else round(float(x), 4)

    return SessionSummary(
        session_id=session_id,
        sample_count=count,
        duration_seconds=(_as_utc(last) - _as_utc(first)).total_seconds() if count else 0.0,
        avg_engagement=r(avg_eng),
        attention_rate=r(attention),
        face_presence_rate=r(presence),
        emotions=[
            EmotionShare(emotion=e, count=n, share=round(n / total_emotions, 4))
            for e, n in emotion_rows
        ],
    )


def timeline(db: Session, session_id: str, bucket_seconds: int) -> list[TimelinePoint]:
    """Average engagement in fixed-width time buckets, oldest first.

    Bucketing happens in Python so the query is identical on SQLite and PostgreSQL.
    A session sampled at 2 fps for an hour is ~7k rows, which is cheap to scan.
    """
    rows = db.execute(
        select(Sample.ts, Sample.engagement, Sample.attentive)
        .where(Sample.session_id == session_id)
        .order_by(Sample.ts)
    ).all()
    if not rows:
        return []

    origin = _as_utc(rows[0].ts)
    width = timedelta(seconds=bucket_seconds)
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for ts, engagement, attentive in rows:
        index = int((_as_utc(ts) - origin) / width)
        buckets.setdefault(index, []).append((engagement, attentive))

    return [
        TimelinePoint(
            start=origin + index * width,
            avg_engagement=round(sum(e for e, _ in items) / len(items), 4),
            attention_rate=round(sum(1 for _, a in items if a) / len(items), 4),
            samples=len(items),
        )
        for index, items in sorted(buckets.items())
    ]
