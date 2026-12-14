from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from edusense.api import analytics
from edusense.api.config import Settings
from edusense.api.db import utcnow
from edusense.api.models import Sample, StudySession
from edusense.api.schemas import (
    BatchAccepted,
    SampleBatch,
    SessionCreate,
    SessionOut,
    SessionSummary,
    TimelinePoint,
)
from edusense.scoring import SCORING_VERSION, engagement_score, is_attentive

router = APIRouter(prefix="/api")


def get_db(request: Request):
    yield from request.app.state.db.session()


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


DB = Annotated[Session, Depends(get_db)]


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key")


def _get_session_or_404(db: Session, session_id: str) -> StudySession:
    session = db.get(StudySession, session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    return session


def _to_out(session: StudySession, sample_count: int) -> SessionOut:
    out = SessionOut.model_validate(session)
    out.sample_count = sample_count
    return out


@router.post(
    "/sessions",
    response_model=SessionOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def create_session(body: SessionCreate, db: DB) -> SessionOut:
    session = StudySession(name=body.name, student=body.student)
    db.add(session)
    db.commit()
    return _to_out(session, 0)


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(db: DB, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[SessionOut]:
    counts = (
        select(Sample.session_id, func.count(Sample.id).label("n"))
        .group_by(Sample.session_id)
        .subquery()
    )
    rows = db.execute(
        select(StudySession, func.coalesce(counts.c.n, 0))
        .outerjoin(counts, counts.c.session_id == StudySession.id)
        .order_by(StudySession.started_at.desc())
        .limit(limit)
    ).all()
    return [_to_out(s, n) for s, n in rows]


@router.get("/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: str, db: DB) -> SessionOut:
    session = _get_session_or_404(db, session_id)
    n = db.scalar(select(func.count(Sample.id)).where(Sample.session_id == session_id))
    return _to_out(session, n or 0)


@router.post(
    "/sessions/{session_id}/end",
    response_model=SessionOut,
    dependencies=[Depends(require_api_key)],
)
def end_session(session_id: str, db: DB) -> SessionOut:
    session = _get_session_or_404(db, session_id)
    if session.ended_at is None:
        session.ended_at = utcnow()
        db.commit()
    return get_session(session_id, db)


@router.post(
    "/sessions/{session_id}/samples",
    response_model=BatchAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_api_key)],
)
def ingest_samples(
    session_id: str,
    batch: SampleBatch,
    db: DB,
    settings: Annotated[Settings, Depends(get_settings)],
) -> BatchAccepted:
    if len(batch.samples) > settings.max_batch_size:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"At most {settings.max_batch_size} samples per request",
        )
    session = _get_session_or_404(db, session_id)
    if session.ended_at is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Session has ended")

    rows = []
    for s in batch.samples:
        score = engagement_score(s)
        rows.append(
            {
                "session_id": session_id,
                "ts": s.ts,
                "face_detected": s.face_detected,
                "eyes_visible": s.eyes_visible,
                "head_offset": s.head_offset,
                "emotion": s.emotion.value if s.emotion else None,
                "emotion_confidence": s.emotion_confidence,
                "engagement": score,
                "attentive": is_attentive(score),
                "scoring_version": SCORING_VERSION,
            }
        )
    # One multi-row INSERT for the whole batch instead of one per sample.
    db.execute(insert(Sample), rows)
    db.commit()
    return BatchAccepted(accepted=len(rows))


@router.get("/sessions/{session_id}/summary", response_model=SessionSummary)
def get_summary(session_id: str, db: DB) -> SessionSummary:
    _get_session_or_404(db, session_id)
    return analytics.session_summary(db, session_id)


@router.get("/sessions/{session_id}/timeline", response_model=list[TimelinePoint])
def get_timeline(
    session_id: str,
    db: DB,
    bucket_seconds: Annotated[int, Query(ge=1, le=3600)] = 10,
) -> list[TimelinePoint]:
    _get_session_or_404(db, session_id)
    return analytics.timeline(db, session_id, bucket_seconds)
