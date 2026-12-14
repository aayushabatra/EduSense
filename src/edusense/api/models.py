import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from edusense.api.db import Base, utcnow


class StudySession(Base):
    """One monitored study or class session for one student."""

    __tablename__ = "study_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(120))
    student: Mapped[str | None] = mapped_column(String(120))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    samples: Mapped[list["Sample"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class Sample(Base):
    """One analysed frame: the raw signals plus the score computed from them."""

    __tablename__ = "samples"
    __table_args__ = (Index("ix_samples_session_ts", "session_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("study_sessions.id", ondelete="CASCADE"), index=False
    )
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    face_detected: Mapped[bool] = mapped_column(Boolean)
    eyes_visible: Mapped[bool] = mapped_column(Boolean)
    head_offset: Mapped[float] = mapped_column(Float)
    emotion: Mapped[str | None] = mapped_column(String(16))
    emotion_confidence: Mapped[float | None] = mapped_column(Float)
    engagement: Mapped[float] = mapped_column(Float)
    attentive: Mapped[bool] = mapped_column(Boolean)
    scoring_version: Mapped[int] = mapped_column(Integer)

    session: Mapped[StudySession] = relationship(back_populates="samples")
