from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from edusense.scoring import FrameSignal


class SessionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    student: str | None = Field(default=None, max_length=120)


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    student: str | None
    started_at: datetime
    ended_at: datetime | None
    sample_count: int = 0

    @field_validator("started_at", "ended_at")
    @classmethod
    def _assume_utc(cls, v: datetime | None) -> datetime | None:
        # SQLite drops timezone info; every timestamp we store is UTC.
        return v.replace(tzinfo=UTC) if v is not None and v.tzinfo is None else v


class SampleIn(FrameSignal):
    ts: datetime


class SampleBatch(BaseModel):
    samples: list[SampleIn] = Field(min_length=1)


class BatchAccepted(BaseModel):
    accepted: int


class EmotionShare(BaseModel):
    emotion: str
    count: int
    share: float


class SessionSummary(BaseModel):
    session_id: str
    sample_count: int
    duration_seconds: float
    avg_engagement: float | None
    attention_rate: float | None = Field(description="Share of frames scored as attentive.")
    face_presence_rate: float | None = Field(description="Share of frames with a face in view.")
    emotions: list[EmotionShare]


class TimelinePoint(BaseModel):
    start: datetime
    avg_engagement: float
    attention_rate: float
    samples: int
