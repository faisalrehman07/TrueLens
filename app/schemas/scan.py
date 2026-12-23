"""Request/response schemas for the scans API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class EvidenceSignalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    category: str
    score: float | None
    weight: float
    direction: str
    detail: str
    data: dict | None = None


class MediaAssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    content_type: str
    media_kind: str
    file_format: str | None
    file_size_bytes: int
    sha256: str
    width: int | None
    height: int | None


class ScanOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    verdict: str | None
    ai_probability: float | None
    summary: str | None
    error: str | None
    created_at: datetime
    completed_at: datetime | None
    media_asset: MediaAssetOut
    evidence: list[EvidenceSignalOut] = []


class ScanListOut(BaseModel):
    items: list[ScanOut]
    total: int
    limit: int
    offset: int


class ReportOut(BaseModel):
    scan_id: str
    status: str
    verdict: str | None
    ai_probability: float | None
    summary: str | None
    generated_at: datetime
    media: MediaAssetOut
    evidence: list[EvidenceSignalOut]
    disclaimer: str = (
        "This result is a probability estimate from automated signals, "
        "not proof of how the media was created."
    )


class FeedbackCreate(BaseModel):
    is_correct: bool | None = None
    comment: str | None = Field(default=None, max_length=2000)


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    scan_id: str
    is_correct: bool | None
    comment: str | None
    created_at: datetime


class HealthOut(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    queue_mode: str
    ml_classifier_configured: bool
