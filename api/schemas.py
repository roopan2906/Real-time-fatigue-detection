"""Pydantic request/response models for the AURA API (FastAPI + Pydantic v2).

Everything the service accepts or returns is declared here so `/docs` (Swagger) and
the generated OpenAPI schema are the contract — the Streamlit app and any client are
typed against these models.
"""

from __future__ import annotations

import math

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

RISK_BANDS = ("low", "medium", "high")
SOURCES = ("api", "stream", "demo", "cli", "test", "webcam")


def strip_data_uri(value: str | None) -> str | None:
    """Accept both raw base64 and a ``data:image/png;base64,`` URI (browser callers)."""
    if value and value.startswith("data:"):
        return value.split(",", 1)[-1]
    return value


def finite_or_none(value: Any) -> Any:
    """Map NaN / +-Inf to ``None``.

    A tracker legitimately returns ``blink_rate = NaN`` before it has two seconds of
    history, but ``json.dumps`` (which FastAPI calls with ``allow_nan=False``) raises on
    NaN.  The API boundary is where that becomes explicit absence — a client can tell
    "not enough history" from "zero blinks", which a silent 0.0 could not.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sanitize(payload: Any) -> Any:
    """Recursively apply :func:`finite_or_none` to dicts / lists / tuples."""
    if isinstance(payload, dict):
        return {k: sanitize(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [sanitize(v) for v in payload]
    return finite_or_none(payload)


class AuraModel(BaseModel):
    """Base model whose JSON never contains NaN."""

    @model_serializer(mode="wrap")
    def _serialize(self, handler):  # noqa: ANN401
        return sanitize(handler(self))


def validate_band(band: str) -> str:
    if band not in RISK_BANDS:
        raise ValueError(f"risk_band must be one of {RISK_BANDS}")
    return band


class FeatureVector(AuraModel):
    """The 8 model inputs plus the calibration diagnostics the UI draws.

    ``ear`` is *baseline-normalised* REAR (~1.0 open, ~0.35 shut); ``pitch`` is
    relative to the session's upright baseline.  ``*_raw`` fields are the absolute
    measurements, kept for humans.
    """

    model_config = ConfigDict(extra="allow")

    ear: float = Field(description="baseline-normalised EAR (REAR) over the window")
    ear_min: float = Field(description="lowest REAR inside the window")
    blink_rate: float = Field(description="blinks per minute over the window")
    perclos: float = Field(description="fraction of the window with eyes closed (0..1)")
    pitch: float = Field(description="head pitch relative to the session baseline, deg")
    yaw: float = Field(description="head yaw, deg")
    mar: float = Field(description="mouth aspect ratio (yawn / slack jaw)")
    roll: float = Field(description="in-plane head roll, deg")
    ear_raw: Optional[float] = Field(default=None, description="un-normalised EAR")
    pitch_raw: Optional[float] = None
    ear_baseline: Optional[float] = None
    pitch_baseline: Optional[float] = None
    calibrated: Optional[bool] = None
    face_detected: Optional[bool] = None


class FatigueEvent(AuraModel):
    """A persisted fatigue episode (mirrors the Mongo doc / SQLite row)."""

    event_id: str
    timestamp: str
    session_id: str
    risk_score: float
    risk_band: str
    features: dict[str, Any] = Field(default_factory=dict)
    source: str = "api"
    action_taken: Optional[str] = None
    duration_s: Optional[float] = None
    device: Optional[str] = None
    sustained_seconds: Optional[float] = None


class DetectRequest(AuraModel):
    """Single-frame detection: either a base64 image or multipart upload."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {"image_b64": "<base64 JPEG>", "session_id": "web-1", "transient": True}
    })

    image_b64: Optional[str] = Field(default=None, description="base64 JPEG/PNG, with or without a data: prefix")
    session_id: str = Field(default="default", min_length=1, max_length=120)
    transient: bool = Field(default=True, description="discard temporal state after this frame (single-image mode)")
    return_annotated: bool = Field(default=False, description="return the annotated frame as base64 JPEG")

    @field_validator("image_b64")
    @classmethod
    def _clean_data_uri(cls, v: str | None) -> str | None:
        return strip_data_uri(v)


class DetectResponse(AuraModel):
    session_id: str
    risk_score: float
    smoothed_score: float
    risk_band: str
    features: FeatureVector
    face_detected: bool
    latency_ms: float
    timestamp: float
    sustained_seconds: float = 0.0
    event: Optional[FatigueEvent] = None
    annotated_b64: Optional[str] = None
    model: dict[str, Any] = Field(default_factory=dict)


class StreamSummary(AuraModel):
    frames: int
    frames_with_face: int
    duration_seconds: float
    fps: float
    mean_risk: float
    max_risk: float
    p95_risk: float
    high_count: int
    high_seconds: float
    band_counts: dict[str, int]
    mean_latency_ms: float
    processing_seconds: float = 0.0


class TimelinePoint(AuraModel):
    t: float
    score: float
    band: str


class StreamResponse(AuraModel):
    session_id: str
    video: str
    summary: StreamSummary
    events: list[FatigueEvent]
    tips: list[dict[str, Any]]
    timeline: list[TimelinePoint]
    feature_summary: dict[str, Any]


class TipContext(AuraModel):
    """Wellness-tip context. All fields optional — missing ones use neutral priors."""

    risk: float = Field(default=0.0, ge=0.0, le=1.0)
    perclos: float = Field(default=0.0, ge=0.0, le=1.0)
    blink_rate: float = Field(default=12.0, ge=0.0, le=120.0)
    eye_openness: float = Field(default=1.0, ge=0.0, le=2.0)
    pitch: float = Field(default=0.0, ge=-90.0, le=90.0)
    time_of_day: Optional[float] = Field(default=None, ge=0.0, lt=24.0, description="hour, 0-24")
    session_length_min: float = Field(default=0.0, ge=0.0, le=1440.0)


class RecommendRequest(AuraModel):
    context: TipContext = Field(default_factory=TipContext)
    session_id: str = Field(default="default", min_length=1, max_length=120)
    top_k: int = Field(default=3, ge=1, le=8)
    record: bool = Field(default=False, description="attach the tip to the session's last fatigue event")


class RecommendResponse(AuraModel):
    tip_id: str
    title: str
    text: str
    arm: int
    score: float
    confidence: float
    expected_reward: float
    uncertainty: float
    ranking: list[dict[str, Any]]
    round: int


class TipOut(AuraModel):
    tip_id: str
    title: str
    text: str
    category: str
    duration_s: int


class FeedbackRequest(AuraModel):
    arm: int = Field(ge=0, le=16)
    risk_before: float = Field(ge=0.0, le=1.0)
    risk_after: float = Field(ge=0.0, le=1.0)
    acknowledged: Optional[bool] = None
    session_id: str = Field(default="default")


class FeedbackResponse(AuraModel):
    reward: float
    total_rounds: int
    arm: int


class EventListResponse(AuraModel):
    backend: str
    count: int
    events: list[FatigueEvent]


class HealthResponse(AuraModel):
    status: str
    model_loaded: bool
    model_path: str
    fps_estimate: float
    db_backend: str
    db_reachable: bool
    events_stored: int
    bandit_rounds: int
    uptime_seconds: float
    detections: int
    config: dict[str, Any]
    versions: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class ServiceInfo(AuraModel):
    name: str
    description: str
    version: str
    endpoints: list[dict[str, str]]
    risk_bands: dict[str, float]
    features: list[str]
    model: dict[str, Any]
    docs: str


class ClearResponse(AuraModel):
    session_id: Optional[str]
    removed: int
    backend: str



