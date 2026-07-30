"""Pydantic request/response schemas for the AirCompressorAI FastAPI backend.

Contains zero business logic. All schemas are immutable (frozen=True) and
validated with Pydantic v2 field constraints.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------

class MessageResponse(BaseModel):
    """Generic acknowledgement response."""

    model_config = ConfigDict(frozen=True)

    message: str = Field(..., description="Human-readable status message.")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class ModelArtifactInfo(BaseModel):
    """Status of a single on-disk model artifact."""

    model_config = ConfigDict(frozen=True)

    path: str
    exists: bool


class ModelHealthInfo(BaseModel):
    """Status of all loaded model artifacts."""

    model_config = ConfigDict(frozen=True)

    is_loaded: bool
    model_version: str
    scaler: ModelArtifactInfo
    eilof: ModelArtifactInfo
    mtscid: ModelArtifactInfo


class ServiceHealthInfo(BaseModel):
    """Liveness state of background service instances."""

    model_config = ConfigDict(frozen=True)

    inference_service_running: bool
    training_service_status: str


class HealthResponse(BaseModel):
    """Full health check response: API + model + service status."""

    model_config = ConfigDict(frozen=True)

    status: Literal["healthy", "degraded"] = "healthy"
    version: str
    uptime_seconds: float
    timestamp: datetime
    model: ModelHealthInfo
    services: ServiceHealthInfo


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

class TelemetryRecord(BaseModel):
    """A single raw sensor data row returned from Supabase."""

    model_config = ConfigDict(frozen=True)

    id: Optional[int] = None
    created_at: str = Field(..., description="Timestamp of the telemetry reading.")
    temperature: float
    acc_x: float
    acc_y: float
    acc_z: float


class TelemetryHistoryResponse(BaseModel):
    """Paginated raw telemetry history response."""

    model_config = ConfigDict(frozen=True)

    count: int = Field(..., description="Number of records returned.")
    records: list[TelemetryRecord]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

class PredictionRecord(BaseModel):
    """A single prediction row returned from Supabase."""

    model_config = ConfigDict(frozen=True)

    id: Optional[int] = None
    timestamp: str = Field(..., description="Window anchor timestamp.")
    eilof_score: float
    mtscid_score: float
    hybrid_score: float
    health_state: Literal["HEALTHY", "WARNING", "CRITICAL"]


class PredictionHistoryResponse(BaseModel):
    """Paginated prediction history response."""

    model_config = ConfigDict(frozen=True)

    count: int = Field(..., description="Number of records returned.")
    records: list[PredictionRecord]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class StartLearningRequest(BaseModel):
    """Request body for POST /training/start."""

    model_config = ConfigDict(frozen=True)

    duration_hours: float = Field(
        ...,
        gt=0,
        description="Duration of the telemetry collection window in hours.",
    )


class TrainingSummaryResponse(BaseModel):
    """Serializable representation of a completed TrainingSummary."""

    model_config = ConfigDict(frozen=True)

    training_timestamp: str
    number_of_raw_rows: int
    number_of_clean_rows: int
    number_of_windows: int
    number_of_features: int
    window_size: int
    stride: int
    scaler_used: str
    scaler_artifact_path: str
    eilof_model_saved: str
    mtscid_model_saved: str
    training_duration_seconds: float


class TrainingStatusResponse(BaseModel):
    """Response body for GET /training/status."""

    model_config = ConfigDict(frozen=True)

    status: str = Field(..., description="Current TrainingStatus enum value.")
    learning_start_time: Optional[datetime] = None
    last_training_time: Optional[datetime] = None
    last_training_summary: Optional[TrainingSummaryResponse] = None
    error_message: Optional[str] = None
