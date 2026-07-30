"""FastAPI Pydantic Schemas for AirCompressorAI.

Defines all input request payloads, response DTOs, health check models,
and status schemas for the REST API. Contains zero business or routing logic.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Health & Status Schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """API service health check response schema."""

    model_config = ConfigDict(frozen=True)

    status: str = Field("healthy", description="Overall operational status of API service.")
    version: str = Field(..., description="Application semantic version.")
    uptime_seconds: float = Field(..., ge=0.0, description="Service running uptime in seconds.")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Current UTC server timestamp.",
    )


class LatestStatusResponse(BaseModel):
    """Latest aggregated machine status response schema."""

    model_config = ConfigDict(frozen=True)

    machine_state: Literal["HEALTHY", "WARNING", "CRITICAL"] = Field(
        ..., description="Current operational state of the compressor."
    )
    last_prediction_time: datetime = Field(
        ..., description="UTC timestamp of the most recent evaluation window."
    )
    hybrid_score: float = Field(
        ..., description="Latest continuous composite hybrid anomaly score."
    )
    model_version: str = Field(..., description="Deployed model version.")


# ---------------------------------------------------------------------------
# Telemetry & Prediction Schemas
# ---------------------------------------------------------------------------

class TelemetrySample(BaseModel):
    """Single raw telemetry observation payload."""

    model_config = ConfigDict(frozen=True)

    temperature: float = Field(
        ...,
        ge=-55.0,
        le=125.0,
        description="Temperature reading in °C (DS18B20 limits: -55°C to 125°C).",
    )
    acc_x: float = Field(
        ...,
        ge=-200.0,
        le=200.0,
        description="X-axis acceleration reading (ADXL345 limit: ±200 m/s²).",
    )
    acc_y: float = Field(
        ...,
        ge=-200.0,
        le=200.0,
        description="Y-axis acceleration reading (ADXL345 limit: ±200 m/s²).",
    )
    acc_z: float = Field(
        ...,
        ge=-200.0,
        le=200.0,
        description="Z-axis acceleration reading (ADXL345 limit: ±200 m/s²).",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Observation UTC timestamp.",
    )

    @field_validator("temperature", "acc_x", "acc_y", "acc_z", mode="after")
    @classmethod
    def validate_finite_floats(cls, value: float) -> float:
        """Validates that numerical values are finite floats (not NaN or Inf)."""
        if not math.isfinite(value):
            raise ValueError("Numeric telemetry values must be finite numbers (not NaN or Inf).")
        return value


class PredictionRequest(BaseModel):
    """Inference request payload containing one or more telemetry samples."""

    model_config = ConfigDict(frozen=True)

    samples: list[TelemetrySample] = Field(
        ...,
        min_length=1,
        description="List of ordered sensor telemetry samples for windowed inference.",
    )


class PredictionResponse(BaseModel):
    """Single window inference prediction response schema."""

    model_config = ConfigDict(frozen=True)

    hybrid_score: float = Field(
        ..., description="Final multi-paradigm composite anomaly score."
    )
    eilof_score: float = Field(
        ..., description="Density-based Local Outlier Factor score from EILOF."
    )
    kan_ad_score: float = Field(
        ..., description="Fused neural reconstruction score from dual-channel KAN-AD."
    )
    vibration_score: float = Field(
        ..., description="Reconstruction error from vibration KAN-AD model."
    )
    temperature_score: float = Field(
        ..., description="Reconstruction error from thermal KAN-AD model."
    )
    health_status: Literal["HEALTHY", "WARNING", "CRITICAL"] = Field(
        ..., description="Categorical operational health classification."
    )
    timestamp: datetime = Field(
        ..., description="UTC timestamp anchored to the evaluation window."
    )
    model_version: str = Field(
        ..., description="Version of the model pipeline used for inference."
    )
