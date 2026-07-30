"""FastAPI REST API Routes for AirCompressorAI.

Exposes HTTP REST endpoints for real-time model inference, health monitoring,
system status, and administrative model lifecycle management.

Contains zero machine learning or preprocessing code — all model interactions
are routed through ModelManager via Dependency Injection.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import get_api_logger, get_model_manager, get_settings
from api.schemas import (
    HealthResponse,
    LatestStatusResponse,
    PredictionRequest,
    PredictionResponse,
)
from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.windowing import SlidingWindowGenerator, WindowedData
from training.model_manager import MachineHealthPrediction, ModelManager, ModelManagerError
from utils.config_loader import ConfigLoader

# Global router initialization
router = APIRouter()
_START_TIME: float = time.time()
_LATEST_PREDICTION_CACHE: dict[str, Any] = {
    "machine_state": "HEALTHY",
    "last_prediction_time": datetime.now(timezone.utc),
    "hybrid_score": 0.0,
}


# ---------------------------------------------------------------------------
# Public Endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/",
    summary="API Root Information",
    tags=["General"],
)
def read_root(
    settings: ConfigLoader = Depends(get_settings),
) -> dict[str, str]:
    """Returns basic API metadata and documentation pointers."""
    return {
        "name": getattr(settings.project, "name", "AirCompressorAI"),
        "status": "running",
        "version": getattr(settings.environment, "version", "1.0.0"),
        "docs_url": "/docs",
    }


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System Health Probing",
    tags=["Monitoring"],
)
def health_check(
    model_manager: ModelManager = Depends(get_model_manager),
    settings: ConfigLoader = Depends(get_settings),
) -> HealthResponse:
    """Probes operational health of the API service and loaded AI models.

    Raises:
        HTTPException (503): If models fail verification check.
    """
    uptime = round(time.time() - _START_TIME, 2)
    is_healthy = model_manager._is_loaded and model_manager.verify()

    if not is_healthy:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model pipeline verification failed.",
        )

    return HealthResponse(
        status="healthy",
        version=getattr(settings.environment, "version", "1.0.0"),
        uptime_seconds=uptime,
    )


@router.post(
    "/predict",
    response_model=list[PredictionResponse],
    summary="Run Windowed Telemetry Anomaly Detection",
    tags=["Inference"],
    responses={
        200: {"description": "Inference completed successfully."},
        400: {"description": "Insufficient samples for windowing."},
        422: {"description": "Validation error in telemetry payload."},
        500: {"description": "Internal model execution failure."},
        503: {"description": "Model engine unavailable."},
    },
)
def predict_telemetry(
    request: PredictionRequest,
    model_manager: ModelManager = Depends(get_model_manager),
    logger: logging.Logger = Depends(get_api_logger),
) -> list[PredictionResponse]:
    """Processes sensor telemetry samples, generates windows, and returns predictions."""
    start_time = time.perf_counter()
    logger.info(f"Received inference request with {len(request.samples)} telemetry samples.")

    # 1. Convert payload samples to pandas DataFrame
    raw_data = [sample.model_dump() for sample in request.samples]
    df = pd.DataFrame(raw_data)
    df["id"] = range(1, len(df) + 1)

    # 2. Feature Engineering & Window Generation
    try:
        engineer = FeatureEngineer()
        df_engineered = engineer.compute_features(df)

        window_gen = SlidingWindowGenerator()
        windowed_data: WindowedData = window_gen.generate_windows(df_engineered)
    except Exception as err:
        msg = f"Failed to preprocess inference payload into windows: {err}"
        logger.error(msg)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=msg,
        ) from err

    # 3. Model Normalization & Multi-Model Inference
    try:
        scaled_data = model_manager.scaler.transform(windowed_data)
        prediction: MachineHealthPrediction = model_manager.predict(scaled_data)

        # Also obtain intermediate scores for detailed response breakdown
        eilof_res = model_manager.eilof_adapter.predict(scaled_data)
        kan_res = model_manager.kan_ad_adapter.predict(scaled_data)
    except ModelManagerError as err:
        msg = f"Model execution error during inference: {err}"
        logger.error(msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=msg,
        ) from err

    # 4. Construct Response DTOs
    responses: list[PredictionResponse] = []
    num_windows = len(prediction.hybrid_score)

    for i in range(num_windows):
        ts_val = prediction.timestamps[i]
        ts_dt = pd.to_datetime(ts_val).to_pydatetime()
        if ts_dt.tzinfo is None:
            ts_dt = ts_dt.replace(tzinfo=timezone.utc)

        item = PredictionResponse(
            hybrid_score=float(prediction.hybrid_score[i]),
            eilof_score=float(eilof_res.scores[i]),
            kan_ad_score=float(prediction.kan_score[i]),
            vibration_score=float(kan_res.vibration_scores[i]),
            temperature_score=float(kan_res.temperature_scores[i]),
            health_status=str(prediction.health_status[i]),
            timestamp=ts_dt,
            model_version=prediction.model_version,
        )
        responses.append(item)

    # Update latest status cache
    if num_windows > 0:
        _LATEST_PREDICTION_CACHE["machine_state"] = responses[-1].health_status
        _LATEST_PREDICTION_CACHE["last_prediction_time"] = responses[-1].timestamp
        _LATEST_PREDICTION_CACHE["hybrid_score"] = responses[-1].hybrid_score

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    logger.info(
        f"Inference complete: {num_windows} windows evaluated in {elapsed_ms}ms. "
        f"Latest state: {_LATEST_PREDICTION_CACHE['machine_state']}."
    )

    return responses


@router.get(
    "/latest-status",
    response_model=LatestStatusResponse,
    summary="Get Latest Machine Health Status",
    tags=["Monitoring"],
)
def get_latest_status(
    model_manager: ModelManager = Depends(get_model_manager),
) -> LatestStatusResponse:
    """Returns the most recent operational state and anomaly score."""
    return LatestStatusResponse(
        machine_state=_LATEST_PREDICTION_CACHE["machine_state"],
        last_prediction_time=_LATEST_PREDICTION_CACHE["last_prediction_time"],
        hybrid_score=_LATEST_PREDICTION_CACHE["hybrid_score"],
        model_version=model_manager._model_version,
    )


# ---------------------------------------------------------------------------
# Admin Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/admin/reload-models",
    summary="Hot Reload Model Artifacts",
    tags=["Admin"],
)
def reload_models(
    model_manager: ModelManager = Depends(get_model_manager),
    logger: logging.Logger = Depends(get_api_logger),
) -> dict[str, str]:
    """Hot-reloads trained model artifacts from disk without process restart."""
    logger.info("Admin endpoint triggered model hot reload...")
    try:
        model_manager.reload()
        return {"message": "Model artifacts successfully reloaded in memory."}
    except Exception as err:
        msg = f"Hot model reload failed: {err}"
        logger.error(msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=msg,
        ) from err


@router.get(
    "/admin/model-info",
    summary="Get Detailed Model Metadata",
    tags=["Admin"],
)
def get_model_info(
    model_manager: ModelManager = Depends(get_model_manager),
) -> dict[str, Any]:
    """Returns detailed metadata, weights, and file paths for all managed artifacts."""
    return model_manager.get_metadata()
