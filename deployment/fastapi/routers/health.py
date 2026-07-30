"""GET /health router for the AirCompressorAI FastAPI backend.

Returns a complete operational snapshot: API liveness, model artifact status,
and background service states. Used by dashboards and monitoring probes.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from deployment.fastapi.dependencies import (
    get_inference_service,
    get_model_manager,
    get_training_service,
    get_uptime,
)
from deployment.fastapi.schemas import (
    HealthResponse,
    ModelArtifactInfo,
    ModelHealthInfo,
    ServiceHealthInfo,
)
from deployment.inference_service import InferenceService
from deployment.training_service import TrainingService
from training.model_manager import ModelManager
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "",
    response_model=HealthResponse,
    summary="System Health Check",
    responses={
        200: {"description": "API, models, and services are operational."},
    },
)
def health_check(
    model_manager: ModelManager = Depends(get_model_manager),
    inference_service: InferenceService = Depends(get_inference_service),
    training_service: TrainingService = Depends(get_training_service),
    uptime: float = Depends(get_uptime),
) -> HealthResponse:
    """Returns the full operational health snapshot of the API.

    Never raises — always returns 200 with an accurate status field
    ('healthy' or 'degraded') so dashboards can surface partial failures
    without triggering Kubernetes/Docker restart loops.
    """
    logger.debug("Health check requested.")

    # Inspect model artifact metadata
    metadata = model_manager.get_metadata() if model_manager._is_loaded else {}
    artifacts = metadata.get("artifacts", {})

    scaler_info = artifacts.get("scaler", {})
    eilof_info = artifacts.get("eilof", {})
    mtscid_info = artifacts.get("mtscid", {})

    model_health = ModelHealthInfo(
        is_loaded=model_manager._is_loaded,
        model_version=model_manager._model_version,
        scaler=ModelArtifactInfo(
            path=scaler_info.get("path", "unknown"),
            exists=scaler_info.get("exists", False),
        ),
        eilof=ModelArtifactInfo(
            path=eilof_info.get("path", "unknown"),
            exists=eilof_info.get("exists", False),
        ),
        mtscid=ModelArtifactInfo(
            path=mtscid_info.get("path", "unknown"),
            exists=mtscid_info.get("exists", False),
        ),
    )

    # Inspect service states
    inference_running = (
        inference_service._thread is not None
        and inference_service._thread.is_alive()
    )
    training_status_val = training_service.get_status().status.value

    service_health = ServiceHealthInfo(
        inference_service_running=inference_running,
        training_service_status=training_status_val,
    )

    overall = "healthy" if model_manager._is_loaded else "degraded"

    return HealthResponse(
        status=overall,
        version=getattr(config.environment, "version", "1.0.0"),
        uptime_seconds=uptime,
        timestamp=datetime.now(timezone.utc),
        model=model_health,
        services=service_health,
    )
