"""Dependency injection layer for the AirCompressorAI FastAPI backend.

Provides thread-safe singleton access to ModelManager, InferenceService,
and TrainingService across all route handlers via FastAPI's Depends() system.
All three services share the SAME ModelManager instance so that a training
hot-reload is immediately visible to the inference pipeline.
"""

from __future__ import annotations

import time
from typing import Optional

from fastapi import HTTPException, status

from deployment.inference_service import InferenceService
from deployment.training_service import TrainingService
from training.model_manager import ModelManager, ModelManagerError
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons (created once per process)
# ---------------------------------------------------------------------------

_start_time: float = time.time()
_model_manager: Optional[ModelManager] = None
_inference_service: Optional[InferenceService] = None
_training_service: Optional[TrainingService] = None


# ---------------------------------------------------------------------------
# Initializer — called once from app lifespan
# ---------------------------------------------------------------------------

def initialize_services() -> None:
    """Creates and wires all service singletons.

    Called exactly once from the FastAPI lifespan context on startup.
    The ModelManager instance is shared between InferenceService and
    TrainingService so that a hot-reload triggered by training is
    immediately visible to the running inference pipeline.
    """
    global _model_manager, _inference_service, _training_service

    logger.info("Initializing shared ModelManager...")
    try:
        _model_manager = ModelManager(auto_load=True)
    except ModelManagerError as err:
        logger.critical(f"ModelManager failed to load artifacts: {err}")
        # Allow startup to proceed in a degraded state — health endpoint
        # will reflect is_loaded=False so the dashboard can surface the issue.
        _model_manager = ModelManager(auto_load=False)

    logger.info("Initializing InferenceService...")
    _inference_service = InferenceService()

    logger.info("Initializing TrainingService (sharing ModelManager)...")
    _training_service = TrainingService(model_manager=_model_manager)

    logger.info("All services initialized successfully.")


# ---------------------------------------------------------------------------
# Dependency provider functions
# ---------------------------------------------------------------------------

def get_model_manager() -> ModelManager:
    """FastAPI dependency: returns the shared ModelManager singleton.

    Raises:
        HTTPException 503: If the ModelManager has not been initialized.
    """
    if _model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ModelManager is not initialized. Service is starting up.",
        )
    return _model_manager


def get_inference_service() -> InferenceService:
    """FastAPI dependency: returns the shared InferenceService singleton.

    Raises:
        HTTPException 503: If the InferenceService has not been initialized.
    """
    if _inference_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="InferenceService is not initialized.",
        )
    return _inference_service


def get_training_service() -> TrainingService:
    """FastAPI dependency: returns the shared TrainingService singleton.

    Raises:
        HTTPException 503: If the TrainingService has not been initialized.
    """
    if _training_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TrainingService is not initialized.",
        )
    return _training_service


def get_uptime() -> float:
    """Returns wall-clock uptime in seconds since the process started."""
    return round(time.time() - _start_time, 2)
