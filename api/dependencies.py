"""FastAPI Dependency Injection Layer for AirCompressorAI.

Provides thread-safe singleton dependencies (ModelManager, ConfigLoader, Logger)
to FastAPI API routes. Ensures models are loaded exactly once into memory and reused
across concurrent HTTP requests.
"""

from __future__ import annotations

import logging
from typing import Generator

from fastapi import HTTPException, status

from training.model_manager import ModelManager, ModelManagerError
from utils.config_loader import ConfigLoader, config
from utils.logger import get_logger

logger = get_logger(__name__)

# Global singleton storage
_model_manager_instance: ModelManager | None = None


# ---------------------------------------------------------------------------
# Singleton Initializer
# ---------------------------------------------------------------------------

def get_model_manager() -> ModelManager:
    """Provides the singleton ModelManager instance for FastAPI routes.

    Loads model artifacts into memory on first call if not already loaded.

    Returns:
        The singleton ModelManager instance.

    Raises:
        HTTPException (503 Service Unavailable): If model artifacts are missing
            or fail to load.
    """
    global _model_manager_instance

    if _model_manager_instance is None:
        logger.info("Initializing singleton ModelManager for FastAPI service...")
        try:
            _model_manager_instance = ModelManager(auto_load=True)
            if not _model_manager_instance._is_loaded:
                _model_manager_instance.load_models()
        except ModelManagerError as err:
            msg = f"Failed to initialize ModelManager dependency: {err}"
            logger.critical(msg)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"AI Model Service Unavailable: {err}",
            ) from err
        except Exception as err:
            msg = f"Unexpected error loading ModelManager: {err}"
            logger.critical(msg)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to load AI inference engine.",
            ) from err

    return _model_manager_instance


def get_settings() -> ConfigLoader:
    """Provides the application configuration singleton.

    Returns:
        Global ConfigLoader instance.
    """
    return config


def get_api_logger() -> logging.Logger:
    """Provides logger instance for API routes.

    Returns:
        Standard structured Logger instance.
    """
    return logger
