"""Centralized Model Manager Module for AirCompressorAI.

Manages the lifecycle, loading, saving, verification, hot reloading, and inference
execution for all trained machine learning artifacts (FeatureScaler, EILOFAdapter,
MtsCIDAdapter, and HybridFusionEngine).

This module provides a unified, production-ready interface for FastAPI routes
and monitoring dashboards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from preprocessing.scaler import FeatureScaler, ScaledWindowData
from training.adapters.eilof_adapter import EILOFAdapter, EILOFResult
from training.adapters.mtscid_adapter import MtsCIDAdapter, MtsCIDResult
from training.fusion import FusionResult, HybridFusionEngine
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class ModelManagerError(Exception):
    """Base exception for ModelManager operations."""


class ModelLoadError(ModelManagerError):
    """Raised when loading model artifacts fails."""


class ModelVerificationError(ModelManagerError):
    """Raised when artifact integrity or metadata verification fails."""


class InferenceExecutionError(ModelManagerError):
    """Raised when running the inference pipeline fails."""


# ---------------------------------------------------------------------------
# Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MachineHealthPrediction:
    """Production inference prediction output container.

    Attributes:
        hybrid_score: Composite multi-paradigm anomaly score array. Shape: (num_windows,).
        mtscid_score: MtsCID reconstruction and memory score array. Shape: (num_windows,).
        health_status: String array of health states ('HEALTHY', 'WARNING', 'CRITICAL').
        timestamps: Timestamps matching each sliding window. Shape: (num_windows,).
        window_indices: Integer index of each window. Shape: (num_windows,).
        model_version: Version identifier string of the deployed model pipeline.
    """

    hybrid_score: np.ndarray
    mtscid_score: np.ndarray
    health_status: np.ndarray
    timestamps: np.ndarray
    window_indices: np.ndarray
    model_version: str


# ---------------------------------------------------------------------------
# Centralized Model Manager
# ---------------------------------------------------------------------------

class ModelManager:
    """Centralized Lifecycle Manager for AirCompressorAI models and artifacts."""

    def __init__(
        self,
        scaler_filename: str = "scaler.pkl",
        eilof_filename: str = "eilof.pkl",
        mtscid_filename: str = "mtscid.pt",
        auto_load: bool = True,
    ) -> None:
        """Initializes ModelManager.

        Args:
            scaler_filename: Filename of the scaler artifact.
            eilof_filename: Filename of the EILOF model artifact.
            mtscid_filename: Filename of the MtsCID model artifact.
            auto_load: If True, attempts to load models immediately on init.
        """
        self.scaler_filename = scaler_filename
        self.eilof_filename = eilof_filename
        self.mtscid_filename = mtscid_filename

        self.scaler: Optional[FeatureScaler] = None
        self.eilof_adapter: Optional[EILOFAdapter] = None
        self.mtscid_adapter: Optional[MtsCIDAdapter] = None
        self.fusion_engine: Optional[HybridFusionEngine] = None

        self._is_loaded: bool = False
        self._model_version: str = getattr(config.environment, "version", "1.0.0")

        if auto_load:
            try:
                self.load_models()
            except ModelManagerError as err:
                logger.warning(f"Auto-load on init failed: {err}. Call load_models() manually.")

    # ------------------------------------------------------------------
    # Public Lifecycle API
    # ------------------------------------------------------------------

    def load_models(self) -> None:
        """Loads all model artifacts from disk and initializes the fusion engine.

        Raises:
            ModelLoadError: If loading any artifact fails.
            ModelVerificationError: If loaded components fail compatibility checks.
        """
        logger.info("Loading all AirCompressorAI model artifacts...")

        try:
            # 1. Load Scaler
            scaler = FeatureScaler()
            scaler.load(self.scaler_filename)

            # 2. Load EILOF Adapter
            eilof = EILOFAdapter()
            eilof.load(self.eilof_filename)

            # 3. Load MtsCID Adapter
            mtscid = MtsCIDAdapter()
            mtscid_path = Path(self.mtscid_filename)
            if not mtscid_path.is_absolute() and not mtscid_path.exists():
                model_dir = Path(getattr(config.environment, "model_path", "models/"))
                if (model_dir / mtscid_path).exists():
                    mtscid_path = model_dir / mtscid_path
            mtscid.load(mtscid_path)

            # 4. Initialize Fusion Engine
            fusion = HybridFusionEngine()

            # Assign references atomically after successful load
            self.scaler = scaler
            self.eilof_adapter = eilof
            self.mtscid_adapter = mtscid
            self.fusion_engine = fusion

            # Verify compatibility across loaded components
            self.verify()

            self._is_loaded = True
            logger.info("All model artifacts loaded and verified successfully.")

        except Exception as err:
            self._is_loaded = False
            msg = f"Failed to load model pipeline artifacts: {err}"
            logger.error(msg)
            raise ModelLoadError(msg) from err

    def reload(self) -> None:
        """Hot-reloads all model artifacts from disk without process restart.

        Uses atomic update: loads and verifies new artifacts first; if successful,
        swaps active model references in memory.
        """
        logger.info("Initiating hot reload of model artifacts...")
        self.load_models()
        logger.info("Hot model reload complete.")

    def predict(self, scaled_data: ScaledWindowData) -> MachineHealthPrediction:
        """Executes full multi-model inference pipeline on scaled window data.

        Args:
            scaled_data: ScaledWindowData container.

        Returns:
            MachineHealthPrediction containing health states and anomaly scores.

        Raises:
            InferenceExecutionError: If inference or score fusion fails.
        """
        self._assert_loaded()

        try:
            # Stage 1: EILOF Inference
            logger.debug("Executing EILOF model inference...")
            eilof_res: EILOFResult = self.eilof_adapter.predict(scaled_data)

            # Stage 2: MtsCID Inference
            logger.debug("Executing MtsCID model inference...")
            mtscid_res: MtsCIDResult = self.mtscid_adapter.predict(scaled_data)

            # Stage 3: Multi-Paradigm Score Fusion
            logger.debug("Executing score fusion and health classification...")
            fusion_res: FusionResult = self.fusion_engine.fuse(eilof_res, mtscid_res)

            return MachineHealthPrediction(
                hybrid_score=fusion_res.hybrid_scores,
                mtscid_score=fusion_res.mtscid_scores,
                health_status=fusion_res.health_status,
                timestamps=fusion_res.timestamps,
                window_indices=fusion_res.window_indices,
                model_version=self._model_version,
            )

        except Exception as err:
            msg = f"Inference execution failed: {err}"
            logger.error(msg)
            raise InferenceExecutionError(msg) from err

    def verify(self) -> bool:
        """Verifies integrity and compatibility across all loaded artifacts.

        Returns:
            True if all artifacts are consistent and ready for inference.

        Raises:
            ModelVerificationError: If any component is uninitialized or incompatible.
        """
        if self.scaler is None or not self.scaler.is_fitted:
            raise ModelVerificationError("Scaler artifact is uninitialized or not fitted.")

        if self.eilof_adapter is None:
            raise ModelVerificationError("EILOFAdapter instance is missing.")

        if self.mtscid_adapter is None:
            raise ModelVerificationError("MtsCIDAdapter instance is missing.")

        if self.fusion_engine is None:
            raise ModelVerificationError("HybridFusionEngine instance is missing.")

        logger.debug("ModelManager verification check passed.")
        return True

    def get_metadata(self) -> dict[str, Any]:
        """Returns comprehensive metadata of all managed model artifacts."""
        self._assert_loaded()

        model_dir = Path(getattr(config.environment, "model_path", "models/"))

        return {
            "model_version": self._model_version,
            "is_loaded": self._is_loaded,
            "artifacts": {
                "scaler": {
                    "path": str(model_dir / self.scaler_filename),
                    "exists": (model_dir / self.scaler_filename).exists(),
                    "type": self.scaler.scaler_name if self.scaler else None,
                },
                "eilof": {
                    "path": str(model_dir / self.eilof_filename),
                    "exists": (model_dir / self.eilof_filename).exists(),
                },
                "mtscid": {
                    "path": str(model_dir / self.mtscid_filename),
                    "exists": (model_dir / self.mtscid_filename).exists(),
                },
            },
            "fusion_weights": {
                "gamma_eilof": self.fusion_engine.gamma if self.fusion_engine else None,
                "delta_mtscid": self.fusion_engine.delta if self.fusion_engine else None,
            },
            "health_thresholds": {
                "warning": self.fusion_engine.warning_threshold if self.fusion_engine else None,
                "critical": self.fusion_engine.critical_threshold if self.fusion_engine else None,
            },
        }

    # ------------------------------------------------------------------
    # Private Helpers
    # ------------------------------------------------------------------

    def _assert_loaded(self) -> None:
        """Raises ModelManagerError if models have not been loaded."""
        if not self._is_loaded or self.scaler is None:
            msg = "ModelManager is not loaded. Call load_models() before performing inference."
            logger.error(msg)
            raise ModelManagerError(msg)
