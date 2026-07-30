"""Hybrid Score Fusion Engine for AirCompressorAI.

Combines density-based anomaly scores (EILOF) and neural reconstruction/memory scores
(MtsCID) into a unified machine health score and classifies operational status.

Mathematical Formulation:
    1. Hybrid Paradigm Fusion:
       S_hybrid(i) = gamma * S_EILOF(i) + delta * S_MtsCID(i)

    2. Health Classification:
       Status(i) = "CRITICAL" if S_hybrid(i) >= tau_critical
                   "WARNING"  if tau_warning <= S_hybrid(i) < tau_critical
                   "HEALTHY"  if S_hybrid(i) < tau_warning
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from training.adapters.eilof_adapter import EILOFResult
from training.adapters.mtscid_adapter import MtsCIDResult
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class FusionError(Exception):
    """Base exception for fusion engine operations."""


class AlignmentError(FusionError):
    """Raised when EILOF and MtsCID result arrays are mismatched in size or alignment."""


class InvalidWeightError(FusionError):
    """Raised when fusion weights are non-positive or invalid."""


class InvalidThresholdError(FusionError):
    """Raised when health classification thresholds are invalid or unordered."""


# ---------------------------------------------------------------------------
# Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FusionResult:
    """Immutable container for hybrid fusion output and machine health classification.

    Attributes:
        hybrid_scores: Composite machine anomaly score array. Shape: (num_windows,).
        mtscid_scores: MtsCID anomaly score array. Shape: (num_windows,).
        health_status: 1-D string array of health states ('HEALTHY', 'WARNING', 'CRITICAL').
        timestamps: Timestamps matching the window indices. Shape: (num_windows,).
        window_indices: Integer window indices. Shape: (num_windows,).
    """

    hybrid_scores: np.ndarray
    mtscid_scores: np.ndarray
    health_status: np.ndarray
    timestamps: np.ndarray
    window_indices: np.ndarray


# ---------------------------------------------------------------------------
# Fusion Engine
# ---------------------------------------------------------------------------

class HybridFusionEngine:
    """Engine to perform score fusion across multi-paradigm anomaly detection models."""

    def __init__(
        self,
        gamma: Optional[float] = None,
        delta: Optional[float] = None,
        warning_threshold: Optional[float] = None,
        critical_threshold: Optional[float] = None,
    ) -> None:
        """Initializes HybridFusionEngine with weights and health thresholds.

        Reads from config settings if parameters are omitted.

        Args:
            gamma: Weight for EILOF score in hybrid fusion.
            delta: Weight for MtsCID score in hybrid fusion.
            warning_threshold: Hybrid score lower limit for 'WARNING' state.
            critical_threshold: Hybrid score lower limit for 'CRITICAL' state.
        """
        tr = getattr(config, "training", None)

        # Load Hybrid paradigm weights (gamma, delta)
        raw_gamma = gamma if gamma is not None else getattr(tr, "fusion_eilof_weight", 0.5) if tr else 0.5
        raw_delta = (
            delta
            if delta is not None
            else (getattr(tr, "fusion_mtscid_weight", None) or getattr(tr, "fusion_kan_ad_weight", 0.5))
            if tr
            else 0.5
        )

        # Load inference health thresholds from config
        inf_cfg = getattr(config, "inference", None)
        thresholds_cfg = getattr(inf_cfg, "thresholds", None) if inf_cfg else None

        self.warning_threshold: float = float(
            warning_threshold
            if warning_threshold is not None
            else (getattr(thresholds_cfg, "warning", 1.5) if thresholds_cfg else 1.5)
        )
        self.critical_threshold: float = float(
            critical_threshold
            if critical_threshold is not None
            else (getattr(thresholds_cfg, "critical", 3.0) if thresholds_cfg else 3.0)
        )

        self.gamma, self.delta = self._normalize_weights(raw_gamma, raw_delta, "Hybrid (gamma, delta)")

        self._validate_thresholds()

        logger.debug(
            f"HybridFusionEngine initialized. "
            f"Hybrid weights: gamma={self.gamma:.4f}, delta={self.delta:.4f} | "
            f"Thresholds: warning={self.warning_threshold}, critical={self.critical_threshold}."
        )

    def fuse(
        self,
        eilof_result: EILOFResult,
        mtscid_result: MtsCIDResult,
    ) -> FusionResult:
        """Executes full score fusion and health classification.

        Args:
            eilof_result: Output container from EILOFAdapter.
            mtscid_result: Output container from MtsCIDAdapter.

        Returns:
            FusionResult containing fused scores and health status array.

        Raises:
            AlignmentError: If inputs are mismatched in length, timestamps, or values.
        """
        logger.info("Starting multi-paradigm score fusion...")
        self._validate_alignment(eilof_result, mtscid_result)

        # Step 1: Hybrid Paradigm Fusion
        hybrid_scores = self.combine_hybrid_scores(
            eilof_scores=eilof_result.scores,
            mtscid_scores=mtscid_result.scores,
        )
        logger.info("Hybrid multi-paradigm score fusion complete.")

        # Step 2: Operational Health Status Classification
        health_status = self.classify_health(hybrid_scores)
        logger.info("Operational health classification complete.")

        healthy_cnt = int(np.sum(health_status == "HEALTHY"))
        warning_cnt = int(np.sum(health_status == "WARNING"))
        critical_cnt = int(np.sum(health_status == "CRITICAL"))

        logger.info(
            f"Fusion summary ({len(hybrid_scores)} windows): "
            f"HEALTHY={healthy_cnt}, WARNING={warning_cnt}, CRITICAL={critical_cnt}."
        )

        return FusionResult(
            hybrid_scores=hybrid_scores,
            mtscid_scores=mtscid_result.scores,
            health_status=health_status,
            timestamps=eilof_result.timestamps,
            window_indices=eilof_result.window_indices,
        )

    def combine_hybrid_scores(
        self,
        eilof_scores: np.ndarray,
        mtscid_scores: np.ndarray,
    ) -> np.ndarray:
        """Combines density LOF score and neural MtsCID score.

        Equation: S_hybrid = gamma * S_EILOF + delta * S_MtsCID

        Args:
            eilof_scores: EILOF Local Outlier Factor scores.
            mtscid_scores: MtsCID anomaly scores.

        Returns:
            1-D float32 array of composite hybrid scores.
        """
        hybrid_fused = (self.gamma * eilof_scores) + (self.delta * mtscid_scores)
        return hybrid_fused.astype(np.float32)

    def classify_health(self, hybrid_scores: np.ndarray) -> np.ndarray:
        """Maps continuous hybrid anomaly scores into discrete operational health states.

        Args:
            hybrid_scores: 1-D array of hybrid anomaly scores.

        Returns:
            1-D string NumPy array of health labels ('HEALTHY', 'WARNING', 'CRITICAL').
        """
        status = np.full(hybrid_scores.shape, "HEALTHY", dtype=object)

        warning_mask = (hybrid_scores >= self.warning_threshold) & (
            hybrid_scores < self.critical_threshold
        )
        critical_mask = hybrid_scores >= self.critical_threshold

        status[warning_mask] = "WARNING"
        status[critical_mask] = "CRITICAL"

        return status

    # ------------------------------------------------------------------
    # Private Validation Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_weights(
        w1: float,
        w2: float,
        weight_name: str,
    ) -> tuple[float, float]:
        """Validates and normalizes weight pairs to sum to 1.0."""
        if w1 < 0.0 or w2 < 0.0:
            raise InvalidWeightError(
                f"Weights for {weight_name} must be non-negative. Got ({w1}, {w2})."
            )

        total = w1 + w2
        if total <= 0.0:
            raise InvalidWeightError(
                f"Sum of weights for {weight_name} must be > 0. Got total {total}."
            )

        norm_w1 = float(w1 / total)
        norm_w2 = float(w2 / total)
        return norm_w1, norm_w2

    def _validate_thresholds(self) -> None:
        """Ensures health thresholds are positive and strictly ordered."""
        if self.warning_threshold <= 0.0 or self.critical_threshold <= 0.0:
            raise InvalidThresholdError("Health thresholds must be positive values.")

        if self.warning_threshold >= self.critical_threshold:
            raise InvalidThresholdError(
                f"Warning threshold ({self.warning_threshold}) must be strictly less "
                f"than critical threshold ({self.critical_threshold})."
            )

    @staticmethod
    def _validate_alignment(
        eilof_res: EILOFResult,
        mtscid_res: MtsCIDResult,
    ) -> None:
        """Validates length, finite values, and timestamp alignment between model outputs."""
        if len(eilof_res.scores) != len(mtscid_res.scores):
            raise AlignmentError(
                f"Window count mismatch between models: EILOF has {len(eilof_res.scores)} "
                f"windows, MtsCID has {len(mtscid_res.scores)} windows."
            )

        if not np.all(np.isfinite(eilof_res.scores)):
            raise AlignmentError("EILOF scores contain NaN or infinite values.")

        if not np.all(np.isfinite(mtscid_res.scores)):
            raise AlignmentError("MtsCID scores contain NaN or infinite values.")

        if not np.array_equal(eilof_res.timestamps, mtscid_res.timestamps):
            raise AlignmentError(
                "Timestamp arrays between EILOFResult and MtsCIDResult are not aligned."
            )
