"""EILOF Adapter for AirCompressorAI.

Wraps the official Lucchh/eilof package (pip install eilof) without exposing
any repository-specific API to the rest of the project. Translates
ScaledWindowData into the 2-D input format required by EILOF and provides a
stable interface for trainer.py and fusion.py.

Official repository: https://github.com/Lucchh/eilof
Installation:        pip install eilof

EILOF label convention (differs from sklearn):
    1 = outlier (anomaly)
    0 = inlier  (normal)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from preprocessing.scaler import ScaledWindowData
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class EILOFAdapterError(Exception):
    """Base exception for EILOF adapter operations."""


class EILOFImportError(EILOFAdapterError):
    """Raised when the eilof package is not installed."""


class EILOFNotFittedError(EILOFAdapterError):
    """Raised when predict() or save() is called before fit()."""


class EILOFArtifactError(EILOFAdapterError):
    """Raised when serialization or deserialization of the model fails."""


# ---------------------------------------------------------------------------
# Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EILOFResult:
    """Immutable container for EILOF anomaly detection output.

    Label Convention (EILOF native):
        1 = outlier (anomaly)
        0 = inlier  (normal)

    Score Convention (project-wide):
        Higher score = more anomalous.
        LOF >= 1.0 indicates the anomalous region.

    Attributes:
        scores: Raw LOF scores per window. Shape: (num_windows,).
        labels: Binary anomaly labels per window (1=anomaly, 0=normal).
            Shape: (num_windows,).
        timestamps: Timestamps anchored to the last row of each window.
            Shape: (num_windows,).
        window_indices: Integer index of each window in the original tensor.
            Shape: (num_windows,).
    """

    scores: np.ndarray
    labels: np.ndarray
    timestamps: np.ndarray
    window_indices: np.ndarray


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class EILOFAdapter:
    """Adapter wrapping the official Lucchh/eilof package for AirCompressorAI.

    Responsibilities:
        - Import verification for the eilof package.
        - Input format conversion: (N, W, F) → (N, W×F).
        - Calling official EILOF API methods.
        - Externalizing model serialization via joblib.
        - Translating results into EILOFResult dataclass.

    Never exposes eilof-specific types outside this class.
    """

    def __init__(
        self,
        k: Optional[int] = None,
        threshold: float = 95.0,
    ) -> None:
        """Initializes EILOFAdapter.

        Args:
            k: Number of nearest neighbors for LOF computation.
                Reads from config.training.eilof_k if None. Defaults to 20.
            threshold: Percentile threshold for predict_labels().
                Points with LOF score above this percentile are labelled as outliers.
                Range: (0, 100]. Defaults to 95.0.

        Raises:
            EILOFImportError: If the eilof package is not installed.
        """
        self._verify_eilof_installed()

        self._k: int = int(
            k if k is not None
            else getattr(config.training, "eilof_k", 20)
        )
        self._threshold: float = float(threshold)
        self._model: object = None
        self._is_fitted: bool = False

        logger.debug(
            f"EILOFAdapter initialized. k={self._k}, threshold={self._threshold}."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, scaled_data: ScaledWindowData) -> None:
        """Fits the EILOF model on the reference (training) window matrix.

        Flattens windows from (N, W, F) to (N, W×F) and calls
        the official EILOF.fit(data) method.

        Args:
            scaled_data: Scaled training windows from FeatureScaler.

        Raises:
            EILOFAdapterError: If fitting fails for any reason.
        """
        from eilof import EILOF  # type: ignore  # noqa: PLC0415

        flat_matrix = self._prepare_input(scaled_data)

        logger.info(
            f"Fitting EILOF (k={self._k}) on reference matrix "
            f"of shape {flat_matrix.shape} "
            f"({scaled_data.number_of_windows} windows, "
            f"flattened feature dim={flat_matrix.shape[1]})."
        )

        try:
            self._model = EILOF(k=self._k)
            self._model.fit(flat_matrix)
            self._is_fitted = True
            logger.info("EILOF fitting complete.")
        except Exception as err:
            msg = f"EILOF fit() failed: {err}"
            logger.error(msg)
            raise EILOFAdapterError(msg) from err

    def predict(self, scaled_data: ScaledWindowData) -> EILOFResult:
        """Scores windows using batch LOF without mutating the fitted model.

        Uses the eilof utility function local_outlier_factor() for stateless
        batch inference. The fitted model state is NOT modified by this call,
        making it safe to call repeatedly on different inference batches.

        Args:
            scaled_data: Scaled windows to evaluate.

        Returns:
            EILOFResult with LOF scores and anomaly labels.

        Raises:
            EILOFNotFittedError: If called before fit().
            EILOFAdapterError: If scoring fails.
        """
        from eilof import local_outlier_factor  # type: ignore  # noqa: PLC0415

        self._assert_fitted()

        flat_matrix = self._prepare_input(scaled_data)

        logger.info(
            f"Running EILOF batch inference on "
            f"{scaled_data.number_of_windows} windows "
            f"(shape={flat_matrix.shape})."
        )

        try:
            # local_outlier_factor returns raw LOF scores (float array)
            # LOF > 1.0 indicates the anomalous density region
            lof_scores: np.ndarray = local_outlier_factor(
                flat_matrix, self._k
            ).astype(np.float32)
        except Exception as err:
            msg = f"EILOF local_outlier_factor() failed during predict: {err}"
            logger.error(msg)
            raise EILOFAdapterError(msg) from err

        labels = self._scores_to_labels(lof_scores)

        anomaly_count = int(np.sum(labels == 1))
        logger.info(
            f"EILOF batch inference complete. "
            f"Anomalies: {anomaly_count} / {scaled_data.number_of_windows} windows."
        )

        return EILOFResult(
            scores=lof_scores,
            labels=labels,
            timestamps=scaled_data.timestamps,
            window_indices=np.arange(scaled_data.number_of_windows, dtype=np.int64),
        )

    def partial_fit(self, scaled_data: ScaledWindowData) -> EILOFResult:
        """Incrementally updates the fitted EILOF model with new streaming windows.

        Wraps the official EILOF.update(new_points) method. Designed for
        real-time inference where new sensor windows arrive from Supabase
        continuously. The model state IS updated — new points are added to the
        reference set and LOF scores are recalculated for all data.

        Args:
            scaled_data: New scaled windows from the latest Supabase polling cycle.

        Returns:
            EILOFResult with updated LOF scores for the entire dataset
            (reference + all incrementally added points).

        Raises:
            EILOFNotFittedError: If called before fit().
            EILOFAdapterError: If the incremental update fails.
        """
        self._assert_fitted()

        flat_matrix = self._prepare_input(scaled_data)

        logger.info(
            f"EILOF incremental update (partial_fit) with "
            f"{scaled_data.number_of_windows} new windows "
            f"(shape={flat_matrix.shape})."
        )

        try:
            # update() returns updated LOF scores for the ENTIRE dataset
            # (reference + all previously added + new_points)
            updated_scores: np.ndarray = self._model.update(flat_matrix)
        except Exception as err:
            msg = f"EILOF update() failed during partial_fit: {err}"
            logger.error(msg)
            raise EILOFAdapterError(msg) from err

        # update() returns scores for all data; extract only the new window scores
        # (last N entries correspond to the newly added batch)
        n_new = scaled_data.number_of_windows
        new_scores = np.array(updated_scores[-n_new:], dtype=np.float32)
        labels = self._scores_to_labels(new_scores)

        anomaly_count = int(np.sum(labels == 1))
        logger.info(
            f"EILOF partial_fit complete. "
            f"Anomalies in new batch: {anomaly_count} / {n_new} windows."
        )

        return EILOFResult(
            scores=new_scores,
            labels=labels,
            timestamps=scaled_data.timestamps,
            window_indices=np.arange(n_new, dtype=np.int64),
        )

    def save(self, filename: Optional[str] = None) -> Path:
        """Serializes the fitted EILOF model to disk using joblib.

        EILOF has no native save() method. joblib.dump() is used externally
        to persist the entire fitted EILOF object (including its internal
        reference dataset and k-NN graph).

        Args:
            filename: Override artifact filename. Defaults to 'eilof.pkl'.

        Returns:
            Absolute Path where the artifact was saved.

        Raises:
            EILOFNotFittedError: If model has not been fitted.
            EILOFArtifactError: If the disk write fails.
        """
        self._assert_fitted()

        artifact_path = self._resolve_artifact_path(filename or "eilof.pkl")

        try:
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self._model, artifact_path)
            logger.info(f"EILOF model artifact saved to '{artifact_path}'.")
        except (OSError, PermissionError) as err:
            msg = f"Failed to save EILOF artifact to '{artifact_path}': {err}"
            logger.error(msg)
            raise EILOFArtifactError(msg) from err

        return artifact_path

    def load(self, filename: Optional[str] = None) -> None:
        """Deserializes a previously saved EILOF model from disk.

        After loading, the adapter is immediately ready for predict() and
        partial_fit() calls without re-fitting.

        Args:
            filename: Override artifact filename. Defaults to 'eilof.pkl'.

        Raises:
            EILOFArtifactError: If the artifact is missing or loading fails.
        """
        artifact_path = self._resolve_artifact_path(filename or "eilof.pkl")

        if not artifact_path.exists():
            msg = f"EILOF artifact not found at '{artifact_path}'."
            logger.error(msg)
            raise EILOFArtifactError(msg)

        try:
            self._model = joblib.load(artifact_path)
            self._is_fitted = True
            logger.info(f"EILOF model artifact loaded from '{artifact_path}'.")
        except Exception as err:
            msg = f"Failed to deserialize EILOF artifact from '{artifact_path}': {err}"
            logger.error(msg)
            raise EILOFArtifactError(msg) from err

    # ------------------------------------------------------------------
    # Private Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _verify_eilof_installed() -> None:
        """Verifies the eilof package is importable.

        Raises:
            EILOFImportError: If eilof is not installed.
        """
        try:
            import eilof  # type: ignore  # noqa: F401, PLC0415
        except ImportError as err:
            msg = (
                "The 'eilof' package is not installed. "
                "Run: pip install eilof"
            )
            raise EILOFImportError(msg) from err

    def _assert_fitted(self) -> None:
        """Raises EILOFNotFittedError if the model has not been fitted.

        Raises:
            EILOFNotFittedError: If fit() has not been called.
        """
        if not self._is_fitted or self._model is None:
            msg = (
                "EILOFAdapter has not been fitted. "
                "Call fit() before predict() or partial_fit()."
            )
            logger.error(msg)
            raise EILOFNotFittedError(msg)

    @staticmethod
    def _prepare_input(scaled_data: ScaledWindowData) -> np.ndarray:
        """Flattens 3-D scaled windows to a 2-D matrix for EILOF.

        EILOF.fit() and EILOF.update() both expect a 2-D array of shape
        (n_samples, n_features). Each window (W, F) is flattened
        row-major to (W×F,).

        Args:
            scaled_data: ScaledWindowData with windows of shape (N, W, F).

        Returns:
            2-D float32 NumPy array of shape (N, W×F).

        Raises:
            EILOFAdapterError: If the windows tensor is invalid.
        """
        windows = scaled_data.scaled_windows

        if windows is None or windows.size == 0:
            raise EILOFAdapterError("scaled_windows is empty or None.")

        if windows.ndim != 3:
            raise EILOFAdapterError(
                f"Expected 3-D windows (N, W, F), got shape {windows.shape}."
            )

        num_windows, window_size, num_features = windows.shape
        flat = windows.reshape(num_windows, window_size * num_features)

        logger.debug(
            f"Flattened (N={num_windows}, W={window_size}, F={num_features}) "
            f"→ (N={num_windows}, W×F={window_size * num_features})."
        )

        return flat.astype(np.float32)

    def _scores_to_labels(self, lof_scores: np.ndarray) -> np.ndarray:
        """Converts raw LOF scores to binary anomaly labels using a percentile threshold.

        Uses the configured threshold percentile to determine the outlier boundary.
        Points with LOF score above the threshold percentile are labelled anomalous.

        EILOF label convention (preserved in output):
            1 = outlier (anomaly)
            0 = inlier  (normal)

        Args:
            lof_scores: 1-D array of raw LOF scores.

        Returns:
            1-D int8 binary array (1=anomaly, 0=normal).
        """
        cutoff = float(np.percentile(lof_scores, self._threshold))
        labels = (lof_scores > cutoff).astype(np.int8)
        logger.debug(
            f"LOF threshold at {self._threshold}th percentile = {cutoff:.4f}. "
            f"Anomaly count: {int(np.sum(labels))} / {len(labels)}."
        )
        return labels

    @staticmethod
    def _resolve_artifact_path(filename: str) -> Path:
        """Resolves the full artifact path from config and filename.

        Args:
            filename: Artifact filename (e.g., 'eilof.pkl').

        Returns:
            Absolute Path for the artifact.
        """
        model_dir = Path(getattr(config.environment, "model_path", "models/"))
        return model_dir / filename
