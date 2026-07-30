"""Feature Scaling Module for AirCompressorAI.

Normalizes windowed sensor feature arrays using a configurable scikit-learn scaler.
Handles fit/transform separation to prevent data leakage, and persists the fitted
scaler artifact to disk for reuse during inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from preprocessing.windowing import WindowedData
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)

# Supported scaler type alias
ScalerType = Union[StandardScaler, MinMaxScaler, RobustScaler]

_SUPPORTED_SCALERS: dict[str, type] = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


class ScalerError(Exception):
    """Base exception for feature scaling operations."""

    pass


class ScalerNotFittedError(ScalerError):
    """Raised when transform is called before fit."""

    pass


class InvalidScalerTypeError(ScalerError):
    """Raised when an unsupported scaler type is specified in configuration."""

    pass


class ScalerArtifactError(ScalerError):
    """Raised when saving or loading the scaler artifact fails."""

    pass


@dataclass(frozen=True)
class ScaledWindowData:
    """Immutable container for scaled sliding window output.

    Attributes:
        scaled_windows: Normalized 3-D NumPy array (num_windows, window_size, num_features).
        timestamps: 1-D array of timestamps anchored to the last row of each window.
        feature_names: Ordered list of feature column names.
        window_size: Number of timesteps per window.
        stride: Step size between consecutive windows.
        number_of_windows: Total number of windows.
        scaler_name: Name of the scaler applied (e.g. 'standard', 'minmax', 'robust').
    """

    scaled_windows: np.ndarray
    timestamps: np.ndarray
    feature_names: list[str]
    window_size: int
    stride: int
    number_of_windows: int
    scaler_name: str


class FeatureScaler:
    """Manages fitting, transforming, saving, and loading of feature scalers.

    Operates on WindowedData objects, flattening 3-D windows to 2-D for
    scikit-learn compatibility and restoring the original shape after transformation.
    """

    def __init__(self, scaler_type: str | None = None) -> None:
        """Initializes FeatureScaler.

        Args:
            scaler_type: One of 'standard', 'minmax', or 'robust'. If None,
                reads from config.training.scaler_type.

        Raises:
            InvalidScalerTypeError: If the scaler_type string is not supported.
        """
        raw_type: str = (
            scaler_type
            if scaler_type is not None
            else getattr(config.training, "scaler_type", "standard")
        ).lower()

        if raw_type not in _SUPPORTED_SCALERS:
            msg = (
                f"Unsupported scaler_type '{raw_type}'. "
                f"Supported: {sorted(_SUPPORTED_SCALERS.keys())}."
            )
            logger.error(msg)
            raise InvalidScalerTypeError(msg)

        self._scaler_name: str = raw_type
        self._scaler: ScalerType = _SUPPORTED_SCALERS[raw_type]()
        self._is_fitted: bool = False

        logger.debug(f"FeatureScaler initialized with scaler_type='{self._scaler_name}'.")

    @property
    def scaler_name(self) -> str:
        """Returns the name of the configured scaler."""
        return self._scaler_name

    @property
    def is_fitted(self) -> bool:
        """Returns True if the scaler has been fitted."""
        return self._is_fitted

    def fit(self, windowed_data: WindowedData) -> None:
        """Fits the scaler on the flattened window feature matrix.

        Must be called ONLY on training data to prevent data leakage.

        Args:
            windowed_data: WindowedData object from SlidingWindowGenerator.

        Raises:
            ScalerError: If windows array is empty or has invalid dimensions.
        """
        self._validate_windowed_data(windowed_data)

        windows: np.ndarray = windowed_data.windows
        num_windows, window_size, num_features = windows.shape

        # Flatten: (N, W, F) -> (N*W, F)
        flat_matrix: np.ndarray = windows.reshape(-1, num_features)

        logger.info(
            f"Fitting '{self._scaler_name}' scaler on flattened matrix "
            f"of shape {flat_matrix.shape} ({num_windows} windows × {window_size} steps × {num_features} features)."
        )

        self._scaler.fit(flat_matrix)
        self._is_fitted = True

        logger.info(f"Scaler '{self._scaler_name}' fitting complete.")

    def transform(self, windowed_data: WindowedData) -> ScaledWindowData:
        """Applies the fitted scaler to windowed data.

        Args:
            windowed_data: WindowedData to scale.

        Returns:
            ScaledWindowData with normalized windows.

        Raises:
            ScalerNotFittedError: If called before fit().
            ScalerError: If windows array is invalid.
        """
        if not self._is_fitted:
            msg = "Scaler has not been fitted. Call fit() before transform()."
            logger.error(msg)
            raise ScalerNotFittedError(msg)

        self._validate_windowed_data(windowed_data)

        windows: np.ndarray = windowed_data.windows
        num_windows, window_size, num_features = windows.shape

        # Flatten: (N, W, F) -> (N*W, F)
        flat_matrix: np.ndarray = windows.reshape(-1, num_features)

        logger.info(
            f"Transforming {num_windows} windows using '{self._scaler_name}' scaler."
        )

        scaled_flat: np.ndarray = self._scaler.transform(flat_matrix).astype(np.float32)

        # Restore original shape: (N*W, F) -> (N, W, F)
        scaled_windows: np.ndarray = scaled_flat.reshape(num_windows, window_size, num_features)

        logger.info(
            f"Scaling complete. Scaled tensor shape: {scaled_windows.shape}."
        )

        return ScaledWindowData(
            scaled_windows=scaled_windows,
            timestamps=windowed_data.timestamps,
            feature_names=windowed_data.feature_names,
            window_size=windowed_data.window_size,
            stride=windowed_data.stride,
            number_of_windows=windowed_data.number_of_windows,
            scaler_name=self._scaler_name,
        )

    def fit_transform(self, windowed_data: WindowedData) -> ScaledWindowData:
        """Fits the scaler and transforms the windowed data in one step.

        Use ONLY on training data.

        Args:
            windowed_data: Training WindowedData.

        Returns:
            ScaledWindowData with normalized windows.
        """
        self.fit(windowed_data)
        return self.transform(windowed_data)

    def inverse_transform(self, scaled_windows: np.ndarray) -> np.ndarray:
        """Reverses the scaling transformation.

        Args:
            scaled_windows: NumPy array of shape (N, W, F) or (N*W, F).

        Returns:
            Array in original unscaled feature space, same shape as input.

        Raises:
            ScalerNotFittedError: If called before fit().
        """
        if not self._is_fitted:
            msg = "Scaler has not been fitted. Call fit() before inverse_transform()."
            logger.error(msg)
            raise ScalerNotFittedError(msg)

        original_shape = scaled_windows.shape

        if scaled_windows.ndim == 3:
            num_windows, window_size, num_features = original_shape
            flat = scaled_windows.reshape(-1, num_features)
            restored_flat = self._scaler.inverse_transform(flat)
            return restored_flat.reshape(original_shape).astype(np.float32)

        # Already 2-D: (N*W, F)
        return self._scaler.inverse_transform(scaled_windows).astype(np.float32)

    def save(self, filename: str | None = None) -> Path:
        """Serializes the fitted scaler to disk using joblib.

        Args:
            filename: Override artifact filename. Defaults to 'scaler.pkl'.

        Returns:
            Path where the scaler artifact was saved.

        Raises:
            ScalerNotFittedError: If the scaler has not been fitted yet.
            ScalerArtifactError: If disk write fails.
        """
        if not self._is_fitted:
            msg = "Cannot save an unfitted scaler. Call fit() first."
            logger.error(msg)
            raise ScalerNotFittedError(msg)

        model_dir = Path(getattr(config.environment, "model_path", "models/"))
        artifact_name = filename or "scaler.pkl"
        artifact_path = model_dir / artifact_name

        try:
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(self._scaler, artifact_path)
            logger.info(f"Scaler artifact saved to '{artifact_path}'.")
        except (OSError, PermissionError) as err:
            msg = f"Failed to save scaler artifact to '{artifact_path}': {err}"
            logger.error(msg)
            raise ScalerArtifactError(msg) from err

        return artifact_path

    # Alias for backward compatibility with callers expecting save_scaler()
    save_scaler = save

    def load(self, filename: str | None = None) -> None:
        """Deserializes a previously saved scaler artifact from disk.

        Args:
            filename: Override artifact filename. Defaults to 'scaler.pkl'.

        Raises:
            ScalerArtifactError: If the artifact file is not found or cannot be loaded.
        """
        model_dir = Path(getattr(config.environment, "model_path", "models/"))
        artifact_name = filename or "scaler.pkl"
        artifact_path = model_dir / artifact_name

        if not artifact_path.exists():
            msg = f"Scaler artifact not found at '{artifact_path}'."
            logger.error(msg)
            raise ScalerArtifactError(msg)

        try:
            self._scaler = joblib.load(artifact_path)
            self._is_fitted = True
            logger.info(f"Scaler artifact loaded from '{artifact_path}'.")
        except Exception as err:
            msg = f"Failed to deserialize scaler artifact from '{artifact_path}': {err}"
            logger.error(msg)
            raise ScalerArtifactError(msg) from err

    def _validate_windowed_data(self, windowed_data: WindowedData) -> None:
        """Validates WindowedData has a non-empty 3-D windows array.

        Args:
            windowed_data: Input to validate.

        Raises:
            ScalerError: If windows array is invalid.
        """
        if windowed_data is None:
            raise ScalerError("WindowedData is None.")

        if windowed_data.windows is None or windowed_data.windows.size == 0:
            raise ScalerError("WindowedData.windows is empty.")

        if windowed_data.windows.ndim != 3:
            raise ScalerError(
                f"Expected 3-D windows array (N, W, F), got shape {windowed_data.windows.shape}."
            )
