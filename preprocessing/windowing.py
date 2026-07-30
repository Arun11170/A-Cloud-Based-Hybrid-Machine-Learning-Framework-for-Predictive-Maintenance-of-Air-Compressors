"""Sliding Window Generation Module for AirCompressorAI.

Converts a feature-engineered pandas DataFrame into overlapping fixed-length
NumPy windows suitable for EILOF and KAN-AD anomaly detection models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)

# Columns to exclude from feature matrix (non-numeric / identifier columns)
EXCLUDED_COLUMNS: set[str] = {"id", "created_at"}


class WindowingError(Exception):
    """Base exception for sliding window generation operations."""

    pass


class InsufficientDataError(WindowingError):
    """Raised when DataFrame has too few rows to produce at least one window."""

    pass


class InvalidWindowConfigError(WindowingError):
    """Raised when window_size or stride values are invalid."""

    pass


@dataclass(frozen=True)
class WindowedData:
    """Immutable container for sliding window output.

    Attributes:
        windows: 3-D NumPy array of shape (num_windows, window_size, num_features).
        timestamps: 1-D array of timestamps anchored to the last row of each window.
        feature_names: Ordered list of feature column names corresponding to axis-2.
        window_size: Number of timesteps per window.
        stride: Step size between consecutive windows.
        number_of_windows: Total number of windows produced.
    """

    windows: np.ndarray
    timestamps: np.ndarray
    feature_names: List[str]
    window_size: int
    stride: int
    number_of_windows: int


class SlidingWindowGenerator:
    """Generates overlapping sliding windows from a feature-engineered DataFrame."""

    def __init__(
        self,
        window_size: int | None = None,
        stride: int | None = None,
    ) -> None:
        """Initializes SlidingWindowGenerator.

        Reads window_size and stride from config if not explicitly provided.

        Args:
            window_size: Number of timesteps per window. Reads from config if None.
            stride: Step size between windows. Reads from config if None.

        Raises:
            InvalidWindowConfigError: If window_size or stride are not positive integers.
        """
        self._window_size: int = int(
            window_size if window_size is not None
            else getattr(config.training, "window_size", 50)
        )
        self._stride: int = int(
            stride if stride is not None
            else getattr(config.training, "stride", 10)
        )

        if self._window_size < 1:
            raise InvalidWindowConfigError(
                f"window_size must be >= 1, got {self._window_size}."
            )
        if self._stride < 1:
            raise InvalidWindowConfigError(
                f"stride must be >= 1, got {self._stride}."
            )
        if self._stride > self._window_size:
            raise InvalidWindowConfigError(
                f"stride ({self._stride}) must not exceed window_size ({self._window_size})."
            )

        logger.debug(
            f"SlidingWindowGenerator initialized: "
            f"window_size={self._window_size}, stride={self._stride}."
        )

    def generate_windows(self, df: pd.DataFrame) -> WindowedData:
        """Generates overlapping sliding windows from a feature-engineered DataFrame.

        Args:
            df: Feature-engineered DataFrame sorted chronologically. Must contain
                at least window_size rows.

        Returns:
            WindowedData dataclass with windows tensor, timestamps, and metadata.

        Raises:
            WindowingError: If DataFrame is empty or None.
            InsufficientDataError: If DataFrame has fewer rows than window_size.
            WindowingError: If feature matrix cannot be constructed.
        """
        if df is None or df.empty:
            msg = "Cannot generate windows from an empty or None DataFrame."
            logger.error(msg)
            raise WindowingError(msg)

        if len(df) < self._window_size:
            msg = (
                f"DataFrame has {len(df)} rows, but window_size={self._window_size}. "
                f"At least {self._window_size} rows are required to produce one window."
            )
            logger.error(msg)
            raise InsufficientDataError(msg)

        # Select only numeric feature columns (exclude id and created_at)
        feature_columns: List[str] = [
            col for col in df.columns
            if col not in EXCLUDED_COLUMNS
        ]

        if not feature_columns:
            msg = "No numeric feature columns found after excluding identifier columns."
            logger.error(msg)
            raise WindowingError(msg)

        try:
            feature_matrix: np.ndarray = df[feature_columns].to_numpy(dtype=np.float32)
        except (ValueError, TypeError) as err:
            msg = f"Failed to convert feature DataFrame to float32 NumPy array: {err}"
            logger.error(msg)
            raise WindowingError(msg) from err

        timestamps_series: pd.Series = df["created_at"].reset_index(drop=True)

        num_rows, num_features = feature_matrix.shape

        # Compute number of windows: max i such that i*stride + window_size <= num_rows
        number_of_windows: int = (num_rows - self._window_size) // self._stride + 1

        logger.info(
            f"Generating {number_of_windows} windows from {num_rows} rows "
            f"(window_size={self._window_size}, stride={self._stride}, "
            f"features={num_features})."
        )

        # Allocate output tensor
        windows_array: np.ndarray = np.empty(
            (number_of_windows, self._window_size, num_features),
            dtype=np.float32,
        )
        window_timestamps: List[pd.Timestamp] = []

        for i in range(number_of_windows):
            start: int = i * self._stride
            end: int = start + self._window_size
            windows_array[i] = feature_matrix[start:end]
            # Anchor timestamp to the last row of the window
            window_timestamps.append(timestamps_series.iloc[end - 1])

        logger.info(
            f"Window generation complete. Output tensor shape: {windows_array.shape}. "
            f"Time range: {window_timestamps[0]} → {window_timestamps[-1]}."
        )

        return WindowedData(
            windows=windows_array,
            timestamps=np.array(window_timestamps, dtype=object),
            feature_names=feature_columns,
            window_size=self._window_size,
            stride=self._stride,
            number_of_windows=number_of_windows,
        )


def generate_windows(df: pd.DataFrame) -> WindowedData:
    generator = SlidingWindowGenerator()
    return generator.generate_windows(df)
    """Convenience function to generate sliding windows from a feature-engineered DataFrame.

    Args:
        df: Feature-engineered DataFrame from FeatureEngineer.

    Returns:
        WindowedData containing the windowed tensor and metadata.
    """
    generator = SlidingWindowGenerator()
    return generator.generate(df)
