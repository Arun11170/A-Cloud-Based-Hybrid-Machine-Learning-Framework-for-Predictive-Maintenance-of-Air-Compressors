"""Feature Engineering Module for AirCompressorAI.

Computes time-domain statistical, kinematic, and differential features from
a clean sensor DataFrame. All features are appended to the input DataFrame
without removing any rows or modifying original sensor columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS: set[str] = {
    "id",
    "created_at",
    "temperature",
    "acc_x",
    "acc_y",
    "acc_z",
}

NUMERIC_SENSOR_COLUMNS: list[str] = ["temperature", "acc_x", "acc_y", "acc_z"]


class FeatureEngineeringError(Exception):
    """Base exception for feature engineering operations."""

    pass


class InvalidInputError(FeatureEngineeringError):
    """Raised when the input DataFrame is malformed, empty, or missing columns."""

    pass


class FeatureEngineer:
    """Computes time-domain features from clean sensor telemetry.

    Reads rolling window size from configuration. Appends all derived
    features to the input DataFrame, preserving original data and row count.
    """

    def __init__(self, rolling_window: int | None = None) -> None:
        """Initializes FeatureEngineer.

        Args:
            rolling_window: Rolling statistics window size. If None, reads from
                config.training.rolling_window_size.
        """
        if rolling_window is not None:
            self._rolling_window = rolling_window
        else:
            self._rolling_window = int(
                getattr(config.training, "rolling_window_size", 10)
            )

        if self._rolling_window < 1:
            raise FeatureEngineeringError(
                f"rolling_window_size must be >= 1, got {self._rolling_window}."
            )

        logger.debug(f"FeatureEngineer initialized with rolling_window={self._rolling_window}.")

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes and appends all engineered features to the input DataFrame.

        Args:
            df: Clean input DataFrame from DataCleaner.

        Returns:
            DataFrame with original columns plus all engineered feature columns.

        Raises:
            InvalidInputError: If DataFrame is empty or missing required columns.
            FeatureEngineeringError: If any feature computation fails.
        """
        if df is None or df.empty:
            msg = "Cannot engineer features from an empty or None DataFrame."
            logger.error(msg)
            raise InvalidInputError(msg)

        self._validate_schema(df)

        logger.info(
            f"Starting feature engineering on DataFrame with {len(df)} rows. "
            f"Rolling window: {self._rolling_window}."
        )

        result = df.copy()

        # Validate numeric types before computation
        for col in NUMERIC_SENSOR_COLUMNS:
            result[col] = pd.to_numeric(result[col], errors="coerce")

        try:
            result = self._compute_acc_magnitude(result)
            result = self._compute_jerk(result)
            result = self._compute_temperature_delta(result)
            result = self._compute_rolling_statistics(result)
        except Exception as err:
            msg = f"Feature engineering computation failed: {err}"
            logger.error(msg)
            raise FeatureEngineeringError(msg) from err

        logger.info(
            f"Feature engineering complete. DataFrame shape: {result.shape}. "
            f"New columns: {list(result.columns.difference(df.columns))}."
        )

        return result

    def _compute_acc_magnitude(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes 3-axis acceleration magnitude.

        Formula: acc_magnitude = sqrt(acc_x² + acc_y² + acc_z²)

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with acc_magnitude column appended.
        """
        df["acc_magnitude"] = np.sqrt(
            df["acc_x"] ** 2 + df["acc_y"] ** 2 + df["acc_z"] ** 2
        )
        logger.debug("Computed acc_magnitude.")
        return df

    def _compute_jerk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes jerk (first temporal derivative of acceleration).

        Jerk captures the rate of change in vibration forces over time.
        Fill value of 0.0 is used for the first row (no prior sample).

        Args:
            df: Input DataFrame, must be sorted by created_at.

        Returns:
            DataFrame with jerk_x, jerk_y, jerk_z columns appended.
        """
        df["jerk_x"] = df["acc_x"].diff().fillna(0.0)
        df["jerk_y"] = df["acc_y"].diff().fillna(0.0)
        df["jerk_z"] = df["acc_z"].diff().fillna(0.0)
        logger.debug("Computed jerk_x, jerk_y, jerk_z.")
        return df

    def _compute_temperature_delta(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes first-order temperature difference between consecutive samples.

        Captures thermal rate of change, which indicates heating trends during
        abnormal operational loads. Fill value of 0.0 for the first row.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with temperature_delta column appended.
        """
        df["temperature_delta"] = df["temperature"].diff().fillna(0.0)
        logger.debug("Computed temperature_delta.")
        return df

    def _compute_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes rolling mean, standard deviation, min, and max over acc_magnitude and temperature.

        Uses a sliding rolling window of size rolling_window_size (from YAML).
        min_periods=1 ensures partial windows at the start of the series do not produce NaN.

        Args:
            df: Input DataFrame, must already contain acc_magnitude column.

        Returns:
            DataFrame with rolling statistic columns appended.
        """
        w = self._rolling_window

        rolling_acc = df["acc_magnitude"].rolling(window=w, min_periods=1)
        rolling_temp = df["temperature"].rolling(window=w, min_periods=1)

        df["rolling_mean_acc"] = rolling_acc.mean()
        df["rolling_std_acc"] = rolling_acc.std().fillna(0.0)
        df["rolling_min_acc"] = rolling_acc.min()
        df["rolling_max_acc"] = rolling_acc.max()

        df["rolling_mean_temp"] = rolling_temp.mean()
        df["rolling_std_temp"] = rolling_temp.std().fillna(0.0)

        logger.debug(
            f"Computed rolling statistics (window={w}): "
            "rolling_mean_acc, rolling_std_acc, rolling_min_acc, "
            "rolling_max_acc, rolling_mean_temp, rolling_std_temp."
        )
        return df

    def _validate_schema(self, df: pd.DataFrame) -> None:
        """Validates input DataFrame has all required sensor columns.

        Args:
            df: Input DataFrame.

        Raises:
            InvalidInputError: If any required column is missing.
        """
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            msg = (
                f"Input DataFrame missing required columns for feature engineering: "
                f"{sorted(list(missing))}."
            )
            logger.error(msg)
            raise InvalidInputError(msg)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience function to apply feature engineering to a clean DataFrame.

    Args:
        df: Clean input DataFrame from DataCleaner.

    Returns:
        DataFrame enriched with engineered feature columns.
    """
    engineer = FeatureEngineer()
    return engineer.compute_features(df)
