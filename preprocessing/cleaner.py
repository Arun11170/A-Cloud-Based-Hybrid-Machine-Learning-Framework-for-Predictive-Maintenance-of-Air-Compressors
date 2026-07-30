"""Data Cleaning Module for AirCompressorAI.

Responsible exclusively for sanitizing raw sensor data, removing duplicate records,
handling NaNs and infinite values, filtering physically impossible sensor readings,
and producing a structured cleaning summary report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd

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

NUMERIC_COLUMNS: list[str] = ["temperature", "acc_x", "acc_y", "acc_z"]

# Realistic physical bounds for sensors
MIN_TEMPERATURE: float = -55.0  # DS18B20 min hardware limit (°C)
MAX_TEMPERATURE: float = 125.0  # DS18B20 max hardware limit (°C)
MAX_ACCELERATION_MAG: float = 200.0  # ADXL345 max physical bound (m/s^2 or g)


class DataCleaningError(Exception):
    """Base exception for data cleaning operations."""

    pass


class InvalidSchemaError(DataCleaningError):
    """Raised when input DataFrame lacks required columns or has invalid dtypes."""

    pass


@dataclass(frozen=True)
class CleaningReport:
    """Dataclass summarizing metrics from a data cleaning operation.

    Attributes:
        rows_before: Initial row count before cleaning.
        rows_after: Final row count after cleaning.
        duplicates_removed: Number of duplicate rows or timestamps removed.
        missing_values_removed: Number of rows with NaN/Null/Inf values removed.
        invalid_rows_removed: Number of rows exceeding physical sensor bounds removed.
    """

    rows_before: int
    rows_after: int
    duplicates_removed: int
    missing_values_removed: int
    invalid_rows_removed: int


class DataCleaner:
    """Sanitizes raw telemetry DataFrames prior to feature extraction."""

    def __init__(
        self,
        min_temp: float = MIN_TEMPERATURE,
        max_temp: float = MAX_TEMPERATURE,
        max_acc: float = MAX_ACCELERATION_MAG,
    ) -> None:
        """Initializes DataCleaner with physical boundary thresholds.

        Args:
            min_temp: Minimum valid temperature (°C).
            max_temp: Maximum valid temperature (°C).
            max_acc: Maximum absolute valid acceleration value.
        """
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.max_acc = max_acc

    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
        """Cleans and sanitizes raw sensor telemetry DataFrame.

        Args:
            df: Raw input DataFrame from DataFetcher.

        Returns:
            Tuple containing:
                - Cleaned pandas DataFrame.
                - CleaningReport instance with audit metrics.

        Raises:
            DataCleaningError: If DataFrame is empty or cleaning produces zero valid rows.
            InvalidSchemaError: If required columns are missing.
        """
        if df is None or df.empty:
            msg = "Cannot clean an empty or None DataFrame."
            logger.error(msg)
            raise DataCleaningError(msg)

        self._validate_schema(df)

        rows_before = len(df)
        logger.info(f"Starting data cleaning on DataFrame with {rows_before} rows.")

        cleaned_df = df.copy()

        # Step 1: Ensure timestamps are datetime and sort chronologically
        try:
            cleaned_df["created_at"] = pd.to_datetime(cleaned_df["created_at"])
        except Exception as err:
            msg = f"Failed to convert 'created_at' column to datetime: {err}"
            logger.error(msg)
            raise DataCleaningError(msg) from err

        cleaned_df.sort_values(by="created_at", ascending=True, inplace=True)

        # Step 2: Remove exact duplicate rows and duplicate timestamps
        len_pre_dup = len(cleaned_df)
        cleaned_df.drop_duplicates(subset=["created_at"], keep="first", inplace=True)
        duplicates_removed = len_pre_dup - len(cleaned_df)
        logger.debug(f"Removed {duplicates_removed} duplicate timestamp rows.")

        # Step 3: Remove NaNs and Infinite values in numeric features
        len_pre_missing = len(cleaned_df)
        for col in NUMERIC_COLUMNS:
            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors="coerce")

        cleaned_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        cleaned_df.dropna(subset=NUMERIC_COLUMNS, inplace=True)
        missing_values_removed = len_pre_missing - len(cleaned_df)
        logger.debug(f"Removed {missing_values_removed} rows containing NaNs or Infinite values.")

        # Step 4: Remove physically impossible sensor values
        len_pre_invalid = len(cleaned_df)
        temp_mask = (cleaned_df["temperature"] >= self.min_temp) & (
            cleaned_df["temperature"] <= self.max_temp
        )
        acc_x_mask = cleaned_df["acc_x"].abs() <= self.max_acc
        acc_y_mask = cleaned_df["acc_y"].abs() <= self.max_acc
        acc_z_mask = cleaned_df["acc_z"].abs() <= self.max_acc

        valid_mask = temp_mask & acc_x_mask & acc_y_mask & acc_z_mask
        cleaned_df = cleaned_df[valid_mask]
        invalid_rows_removed = len_pre_invalid - len(cleaned_df)
        logger.debug(f"Removed {invalid_rows_removed} physically impossible sensor rows.")

        # Step 5: Reset index
        cleaned_df.reset_index(drop=True, inplace=True)
        rows_after = len(cleaned_df)

        if rows_after == 0:
            msg = "Data cleaning removed all rows. No valid telemetry records remaining."
            logger.error(msg)
            raise DataCleaningError(msg)

        report = CleaningReport(
            rows_before=rows_before,
            rows_after=rows_after,
            duplicates_removed=duplicates_removed,
            missing_values_removed=missing_values_removed,
            invalid_rows_removed=invalid_rows_removed,
        )

        logger.info(
            f"Data cleaning completed successfully. Rows: {rows_before} -> {rows_after}. "
            f"Duplicates: {duplicates_removed}, Missing/Inf: {missing_values_removed}, "
            f"Invalid: {invalid_rows_removed}."
        )

        return cleaned_df, report

    def _validate_schema(self, df: pd.DataFrame) -> None:
        """Validates input DataFrame schema and required columns.

        Args:
            df: Input DataFrame to check.

        Raises:
            InvalidSchemaError: If required columns are missing.
        """
        missing_cols = REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            msg = f"Input DataFrame missing required columns for cleaning: {sorted(list(missing_cols))}."
            logger.error(msg)
            raise InvalidSchemaError(msg)


def clean_sensor_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """Convenience function to clean a raw sensor DataFrame.

    Args:
        df: Input raw DataFrame from DataFetcher.

    Returns:
        Tuple of (Cleaned DataFrame, CleaningReport).
    """
    cleaner = DataCleaner()
    return cleaner.clean(df)
