"""Training Orchestrator Module for AirCompressorAI.

Orchestrates the entire machine learning pipeline from raw telemetry fetching,
cleaning, feature engineering, windowing, and scaling to model training
(EILOF and MtsCID) and artifact serialization.

This module contains ZERO machine learning or algorithm implementation details.
It functions purely as an orchestrator enforcing SOLID principles, complete auditability,
and structured logging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from preprocessing.cleaner import DataCleaner, CleaningReport
from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.fetcher import DataFetcher
from preprocessing.scaler import FeatureScaler, ScaledWindowData
from preprocessing.windowing import SlidingWindowGenerator, WindowedData
from training.adapters.eilof_adapter import EILOFAdapter
from training.adapters.mtscid_adapter import MtsCIDAdapter
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class PipelineTrainingError(Exception):
    """Base exception for pipeline training failures."""


class DataPipelineError(PipelineTrainingError):
    """Raised when data fetching, cleaning, or preprocessing fails."""


class ModelTrainingError(PipelineTrainingError):
    """Raised when EILOF or MtsCID training fails."""


class ArtifactSaveError(PipelineTrainingError):
    """Raised when serializing trained artifacts to disk fails."""


# ---------------------------------------------------------------------------
# Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingSummary:
    """Immutable audit summary of an executed pipeline training run.

    Attributes:
        training_timestamp: ISO-8601 UTC timestamp of execution.
        number_of_raw_rows: Total raw rows fetched from Supabase.
        number_of_clean_rows: Rows remaining after data cleaning.
        number_of_windows: Total sliding windows generated.
        number_of_features: Number of feature columns in window tensor.
        window_size: Timesteps per sliding window.
        stride: Stride step size between windows.
        scaler_used: Name of feature scaler applied ('standard', 'minmax', 'robust').
        scaler_artifact_path: Path to saved scaler artifact.
        eilof_model_saved: Path to saved EILOF model artifact.
        mtscid_model_saved: Path to saved MtsCID model checkpoint.
        training_duration_seconds: Execution wall-clock time in seconds.
    """

    training_timestamp: str
    number_of_raw_rows: int
    number_of_clean_rows: int
    number_of_windows: int
    number_of_features: int
    window_size: int
    stride: int
    scaler_used: str
    scaler_artifact_path: str
    eilof_model_saved: str
    mtscid_model_saved: str
    training_duration_seconds: float


# ---------------------------------------------------------------------------
# Pipeline Orchestrator
# ---------------------------------------------------------------------------

class Trainer:
    """Orchestrator for the end-to-end AirCompressorAI training pipeline.

    Encapsulates ingestion, sanitization, feature engineering, windowing, scaling,
    and adapter-level model fitting without exposing algorithm-specific details.
    """

    def __init__(
        self,
        fetcher: Optional[DataFetcher] = None,
        cleaner: Optional[DataCleaner] = None,
        engineer: Optional[FeatureEngineer] = None,
        window_generator: Optional[SlidingWindowGenerator] = None,
        scaler: Optional[FeatureScaler] = None,
        eilof_adapter: Optional[EILOFAdapter] = None,
        mtscid_adapter: Optional[MtsCIDAdapter] = None,
    ) -> None:
        """Initializes Trainer with dependency injection support.

        Falls back to default instantiated components if components are not provided.
        """
        self.fetcher = fetcher or DataFetcher()
        self.cleaner = cleaner or DataCleaner()
        self.engineer = engineer or FeatureEngineer()
        self.window_generator = window_generator or SlidingWindowGenerator()
        self.scaler = scaler or FeatureScaler()
        self.eilof_adapter = eilof_adapter or EILOFAdapter()
        self.mtscid_adapter = mtscid_adapter or MtsCIDAdapter()

    def train(
        self,
        max_fetch_records: Optional[int] = None,
    ) -> TrainingSummary:
        """Executes the complete 9-step training pipeline sequentially.

        Args:
            max_fetch_records: Optional limit on rows fetched from Supabase.

        Returns:
            TrainingSummary with full execution metrics and artifact paths.

        Raises:
            DataPipelineError: If data ingestion or preprocessing fails.
            ModelTrainingError: If EILOF or MtsCID fitting fails.
            ArtifactSaveError: If model persistence fails.
        """
        start_time = time.perf_counter()
        training_dt = datetime.now(timezone.utc).isoformat()

        logger.info("==================================================")
        logger.info("Starting AirCompressorAI Training Pipeline")
        logger.info("==================================================")

        # ------------------------------------------------------------------
        # Stage 1: Ingestion & Preprocessing
        # ------------------------------------------------------------------
        try:
            logger.info("Stage 1/9: Fetching raw telemetry from Supabase...")
            raw_df = self.fetcher.fetch_raw_data(max_records=max_fetch_records)
            num_raw_rows = len(raw_df)
            logger.info(f"Raw data fetched: {num_raw_rows} records.")

            logger.info("Stage 2/9: Cleaning raw telemetry...")
            clean_df, clean_report = self.cleaner.clean(raw_df)
            num_clean_rows = len(clean_df)
            logger.info(
                f"Cleaning complete. Retained {num_clean_rows}/{num_raw_rows} rows. "
                f"Removed: {clean_report.duplicates_removed} duplicates, "
                f"{clean_report.missing_values_removed} NaNs, "
                f"{clean_report.invalid_rows_removed} out-of-bound rows."
            )

            logger.info("Stage 3/9: Engineering time-domain features...")
            engineered_df = self.engineer.compute_features(clean_df)
            logger.info(
                f"Feature engineering complete. Total columns: {len(engineered_df.columns)}."
            )

            logger.info("Stage 4/9: Generating sliding window tensors...")
            windowed_data: WindowedData = self.window_generator.generate_windows(engineered_df)
            logger.info(
                f"Windowing complete. Generated {windowed_data.number_of_windows} windows "
                f"of size {windowed_data.window_size} (stride={windowed_data.stride}, "
                f"features={len(windowed_data.feature_names)})."
            )

            logger.info("Stage 5/9: Normalizing feature tensors...")
            scaled_data: ScaledWindowData = self.scaler.fit_transform(windowed_data)
            logger.info(
                f"Scaling complete using '{scaled_data.scaler_name}' scaler."
            )

        except Exception as err:
            msg = f"Data preprocessing pipeline failed: {err}"
            logger.error(msg)
            raise DataPipelineError(msg) from err

        # ------------------------------------------------------------------
        # Stage 2: Model Training
        # ------------------------------------------------------------------
        logger.info("Stage 6/9: Training EILOF Model...")
        self.train_eilof(scaled_data)

        logger.info("Stage 7/9: Training MtsCID Model...")
        self.train_mtscid(scaled_data)

        # ------------------------------------------------------------------
        # Stage 3: Artifact Persistence & Summary Generation
        # ------------------------------------------------------------------
        logger.info("Stage 8/9: Persisting trained artifacts to disk...")
        scaler_path, eilof_path, mtscid_path = self.save_models()

        duration = round(time.perf_counter() - start_time, 2)
        logger.info(f"Stage 9/9: Generating final training summary (Duration: {duration}s)...")

        summary = self.generate_summary(
            timestamp=training_dt,
            raw_rows=num_raw_rows,
            clean_rows=num_clean_rows,
            scaled_data=scaled_data,
            scaler_path=str(scaler_path),
            eilof_path=str(eilof_path),
            mtscid_path=str(mtscid_path),
            duration_seconds=duration,
        )

        logger.info("==================================================")
        logger.info("AirCompressorAI Training Pipeline Completed Successfully")
        logger.info("==================================================")

        return summary

    def train_eilof(self, scaled_data: ScaledWindowData) -> None:
        """Trains the EILOF reference model via EILOFAdapter.

        Args:
            scaled_data: Scaled sliding window data.

        Raises:
            ModelTrainingError: If EILOF training fails.
        """
        try:
            self.eilof_adapter.fit(scaled_data)
        except Exception as err:
            msg = f"EILOF training failed: {err}"
            logger.error(msg)
            raise ModelTrainingError(msg) from err

    def train_mtscid(self, scaled_data: ScaledWindowData) -> None:
        """Trains the MtsCID model via MtsCIDAdapter.

        Args:
            scaled_data: Scaled sliding window data.

        Raises:
            ModelTrainingError: If MtsCID training fails.
        """
        try:
            self.mtscid_adapter.fit(scaled_data)
        except Exception as err:
            msg = f"MtsCID training failed: {err}"
            logger.error(msg)
            raise ModelTrainingError(msg) from err

    def save_models(self) -> tuple[Path, Path, Path]:
        """Saves all scaler and model artifacts to disk.

        Returns:
            Tuple of Paths (scaler_path, eilof_path, mtscid_path).

        Raises:
            ArtifactSaveError: If saving any artifact fails.
        """
        try:
            scaler_path = self.scaler.save()
            eilof_path = self.eilof_adapter.save()
            mtscid_path = self.mtscid_adapter.save()

            logger.info(f"Artifact saved: Scaler -> '{scaler_path}'")
            logger.info(f"Artifact saved: EILOF -> '{eilof_path}'")
            logger.info(f"Artifact saved: MtsCID -> '{mtscid_path}'")

            return scaler_path, eilof_path, mtscid_path
        except Exception as err:
            msg = f"Failed to save pipeline artifacts: {err}"
            logger.error(msg)
            raise ArtifactSaveError(msg) from err

    @staticmethod
    def generate_summary(
        timestamp: str,
        raw_rows: int,
        clean_rows: int,
        scaled_data: ScaledWindowData,
        scaler_path: str,
        eilof_path: str,
        mtscid_path: str,
        duration_seconds: float,
    ) -> TrainingSummary:
        """Constructs an immutable audit summary of the training run."""
        return TrainingSummary(
            training_timestamp=timestamp,
            number_of_raw_rows=raw_rows,
            number_of_clean_rows=clean_rows,
            number_of_windows=scaled_data.number_of_windows,
            number_of_features=len(scaled_data.feature_names),
            window_size=scaled_data.window_size,
            stride=scaled_data.stride,
            scaler_used=scaled_data.scaler_name,
            scaler_artifact_path=scaler_path,
            eilof_model_saved=eilof_path,
            mtscid_model_saved=mtscid_path,
            training_duration_seconds=duration_seconds,
        )
