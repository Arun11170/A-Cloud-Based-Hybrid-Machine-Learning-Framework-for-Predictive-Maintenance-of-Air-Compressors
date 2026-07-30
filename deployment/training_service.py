"""Training Service Module for AirCompressorAI.

Manages the model lifecycle for real-time anomaly detection. Provides methods
for triggering manual learning sessions and automatic retraining using fresh
telemetry collected since the last training run.

This module is designed as a pure service layer: it contains NO machine learning
logic of its own. All preprocessing and model training is delegated to existing
pipeline components (Trainer, adapters, ModelManager). It is intended to be
called by a future FastAPI route, dashboard action, or scheduler.

Design constraints:
    - Does NOT run continuously.
    - Does NOT spawn background threads.
    - Does NOT modify any existing training, preprocessing, or adapter modules.
    - All ML logic is reused as-is from the existing pipeline.
    - Model replacement is performed atomically only after successful training.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import List, Optional

import pandas as pd

from preprocessing.cleaner import DataCleaner
from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.scaler import FeatureScaler, ScaledWindowData
from preprocessing.windowing import SlidingWindowGenerator
from training.adapters.eilof_adapter import EILOFAdapter
from training.adapters.mtscid_adapter import MtsCIDAdapter
from training.model_manager import ModelManager
from training.trainer import (
    ArtifactSaveError,
    DataPipelineError,
    ModelTrainingError,
    Trainer,
    TrainingSummary,
)
from utils.config_loader import config
from utils.logger import get_logger
from utils.supabase_client import SupabaseClient, SupabaseError

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class TrainingServiceError(Exception):
    """Base exception for training service operations."""


class InsufficientDataError(TrainingServiceError):
    """Raised when not enough telemetry is available to train."""


class TrainingAlreadyRunningError(TrainingServiceError):
    """Raised when a training session is already in progress."""


class NoTrainingHistoryError(TrainingServiceError):
    """Raised when retraining is requested but no prior session has completed."""


# ---------------------------------------------------------------------------
# Status Enum and Summary
# ---------------------------------------------------------------------------

class TrainingStatus(str, Enum):
    """Lifecycle states for the training service."""

    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    TRAINING = "TRAINING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class TrainingServiceStatus:
    """Snapshot of the current training service state.

    Attributes:
        status: Current lifecycle state of the training service.
        learning_start_time: UTC timestamp when the collection phase began.
        last_training_time: UTC timestamp of the last completed training run.
        last_training_summary: Audit summary from the last completed training run.
        error_message: Error description if status is FAILED.
    """

    status: TrainingStatus
    learning_start_time: Optional[datetime]
    last_training_time: Optional[datetime]
    last_training_summary: Optional[TrainingSummary]
    error_message: Optional[str]


# ---------------------------------------------------------------------------
# Training Service
# ---------------------------------------------------------------------------

class TrainingService:
    """Service layer for managing model lifecycle in AirCompressorAI.

    Exposes explicit, call-on-demand methods for:
        - Manual learning: collect fresh telemetry for a fixed duration, then train.
        - Automatic retraining: train on all telemetry since the last session.
        - Status introspection.
        - Cancellation of an active collection session.

    All model training is fully delegated to the existing Trainer orchestrator.
    Model replacement is atomic: new artifacts are only swapped in after a
    training run completes without error.
    """

    # Minimum number of rows needed before attempting to train.
    # Matches the window_size default to guarantee at least one window can be formed.
    _MIN_ROWS_REQUIRED: int = 50

    def __init__(
        self,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        """Initializes the TrainingService.

        Args:
            model_manager: Active ModelManager instance used by the inference service.
                If provided, its artifacts will be hot-reloaded after successful training.
                If None, training will save artifacts to disk but will not update any
                live inference instance.
        """
        self.model_manager = model_manager
        self.supabase = SupabaseClient()

        self.sensor_table: str = getattr(
            config.environment, "supabase_table", "sensor_data"
        )

        # Service state
        self._status: TrainingStatus = TrainingStatus.IDLE
        self._learning_start_time: Optional[datetime] = None
        self._last_training_time: Optional[datetime] = None
        self._last_training_summary: Optional[TrainingSummary] = None
        self._error_message: Optional[str] = None
        self._cancelled: bool = False

        logger.info("TrainingService initialized.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_manual_learning(self, duration_hours: float) -> TrainingSummary:
        """Collects fresh telemetry for a fixed duration and trains new models.

        Workflow:
            1. Record learning_start_time (now in UTC).
            2. Fetch all telemetry rows inserted AFTER learning_start_time for
               the specified duration.
            3. Pass the collected data through the full preprocessing pipeline.
            4. Train a fresh FeatureScaler, EILOF, and MtsCID on the new data.
            5. Save all artifacts.
            6. Hot-reload the active ModelManager if one was provided.
            7. Record last_training_time and return the TrainingSummary.

        Args:
            duration_hours: Length of the collection window in hours. Must be > 0.

        Returns:
            TrainingSummary containing audit metrics for the completed run.

        Raises:
            TrainingAlreadyRunningError: If a session is already active.
            InsufficientDataError: If fewer than _MIN_ROWS_REQUIRED rows were
                collected during the collection window.
            DataPipelineError: If preprocessing fails.
            ModelTrainingError: If EILOF or MtsCID training fails.
            ArtifactSaveError: If artifact persistence fails.
        """
        self._assert_idle()

        if duration_hours <= 0:
            raise TrainingServiceError(
                f"duration_hours must be positive, got {duration_hours}."
            )

        self._cancelled = False
        self._error_message = None
        self._status = TrainingStatus.COLLECTING
        self._learning_start_time = datetime.now(timezone.utc)

        logger.info(
            f"Manual learning session started. "
            f"Collecting telemetry for {duration_hours}h "
            f"from {self._learning_start_time.isoformat()}."
        )

        # Derive the end of the collection window from the requested duration
        from datetime import timedelta
        collection_end_time = self._learning_start_time + timedelta(hours=duration_hours)

        try:
            df = self._fetch_telemetry_in_range(
                after=self._learning_start_time,
                before=collection_end_time,
            )
        except Exception as err:
            self._transition_failed(f"Telemetry fetch failed: {err}")
            raise

        if len(df) < self._MIN_ROWS_REQUIRED:
            msg = (
                f"Only {len(df)} rows collected during the {duration_hours}h window. "
                f"At least {self._MIN_ROWS_REQUIRED} rows are required to train."
            )
            self._transition_failed(msg)
            raise InsufficientDataError(msg)

        return self._execute_training(df)

    def start_retraining(self) -> TrainingSummary:
        """Retrains models on all telemetry collected since the last training session.

        The retraining window begins immediately after the last training's
        collection_start_time. If no prior session has completed, raises
        NoTrainingHistoryError to prevent retraining on the full historical dataset.

        Returns:
            TrainingSummary containing audit metrics for the completed run.

        Raises:
            TrainingAlreadyRunningError: If a session is already active.
            NoTrainingHistoryError: If no prior training has completed.
            InsufficientDataError: If insufficient new telemetry is available.
            DataPipelineError: If preprocessing fails.
            ModelTrainingError: If model training fails.
            ArtifactSaveError: If artifact persistence fails.
        """
        self._assert_idle()

        if self._last_training_time is None:
            raise NoTrainingHistoryError(
                "No prior training session has completed. "
                "Run start_manual_learning() first to establish a training baseline."
            )

        self._cancelled = False
        self._error_message = None
        self._status = TrainingStatus.COLLECTING

        retrain_after = self._last_training_time
        retrain_before = datetime.now(timezone.utc)

        logger.info(
            f"Retraining session started. "
            f"Collecting telemetry from {retrain_after.isoformat()} "
            f"to {retrain_before.isoformat()}."
        )

        try:
            df = self._fetch_telemetry_in_range(
                after=retrain_after,
                before=retrain_before,
            )
        except Exception as err:
            self._transition_failed(f"Telemetry fetch failed during retraining: {err}")
            raise

        if len(df) < self._MIN_ROWS_REQUIRED:
            msg = (
                f"Only {len(df)} new rows available since {retrain_after.isoformat()}. "
                f"At least {self._MIN_ROWS_REQUIRED} rows are required to retrain."
            )
            self._transition_failed(msg)
            raise InsufficientDataError(msg)

        return self._execute_training(df)

    def get_status(self) -> TrainingServiceStatus:
        """Returns a snapshot of the current training service state.

        Returns:
            TrainingServiceStatus dataclass with all current lifecycle fields.
        """
        return TrainingServiceStatus(
            status=self._status,
            learning_start_time=self._learning_start_time,
            last_training_time=self._last_training_time,
            last_training_summary=self._last_training_summary,
            error_message=self._error_message,
        )

    def cancel_learning(self) -> None:
        """Requests cancellation of the active collection phase.

        This is a cooperative, best-effort signal. Since training is synchronous,
        this method is most useful when called from a separate thread or when
        integrated into a future asynchronous task runner.

        If no session is active, the call is silently ignored.
        """
        if self._status not in (TrainingStatus.COLLECTING, TrainingStatus.TRAINING):
            logger.info("cancel_learning() called but no active session. Ignoring.")
            return

        self._cancelled = True
        self._status = TrainingStatus.CANCELLED
        logger.info("Training session cancellation requested.")

    # ------------------------------------------------------------------
    # Private: Core Training Execution
    # ------------------------------------------------------------------

    def _execute_training(self, df: pd.DataFrame) -> TrainingSummary:
        """Runs the full preprocessing and training pipeline on the provided DataFrame.

        Delegates all preprocessing and model fitting to the existing Trainer
        orchestrator, ensuring zero duplication of ML logic. After successful
        training, atomically replaces the active model artifacts on disk and
        optionally hot-reloads the live ModelManager.

        Args:
            df: Raw telemetry DataFrame filtered to the correct time window.

        Returns:
            TrainingSummary from the Trainer.

        Raises:
            DataPipelineError: If preprocessing fails.
            ModelTrainingError: If model fitting fails.
            ArtifactSaveError: If artifact persistence fails.
        """
        if self._cancelled:
            self._status = TrainingStatus.CANCELLED
            logger.info("Training aborted: cancellation was requested.")
            raise TrainingServiceError("Training was cancelled before execution began.")

        self._status = TrainingStatus.TRAINING
        logger.info(f"Training phase started on {len(df)} rows.")

        try:
            # Instantiate fresh pipeline components for this training run.
            # Fresh instances prevent any state leakage from the currently-loaded
            # inference models.
            cleaner = DataCleaner()
            engineer = FeatureEngineer()
            window_generator = SlidingWindowGenerator()
            scaler = FeatureScaler()
            eilof_adapter = EILOFAdapter()
            mtscid_adapter = MtsCIDAdapter()

            # Trainer accepts pre-constructed components via dependency injection.
            # fetch_raw_data() is bypassed intentionally — the DataFrame is supplied
            # directly, already filtered to the exact telemetry window required.
            trainer = Trainer(
                cleaner=cleaner,
                engineer=engineer,
                window_generator=window_generator,
                scaler=scaler,
                eilof_adapter=eilof_adapter,
                mtscid_adapter=mtscid_adapter,
            )

            # Run all preprocessing stages (clean → engineer → window → scale)
            # and then model fitting using the exact same pipeline as offline training.
            summary = self._run_pipeline_on_dataframe(
                df=df,
                trainer=trainer,
                scaler=scaler,
                eilof_adapter=eilof_adapter,
                mtscid_adapter=mtscid_adapter,
            )

        except (DataPipelineError, ModelTrainingError, ArtifactSaveError) as err:
            self._transition_failed(str(err))
            raise

        except Exception as err:
            msg = f"Unexpected training error: {err}"
            self._transition_failed(msg)
            raise TrainingServiceError(msg) from err

        # --- Atomic Model Replacement ---
        # Only reached if the full pipeline succeeded without exceptions.
        self._replace_active_models()

        self._last_training_time = datetime.now(timezone.utc)
        self._last_training_summary = summary
        self._status = TrainingStatus.COMPLETED

        logger.info(
            f"Training session completed successfully. "
            f"Windows trained: {summary.number_of_windows}. "
            f"Duration: {summary.training_duration_seconds}s."
        )
        return summary

    def _run_pipeline_on_dataframe(
        self,
        df: pd.DataFrame,
        trainer: Trainer,
        scaler: FeatureScaler,
        eilof_adapter: EILOFAdapter,
        mtscid_adapter: MtsCIDAdapter,
    ) -> TrainingSummary:
        """Executes preprocessing and training stages directly on a provided DataFrame.

        Because the Trainer.train() method calls DataFetcher.fetch_raw_data() internally,
        it cannot be used with a pre-filtered DataFrame directly. This method replicates
        the Trainer's stage sequence using its individual public stage methods, bypassing
        only the fetch step (Stage 1). Stages 2-9 are called exactly as Trainer.train() does.

        Args:
            df: Pre-filtered raw telemetry DataFrame.
            trainer: Fully-initialized Trainer instance.
            scaler: FeatureScaler instance (same object as trainer.scaler).
            eilof_adapter: EILOFAdapter instance (same object as trainer.eilof_adapter).
            mtscid_adapter: MtsCIDAdapter instance (same as trainer.mtscid_adapter).

        Returns:
            TrainingSummary audit record.
        """
        import time
        from datetime import datetime, timezone

        start = time.perf_counter()
        training_dt = datetime.now(timezone.utc).isoformat()
        num_raw_rows = len(df)

        logger.info(f"Stage 1/9: Raw telemetry supplied in-memory ({num_raw_rows} rows). Skipping Supabase fetch.")

        # Stage 2: Clean
        logger.info("Stage 2/9: Cleaning raw telemetry...")
        clean_df, clean_report = trainer.cleaner.clean(df)
        num_clean_rows = len(clean_df)
        logger.info(
            f"Cleaning complete. Retained {num_clean_rows}/{num_raw_rows} rows. "
            f"Removed: {clean_report.duplicates_removed} duplicates, "
            f"{clean_report.missing_values_removed} NaNs, "
            f"{clean_report.invalid_rows_removed} out-of-bound rows."
        )

        # Stage 3: Feature Engineering
        logger.info("Stage 3/9: Engineering time-domain features...")
        engineered_df = trainer.engineer.compute_features(clean_df)

        # Stage 4: Windowing
        logger.info("Stage 4/9: Generating sliding window tensors...")
        windowed_data = trainer.window_generator.generate_windows(engineered_df)

        # Stage 5: Scaling
        logger.info("Stage 5/9: Normalizing feature tensors...")
        scaled_data: ScaledWindowData = scaler.fit_transform(windowed_data)

        # Stage 6: EILOF Training
        logger.info("Stage 6/9: Training EILOF Model...")
        trainer.train_eilof(scaled_data)

        # Stage 7: MtsCID Training
        logger.info("Stage 7/9: Training MtsCID Model...")
        trainer.train_mtscid(scaled_data)

        # Stage 8: Artifact Persistence
        logger.info("Stage 8/9: Persisting trained artifacts to disk...")
        scaler_path, eilof_path, mtscid_path = trainer.save_models()

        duration = round(time.perf_counter() - start, 2)

        # Stage 9: Summary
        logger.info(f"Stage 9/9: Generating training summary (Duration: {duration}s)...")
        return trainer.generate_summary(
            timestamp=training_dt,
            raw_rows=num_raw_rows,
            clean_rows=num_clean_rows,
            scaled_data=scaled_data,
            scaler_path=str(scaler_path),
            eilof_path=str(eilof_path),
            mtscid_path=str(mtscid_path),
            duration_seconds=duration,
        )

    # ------------------------------------------------------------------
    # Private: Telemetry Fetching
    # ------------------------------------------------------------------

    def _fetch_telemetry_in_range(
        self,
        after: datetime,
        before: datetime,
    ) -> pd.DataFrame:
        """Fetches sensor telemetry rows with created_at strictly within (after, before].

        Paginates automatically to handle large windows.

        Args:
            after: Exclusive lower bound for created_at.
            before: Inclusive upper bound for created_at.

        Returns:
            Pandas DataFrame sorted chronologically. May be empty if no data exists.

        Raises:
            TrainingServiceError: If a Supabase network error occurs.
        """
        after_iso = after.isoformat()
        before_iso = before.isoformat()

        logger.info(
            f"Fetching telemetry in range ({after_iso}, {before_iso}]..."
        )

        all_rows: List[dict] = []
        batch_size = 1000
        offset = 0

        try:
            while True:
                end_range = offset + batch_size - 1
                response = (
                    self.supabase.table(self.sensor_table)
                    .select("*")
                    .gt("created_at", after_iso)
                    .lte("created_at", before_iso)
                    .order("created_at", desc=False)
                    .range(offset, end_range)
                    .execute()
                )

                chunk = response.data or []
                if not chunk:
                    break

                all_rows.extend(chunk)
                logger.debug(
                    f"Fetched batch of {len(chunk)} rows (total: {len(all_rows)})."
                )

                if len(chunk) < batch_size:
                    break

                offset += batch_size

        except SupabaseError as err:
            msg = f"Supabase error while fetching training telemetry: {err}"
            logger.error(msg)
            raise TrainingServiceError(msg) from err
        except Exception as err:
            msg = f"Unexpected error while fetching training telemetry: {err}"
            logger.error(msg)
            raise TrainingServiceError(msg) from err

        logger.info(f"Fetched {len(all_rows)} telemetry rows for training.")

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        df["created_at"] = pd.to_datetime(df["created_at"])
        df.sort_values(by="created_at", ascending=True, inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    # ------------------------------------------------------------------
    # Private: Atomic Model Replacement
    # ------------------------------------------------------------------

    def _replace_active_models(self) -> None:
        """Hot-reloads the live ModelManager after successful training.

        This is the atomic swap step. Because Trainer.save_models() has already
        overwritten the artifact files on disk, a single ModelManager.reload()
        call is sufficient to atomically replace all three active artifacts
        (scaler, EILOF, MtsCID) simultaneously.

        If no ModelManager was injected at construction time (e.g., during testing),
        this step is safely skipped — the artifacts are still on disk and will be
        loaded on the next process startup.
        """
        if self.model_manager is None:
            logger.info(
                "No active ModelManager provided. Artifacts saved to disk. "
                "They will be loaded on next service startup."
            )
            return

        try:
            logger.info("Reloading active ModelManager with newly trained artifacts...")
            self.model_manager.reload()
            logger.info("ModelManager hot-reload complete. Live inference is now using the new models.")
        except Exception as err:
            # Log but do not fail the training run — artifacts are on disk and safe.
            logger.error(
                f"ModelManager hot-reload failed after successful training: {err}. "
                "Artifacts are saved to disk. Restart the inference service to apply."
            )

    # ------------------------------------------------------------------
    # Private: State Helpers
    # ------------------------------------------------------------------

    def _assert_idle(self) -> None:
        """Raises TrainingAlreadyRunningError if a session is currently active."""
        if self._status in (TrainingStatus.COLLECTING, TrainingStatus.TRAINING):
            raise TrainingAlreadyRunningError(
                f"A training session is already active (status={self._status.value}). "
                "Call cancel_learning() or wait for it to complete."
            )

    def _transition_failed(self, message: str) -> None:
        """Transitions status to FAILED and records the error message."""
        self._status = TrainingStatus.FAILED
        self._error_message = message
        logger.error(f"TrainingService transition to FAILED: {message}")
