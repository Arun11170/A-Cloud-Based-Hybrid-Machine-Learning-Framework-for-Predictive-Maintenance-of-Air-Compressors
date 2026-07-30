"""Real-Time Inference Service Module for AirCompressorAI.

Continuously monitors Supabase for new telemetry, maintains an in-memory buffer,
executes the prediction pipeline, and stores health predictions back to Supabase.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from deployment.prediction_pipeline import PredictionPipeline, PredictionPipelineError
from utils.config_loader import config
from utils.logger import get_logger
from utils.supabase_client import SupabaseClient, SupabaseError

logger = get_logger(__name__)


class InferenceServiceError(Exception):
    """Base exception for inference service operations."""

    pass


class InferenceService:
    """Long-running service for real-time anomaly detection."""

    def __init__(self) -> None:
        """Initializes the Inference Service.

        Sets up the Supabase client, PredictionPipeline, and internal state.
        """
        logger.info("Initializing InferenceService...")
        self.supabase = SupabaseClient()
        self.pipeline = PredictionPipeline()

        # Configurable parameters
        inf_cfg = getattr(config, "inference", None)
        tr_cfg = getattr(config, "training", None)

        self.poll_interval = float(getattr(inf_cfg, "fetch_interval_seconds", 5.0)) if inf_cfg else 5.0
        self.window_size = int(getattr(tr_cfg, "window_size", 50)) if tr_cfg else 50
        
        # Max buffer size is set to ensure we always have enough data for at least one window
        # while bounding memory and redundant computation.
        self.max_buffer_size = self.window_size * 2

        self.sensor_table = getattr(config.environment, "supabase_table", "sensor_data")
        self.predictions_table = "predictions"

        # Internal state
        self._raw_buffer: List[Dict[str, Any]] = []
        self._last_seen_id: int = 0
        self._last_predicted_timestamp: str = ""
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, blocking: bool = False) -> None:
        """Starts the background inference polling loop.

        Args:
            blocking: If True, blocks the current thread. If False, runs in a daemon thread.
        """
        if self._thread is not None and self._thread.is_alive():
            logger.warning("InferenceService is already running.")
            return

        self._stop_event.clear()
        
        # Initialization phase: find where to resume from
        self._initialize_state()

        logger.info(f"Starting InferenceService loop (poll_interval={self.poll_interval}s).")
        
        if blocking:
            self._run_loop()
        else:
            self._thread = threading.Thread(target=self._run_loop, name="InferenceServiceThread", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Signals the inference loop to stop and waits for it to exit."""
        logger.info("Stopping InferenceService...")
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=self.poll_interval * 2)
            logger.info("InferenceService thread stopped.")

    def _initialize_state(self) -> None:
        """Queries Supabase to find the most recent processed states to resume seamlessly."""
        try:
            # 1. Get the latest inserted prediction timestamp
            pred_res = (
                self.supabase.table(self.predictions_table)
                .select("timestamp")
                .order("timestamp", desc=True)
                .limit(1)
                .execute()
            )
            if pred_res.data:
                self._last_predicted_timestamp = pred_res.data[0].get("timestamp", "")
                logger.info(f"Resuming predictions after timestamp: {self._last_predicted_timestamp}")
            else:
                logger.info("No prior predictions found. Starting fresh.")

            # 2. Get the highest sensor_data ID to avoid fetching the entire history
            sensor_res = (
                self.supabase.table(self.sensor_table)
                .select("id")
                .order("id", desc=True)
                .limit(1)
                .execute()
            )
            if sensor_res.data:
                # We optionally rewind by max_buffer_size to pre-fill the buffer so we don't 
                # have to wait for window_size new rows if the system just restarted.
                highest_id = int(sensor_res.data[0].get("id", 0))
                self._last_seen_id = max(0, highest_id - self.max_buffer_size)
                logger.info(f"Setting last_seen_id to {self._last_seen_id} (highest_id was {highest_id}).")
            else:
                self._last_seen_id = 0

        except Exception as e:
            logger.error(f"Failed to initialize InferenceService state: {e}. Will start from ID 0.")
            self._last_seen_id = 0

    def _run_loop(self) -> None:
        """Main execution loop for polling, buffering, and predicting."""
        while not self._stop_event.is_set():
            try:
                self._poll_and_process()
            except Exception as e:
                logger.error(f"Unexpected error in InferenceService loop: {e}", exc_info=True)
            
            # Wait for the next poll interval, or until stop is called
            self._stop_event.wait(self.poll_interval)

    def _poll_and_process(self) -> None:
        """Executes a single iteration of fetching data, predicting, and storing results."""
        # 1. Fetch new data
        new_data = self._fetch_new_telemetry()
        if not new_data:
            return

        # 2. Update buffer
        self._raw_buffer.extend(new_data)
        
        # Enforce rolling buffer size constraint
        if len(self._raw_buffer) > self.max_buffer_size:
            self._raw_buffer = self._raw_buffer[-self.max_buffer_size:]

        # 3. Check if we have enough data for a window
        if len(self._raw_buffer) < self.window_size:
            logger.debug(f"Buffer has {len(self._raw_buffer)}/{self.window_size} rows. Waiting for more.")
            return

        # 4. Predict
        df = pd.DataFrame(self._raw_buffer)
        
        try:
            predictions = self.pipeline.process_window(df)
        except PredictionPipelineError as e:
            logger.warning(f"Pipeline processing failed (likely due to insufficient clean data): {e}")
            return

        # 5. Filter duplicates & Store
        new_predictions = []
        for pred in predictions:
            if not self._last_predicted_timestamp or pred.timestamp > self._last_predicted_timestamp:
                new_predictions.append(pred)

        if new_predictions:
            self._store_predictions(new_predictions)
            
            # Update watermark
            highest_ts = max(p.timestamp for p in new_predictions)
            self._last_predicted_timestamp = highest_ts
            logger.info(f"Processed and stored {len(new_predictions)} new predictions. New watermark: {highest_ts}")
        else:
            logger.debug("No new predictions to store (all generated windows were older than watermark).")

    def _fetch_new_telemetry(self) -> List[Dict[str, Any]]:
        """Polls Supabase for new sensor data."""
        try:
            res = (
                self.supabase.table(self.sensor_table)
                .select("*")
                .gt("id", self._last_seen_id)
                .order("id")
                .limit(100)
                .execute()
            )
            
            data = res.data or []
            if data:
                highest_fetched = max(int(row["id"]) for row in data)
                self._last_seen_id = highest_fetched
                logger.debug(f"Fetched {len(data)} new telemetry rows. New last_seen_id: {self._last_seen_id}")
            
            return data
            
        except SupabaseError as e:
            logger.error(f"Supabase connection error during telemetry fetch: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error fetching telemetry: {e}")
            return []

    def _store_predictions(self, predictions: List[Any]) -> None:
        """Inserts a list of PredictionResult objects into Supabase."""
        try:
            payload = [
                {
                    "timestamp": p.timestamp,
                    "eilof_score": p.eilof_score,
                    "mtscid_score": p.mtscid_score,
                    "hybrid_score": p.hybrid_score,
                    "health_state": p.health_state,
                }
                for p in predictions
            ]
            
            self.supabase.table(self.predictions_table).insert(payload).execute()
        except SupabaseError as e:
            logger.error(f"Failed to store predictions to Supabase: {e}")
            # Note: We do not update self._last_predicted_timestamp if this fails,
            # so the next loop iteration will retry storing these same predictions.
            raise InferenceServiceError("Prediction insertion failed.") from e
