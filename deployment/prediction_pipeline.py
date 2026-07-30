"""Prediction Pipeline Module for AirCompressorAI.

Encapsulates the end-to-end inference pipeline: preprocessing, windowing,
feature scaling, multi-paradigm anomaly detection (EILOF, MtsCID), and fusion.
Designed to be completely independent of the data ingestion layer and reusable
across real-time loops, REST APIs, and test harnesses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from preprocessing.cleaner import DataCleaner
from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.windowing import SlidingWindowGenerator
from training.model_manager import ModelManager
from utils.logger import get_logger

logger = get_logger(__name__)


class PredictionPipelineError(Exception):
    """Base exception for prediction pipeline operations."""

    pass


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction object for a single time window.

    Attributes:
        timestamp: String representation of the timestamp for the window.
        eilof_score: Anomaly score from the EILOF model.
        mtscid_score: Anomaly score from the MtsCID model.
        hybrid_score: Fused multi-paradigm anomaly score.
        health_state: Classified health status ('HEALTHY', 'WARNING', 'CRITICAL').
        confidence: Optional confidence score for the prediction.
    """

    timestamp: str
    eilof_score: float
    mtscid_score: float
    hybrid_score: float
    health_state: str
    confidence: Optional[float] = None


class PredictionPipeline:
    """End-to-End Prediction Pipeline for machine health anomaly detection."""

    def __init__(self, model_manager: Optional[ModelManager] = None) -> None:
        """Initializes the prediction pipeline and preloads components.

        Args:
            model_manager: Optional pre-initialized ModelManager instance. If None,
                a new instance will be created and artifacts will be loaded.
        """
        if model_manager is None:
            logger.info("Initializing new ModelManager for the prediction pipeline.")
            self.model_manager = ModelManager(auto_load=True)
        else:
            self.model_manager = model_manager

        if not self.model_manager._is_loaded:
            logger.info("Model artifacts not loaded. Loading now...")
            self.model_manager.load_models()

        logger.debug("Initializing preprocessing components.")
        self.cleaner = DataCleaner()
        self.engineer = FeatureEngineer()
        self.window_generator = SlidingWindowGenerator()

        logger.info("PredictionPipeline initialized successfully.")

    def process_window(self, df: pd.DataFrame) -> List[PredictionResult]:
        """Processes raw telemetry data through the complete inference pipeline.

        Applies data cleaning, feature engineering, sliding window generation,
        feature scaling, EILOF & MtsCID inference, and hybrid score fusion.

        Args:
            df: Raw sensor telemetry pandas DataFrame.

        Returns:
            A list of PredictionResult objects, one for each generated window.

        Raises:
            PredictionPipelineError: If any step in the pipeline fails.
        """
        if df is None or df.empty:
            logger.warning("Empty DataFrame provided to prediction pipeline. Returning empty list.")
            return []

        try:
            # 1. Data Cleaning
            logger.debug("Running data cleaning.")
            cleaned_df, _ = self.cleaner.clean(df)

            # 2. Feature Engineering
            logger.debug("Running feature engineering.")
            engineered_df = self.engineer.compute_features(cleaned_df)

            # 3. Sliding Window Generation
            logger.debug("Generating sliding windows.")
            windowed_data = self.window_generator.generate_windows(engineered_df)

            # 4. Feature Scaling
            logger.debug("Scaling features.")
            scaled_data = self.model_manager.scaler.transform(windowed_data)

            # 5. EILOF Inference
            logger.debug("Running EILOF inference.")
            eilof_res = self.model_manager.eilof_adapter.partial_fit(scaled_data)

            # 6. MtsCID Inference
            logger.debug("Running MtsCID inference.")
            mtscid_res = self.model_manager.mtscid_adapter.predict(scaled_data)

            # 7. Score Fusion
            logger.debug("Fusing scores.")
            fusion_res = self.model_manager.fusion_engine.fuse(eilof_res, mtscid_res)

            # 8. Package Results
            predictions: List[PredictionResult] = []
            num_windows = len(fusion_res.hybrid_scores)

            for i in range(num_windows):
                ts = str(fusion_res.timestamps[i])
                e_score = float(eilof_res.scores[i])
                m_score = float(mtscid_res.scores[i])
                h_score = float(fusion_res.hybrid_scores[i])
                status = str(fusion_res.health_status[i])

                predictions.append(
                    PredictionResult(
                        timestamp=ts,
                        eilof_score=e_score,
                        mtscid_score=m_score,
                        hybrid_score=h_score,
                        health_state=status,
                        confidence=None,  # Not currently supported by models
                    )
                )

            logger.info(f"Pipeline processing complete. Generated {len(predictions)} predictions.")
            return predictions

        except Exception as err:
            msg = f"Prediction pipeline failed during execution: {err}"
            logger.error(msg)
            raise PredictionPipelineError(msg) from err
