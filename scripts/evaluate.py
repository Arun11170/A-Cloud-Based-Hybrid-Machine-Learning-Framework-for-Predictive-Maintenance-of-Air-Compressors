"""Evaluation Pipeline Module for AirCompressorAI.

Evaluates EILOF, MtsCID, and Hybrid Score Fusion performance on
labeled test datasets. Generates quantitative metrics (ROC-AUC, Precision, Recall, F1),
publication-quality charts (saved to reports/figures/), and CSV/JSON reports.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Add project root directory to sys.path for direct execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

from preprocessing.cleaner import DataCleaner
from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.fetcher import DataFetcher
from preprocessing.scaler import ScaledWindowData
from preprocessing.windowing import SlidingWindowGenerator, WindowedData
from training.model_manager import MachineHealthPrediction, ModelManager
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)

# Output directories
REPORTS_DIR: Path = Path("reports")
FIGURES_DIR: Path = Path("reports/figures")


# ---------------------------------------------------------------------------
# Evaluator Class
# ---------------------------------------------------------------------------

class Evaluator:
    """Quantitative Evaluator for AirCompressorAI models."""

    def __init__(self, model_manager: Optional[ModelManager] = None) -> None:
        """Initializes Evaluator.

        Args:
            model_manager: ModelManager instance. If None, instantiates auto-loaded ModelManager.
        """
        self.model_manager = model_manager or ModelManager(auto_load=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    def evaluate_dataset(
        self,
        raw_df: pd.DataFrame,
        y_true_windows: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluates model performance against ground-truth window labels.

        Args:
            raw_df: Telemetry DataFrame.
            y_true_windows: 1-D binary ground-truth labels for windows (1=anomaly, 0=normal).

        Returns:
            Dictionary containing computed evaluation metrics for all models.
        """
        logger.info("Starting evaluation pipeline...")
        start_time = time.perf_counter()

        # 1. Preprocess & Scale
        cleaner = DataCleaner()
        clean_df, _ = cleaner.clean(raw_df)

        engineer = FeatureEngineer()
        eng_df = engineer.compute_features(clean_df)

        win_gen = SlidingWindowGenerator()
        win_data: WindowedData = win_gen.generate_windows(eng_df)

        scaled_data: ScaledWindowData = self.model_manager.scaler.transform(win_data)

        # 2. Run Inference
        inf_start = time.perf_counter()
        prediction: MachineHealthPrediction = self.model_manager.predict(scaled_data)
        eilof_res = self.model_manager.eilof_adapter.predict(scaled_data)
        mtscid_res = self.model_manager.mtscid_adapter.predict(scaled_data)
        inference_latency_ms = round(
            ((time.perf_counter() - inf_start) / win_data.number_of_windows) * 1000, 4
        )

        y_hybrid_pred = (prediction.health_status != "HEALTHY").astype(int)

        # 3. Calculate Model Metrics
        metrics = {
            "EILOF": self._compute_binary_metrics(y_true_windows, eilof_res.scores, eilof_res.labels),
            "MtsCID": self._compute_binary_metrics(y_true_windows, prediction.mtscid_score, mtscid_res.labels),
            "Hybrid": self._compute_binary_metrics(y_true_windows, prediction.hybrid_score, y_hybrid_pred),
            "inference_latency_ms_per_window": inference_latency_ms,
        }

        logger.info(f"Evaluation metrics computed (Mean Latency: {inference_latency_ms} ms/window).")

        # 4. Generate Visualizations
        self._plot_roc_curves(y_true_windows, eilof_res.scores, prediction.mtscid_score, prediction.hybrid_score)
        self._plot_pr_curves(y_true_windows, eilof_res.scores, prediction.mtscid_score, prediction.hybrid_score)
        self._plot_confusion_matrix(y_true_windows, y_hybrid_pred)
        self._plot_score_distributions(prediction.hybrid_score, y_true_windows)
        self._plot_hybrid_timeline(prediction.hybrid_score, prediction.timestamps)

        # 5. Export Reports
        self._export_reports(metrics, y_true_windows, y_hybrid_pred)

        total_time = round(time.perf_counter() - start_time, 2)
        logger.info(f"Evaluation pipeline completed in {total_time}s. Reports saved to 'reports/'.")

        return metrics

    # ------------------------------------------------------------------
    # Private Metric Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_binary_metrics(
        y_true: np.ndarray,
        scores: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Calculates classification metrics for continuous scores and binary predictions."""
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = float(auc(fpr, tpr))

        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = float(auc(recall, precision))

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        total = tn + fp + fn + tp
        fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr_val = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        return {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "fpr": round(fpr_val, 4),
            "fnr": round(fnr_val, 4),
        }

    # ------------------------------------------------------------------
    # Private Visualization Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _plot_roc_curves(y_true: np.ndarray, eilof_scores: np.ndarray, mtscid_scores: np.ndarray, hybrid_scores: np.ndarray) -> None:
        plt.figure(figsize=(8, 6))
        for name, scores in [("EILOF", eilof_scores), ("MtsCID", mtscid_scores), ("Hybrid Fusion", hybrid_scores)]:
            fpr, tpr, _ = roc_curve(y_true, scores)
            score_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {score_auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--", label="Random Chance")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves — Anomaly Detection Performance")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=300, bbox_inches="tight")
        plt.close()

    @staticmethod
    def _plot_pr_curves(y_true: np.ndarray, eilof_scores: np.ndarray, mtscid_scores: np.ndarray, hybrid_scores: np.ndarray) -> None:
        plt.figure(figsize=(8, 6))
        for name, scores in [("EILOF", eilof_scores), ("MtsCID", mtscid_scores), ("Hybrid Fusion", hybrid_scores)]:
            precision, recall, _ = precision_recall_curve(y_true, scores)
            score_auc = auc(recall, precision)
            plt.plot(recall, precision, label=f"{name} (PR-AUC = {score_auc:.3f})")

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curves")
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=300, bbox_inches="tight")
        plt.close()

    @staticmethod
    def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        plt.imshow(cm, cmap="Blues")
        plt.title("Confusion Matrix — Hybrid Score Fusion")
        plt.colorbar()
        plt.xticks([0, 1], ["Normal", "Anomaly"])
        plt.yticks([0, 1], ["Normal", "Anomaly"])
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="red")

        plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close()

    @staticmethod
    def _plot_score_distributions(hybrid_scores: np.ndarray, y_true: np.ndarray) -> None:
        plt.figure(figsize=(8, 5))
        plt.hist(hybrid_scores[y_true == 0], bins=30, alpha=0.6, label="Normal Windows", color="green")
        plt.hist(hybrid_scores[y_true == 1], bins=30, alpha=0.6, label="Anomalous Windows", color="red")
        plt.xlabel("Hybrid Anomaly Score")
        plt.ylabel("Frequency")
        plt.title("Hybrid Anomaly Score Distribution by Class")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(FIGURES_DIR / "score_distributions.png", dpi=300, bbox_inches="tight")
        plt.close()

    @staticmethod
    def _plot_hybrid_timeline(hybrid_scores: np.ndarray, timestamps: np.ndarray) -> None:
        plt.figure(figsize=(10, 4))
        plt.plot(timestamps, hybrid_scores, label="Hybrid Score", color="blue", linewidth=1.5)
        plt.axhline(y=1.5, color="orange", linestyle="--", label="Warning Threshold (1.5)")
        plt.axhline(y=3.0, color="red", linestyle="--", label="Critical Threshold (3.0)")
        plt.xlabel("Window Index / Timestamp")
        plt.ylabel("Hybrid Score")
        plt.title("Hybrid Anomaly Score Timeline")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(FIGURES_DIR / "hybrid_score_timeline.png", dpi=300, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------
    # Private Report Export Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _export_reports(metrics: dict[str, Any], y_true: np.ndarray, y_pred: np.ndarray) -> None:
        # 1. Summary JSON
        with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)

        # 2. Metrics Comparison CSV
        df_metrics = pd.DataFrame([metrics["EILOF"], metrics["MtsCID"], metrics["Hybrid"]], index=["EILOF", "MtsCID", "Hybrid"])
        df_metrics.to_csv(REPORTS_DIR / "evaluation_metrics.csv")

        # 3. Detailed Classification Report CSV
        cm = confusion_matrix(y_true, y_pred)
        df_cm = pd.DataFrame(cm, index=["Actual_Normal", "Actual_Anomaly"], columns=["Pred_Normal", "Pred_Anomaly"])
        df_cm.to_csv(REPORTS_DIR / "classification_report.csv")


def main() -> None:
    logger.info("Initializing standalone evaluation runner...")
    fetcher = DataFetcher()
    try:
        raw_df = fetcher.fetch_raw_data(max_records=1000)
    except Exception as err:
        logger.warning(f"Could not fetch raw data from Supabase for evaluation: {err}. Generating synthetic data.")
        # Generate synthetic evaluation DataFrame
        data = []
        for i in range(200):
            data.append({
                "id": i + 1,
                "created_at": f"2026-07-29T10:{i//60:02d}:{i%60:02d}Z",
                "temperature": 40.0 + (i * 0.1 if i < 150 else i * 0.5),
                "acc_x": 0.1 if i < 150 else 2.5,
                "acc_y": 0.2,
                "acc_z": 9.8,
            })
        raw_df = pd.DataFrame(data)

    clean_df, _ = DataCleaner().clean(raw_df)
    eng_df = FeatureEngineer().compute_features(clean_df)
    win_data = SlidingWindowGenerator().generate_windows(eng_df)
    win_count = win_data.number_of_windows

    # Synthetic ground-truth windows
    y_true = np.zeros(win_count, dtype=int)
    if win_count > 5:
        num_anomalies = max(1, min(20, win_count // 4))
        y_true[-num_anomalies:] = 1

    evaluator = Evaluator()
    evaluator.evaluate_dataset(raw_df, y_true)


if __name__ == "__main__":
    main()
