"""KAN-AD Adapter for AirCompressorAI.

Wraps the official KAN-AD repository (https://github.com/issaccv/KAN-AD, ICML 2025)
using a dual-channel sensor-wise architecture:

    Channel 0 — acc_magnitude  (ADXL345 vibration domain)
    Channel 1 — temperature    (DS18B20 thermal domain)

One KANADModel is trained independently per channel. Reconstruction error per
channel is combined into a single anomaly score via configurable channel weights.

The official KANAD(BaseMethod) wrapper (EasyTSAD-coupled) is intentionally
bypassed. Only the pure PyTorch KANADModel(nn.Module) is used.

Integration:
    Clone the official repository before use:
        git clone https://github.com/issaccv/KAN-AD integrations/kan_ad/

    Then install dependencies:
        pip install torch>=2.7.0 torchinfo>=1.8.0
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from preprocessing.scaler import ScaledWindowData
from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)

# Absolute path to the cloned official KAN-AD repository
_KAN_AD_REPO_PATH: Path = Path("integrations/kan_ad")

# Channel identifiers used for logging and checkpoint keys
_VIB_CHANNEL: str = "vibration"
_TEMP_CHANNEL: str = "temperature"


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class KANADAdapterError(Exception):
    """Base exception for KAN-AD adapter operations."""


class KANADRepositoryNotFoundError(KANADAdapterError):
    """Raised when the official KAN-AD repository is not present."""


class KANADNotFittedError(KANADAdapterError):
    """Raised when predict() or save() is called before fit()."""


class KANADArtifactError(KANADAdapterError):
    """Raised when saving or loading a model checkpoint fails."""


class KANADFeatureMissingError(KANADAdapterError):
    """Raised when a required feature column is absent from ScaledWindowData."""


# ---------------------------------------------------------------------------
# Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KANADResult:
    """Immutable container for KAN-AD dual-channel anomaly detection output.

    Score convention (project-wide):
        Higher score = more anomalous.
        Reconstruction errors are always non-negative.

    Attributes:
        vibration_scores: Per-window reconstruction error from the vibration
            model (acc_magnitude channel). Shape: (num_windows,).
        temperature_scores: Per-window reconstruction error from the thermal
            model (temperature channel). Shape: (num_windows,).
        combined_score: Weighted combination of both channel scores.
            combined = α × vibration_scores + β × temperature_scores.
            Shape: (num_windows,).
        labels: Binary anomaly labels derived from combined_score via percentile
            threshold. 1 = anomaly, 0 = normal. Shape: (num_windows,).
        timestamps: Timestamps anchored to the last row of each window.
            Shape: (num_windows,).
        window_indices: Integer index of each window. Shape: (num_windows,).
    """

    vibration_scores: np.ndarray
    temperature_scores: np.ndarray
    combined_score: np.ndarray
    labels: np.ndarray
    timestamps: np.ndarray
    window_indices: np.ndarray


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class KANADAdapter:
    """Dual-channel KAN-AD adapter for AirCompressorAI.

    Manages two independent KANADModel instances — one for the mechanical
    vibration channel (acc_magnitude) and one for the thermal channel
    (temperature). Each model is trained to reconstruct the last timestep
    of its input window from normal operating data. Anomalous windows produce
    elevated reconstruction error.

    Responsibilities:
        - Validate and inject the official KAN-AD repository into sys.path.
        - Extract per-channel feature tensors from ScaledWindowData.
        - Train each KANADModel independently with MSE loss.
        - Compute per-channel and combined anomaly scores at inference.
        - Persist and restore both models in a single checkpoint file.
    """

    def __init__(
        self,
        vib_feature: Optional[str] = None,
        temp_feature: Optional[str] = None,
        window_size: Optional[int] = None,
        order: Optional[int] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
        batch_size: Optional[int] = None,
        threshold: Optional[float] = None,
        vib_weight: Optional[float] = None,
        temp_weight: Optional[float] = None,
        device: Optional[str] = None,
    ) -> None:
        """Initializes KANADAdapter.

        All parameters fall back to config.training values if None.

        Args:
            vib_feature: Feature column name for the vibration channel.
                Defaults to config.training.kan_ad_vib_feature.
            temp_feature: Feature column name for the thermal channel.
                Defaults to config.training.kan_ad_temp_feature.
            window_size: Window size in timesteps. Must match windowing.py.
                Defaults to config.training.kan_ad_window.
            order: Fourier expansion order for KANADModel.
                Defaults to config.training.kan_ad_order.
            epochs: Training epochs per model.
                Defaults to config.training.kan_ad_epochs.
            lr: Learning rate for Adam optimizer.
                Defaults to config.training.kan_ad_lr.
            batch_size: Training batch size.
                Defaults to config.training.kan_ad_batch_size.
            threshold: Percentile threshold for binary anomaly labelling.
                Defaults to config.training.kan_ad_threshold.
            vib_weight: Weight α for vibration score in combined score.
                Defaults to config.training.kan_ad_vib_weight.
            temp_weight: Weight β for temperature score in combined score.
                Defaults to config.training.kan_ad_temp_weight.
            device: PyTorch device string ('cpu' or 'cuda').
                Defaults to config.training.device.

        Raises:
            KANADRepositoryNotFoundError: If integrations/kan_ad/ is missing.
        """
        tr = config.training

        self._vib_feature: str = vib_feature or getattr(tr, "kan_ad_vib_feature", "acc_magnitude")
        self._temp_feature: str = temp_feature or getattr(tr, "kan_ad_temp_feature", "temperature")
        self._window_size: int = int(window_size or getattr(tr, "kan_ad_window", 50))
        self._order: int = int(order or getattr(tr, "kan_ad_order", 2))
        self._epochs: int = int(epochs or getattr(tr, "kan_ad_epochs", 100))
        self._lr: float = float(lr or getattr(tr, "kan_ad_lr", 1e-3))
        self._batch_size: int = int(batch_size or getattr(tr, "kan_ad_batch_size", 512))
        self._threshold: float = float(threshold or getattr(tr, "kan_ad_threshold", 95.0))
        self._vib_weight: float = float(vib_weight or getattr(tr, "kan_ad_vib_weight", 0.5))
        self._temp_weight: float = float(temp_weight or getattr(tr, "kan_ad_temp_weight", 0.5))

        raw_device: str = device or getattr(tr, "device", "cpu")
        self._device: torch.device = torch.device(
            raw_device if torch.cuda.is_available() or raw_device == "cpu" else "cpu"
        )

        self._model_vib: Optional[nn.Module] = None
        self._model_temp: Optional[nn.Module] = None
        self._is_fitted: bool = False

        self._validate_weights()
        self._validate_repository()
        self._inject_repository_path()

        logger.debug(
            f"KANADAdapter initialized. "
            f"vib_feature='{self._vib_feature}', temp_feature='{self._temp_feature}', "
            f"window={self._window_size}, order={self._order}, epochs={self._epochs}, "
            f"lr={self._lr}, device={self._device}."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, scaled_data: ScaledWindowData) -> None:
        """Trains both KAN-AD models on scaled training windows.

        Trains the vibration model on acc_magnitude windows and the thermal
        model on temperature windows. Each model is trained independently
        with Adam optimizer and MSE reconstruction loss.

        The training objective per window is: predict the last timestep
        from the full window context. At inference, abnormal windows produce
        higher prediction error.

        Args:
            scaled_data: Scaled training windows from FeatureScaler.

        Raises:
            KANADFeatureMissingError: If required feature columns are absent.
            KANADAdapterError: If training fails.
        """
        from kanad.kanad import KANADModel  # type: ignore  # noqa: PLC0415

        self._validate_scaled_data(scaled_data)

        vib_windows = self._extract_channel(scaled_data, self._vib_feature)
        temp_windows = self._extract_channel(scaled_data, self._temp_feature)

        logger.info(
            f"Training KAN-AD vibration model on '{self._vib_feature}' "
            f"({scaled_data.number_of_windows} windows × {self._window_size} timesteps)."
        )
        self._model_vib = self._train_single_model(
            KANADModel, vib_windows, channel_name=_VIB_CHANNEL
        )

        logger.info(
            f"Training KAN-AD thermal model on '{self._temp_feature}' "
            f"({scaled_data.number_of_windows} windows × {self._window_size} timesteps)."
        )
        self._model_temp = self._train_single_model(
            KANADModel, temp_windows, channel_name=_TEMP_CHANNEL
        )

        self._is_fitted = True
        logger.info("KANADAdapter training complete for both channels.")

    def predict(self, scaled_data: ScaledWindowData) -> KANADResult:
        """Runs inference on both channels and returns anomaly scores.

        Each model produces a reconstruction error per window. The two
        errors are combined via configurable channel weights into a
        single composite anomaly score.

        Args:
            scaled_data: Scaled windows to evaluate (training or inference).

        Returns:
            KANADResult containing per-channel scores, combined score,
            binary labels, timestamps, and window indices.

        Raises:
            KANADNotFittedError: If called before fit().
            KANADFeatureMissingError: If required feature columns are absent.
            KANADAdapterError: If inference fails.
        """
        self._assert_fitted()
        self._validate_scaled_data(scaled_data)

        vib_windows = self._extract_channel(scaled_data, self._vib_feature)
        temp_windows = self._extract_channel(scaled_data, self._temp_feature)

        logger.info(
            f"Running KAN-AD inference on {scaled_data.number_of_windows} windows "
            f"(vib_weight={self._vib_weight}, temp_weight={self._temp_weight})."
        )

        vib_scores = self._compute_reconstruction_errors(self._model_vib, vib_windows)
        temp_scores = self._compute_reconstruction_errors(self._model_temp, temp_windows)

        combined = (
            self._vib_weight * vib_scores
            + self._temp_weight * temp_scores
        ).astype(np.float32)

        labels = self._scores_to_labels(combined)
        anomaly_count = int(np.sum(labels == 1))

        logger.info(
            f"KAN-AD inference complete. "
            f"Anomalies: {anomaly_count} / {scaled_data.number_of_windows} windows. "
            f"vib_error_mean={vib_scores.mean():.4f}, "
            f"temp_error_mean={temp_scores.mean():.4f}."
        )

        return KANADResult(
            vibration_scores=vib_scores,
            temperature_scores=temp_scores,
            combined_score=combined,
            labels=labels,
            timestamps=scaled_data.timestamps,
            window_indices=np.arange(scaled_data.number_of_windows, dtype=np.int64),
        )

    def save(self, filename: Optional[str] = None) -> Path:
        """Persists both fitted KAN-AD model state dicts in a single checkpoint.

        Both models are saved together under the keys 'vibration' and
        'temperature' inside one .pt file. Metadata (window, order) is
        also stored for verification on load.

        Args:
            filename: Override artifact filename. Defaults to 'kan_ad.pt'.

        Returns:
            Absolute Path where the checkpoint was saved.

        Raises:
            KANADNotFittedError: If models have not been fitted.
            KANADArtifactError: If the disk write fails.
        """
        self._assert_fitted()

        artifact_path = self._resolve_artifact_path(filename or "kan_ad.pt")

        try:
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    _VIB_CHANNEL: self._model_vib.state_dict(),
                    _TEMP_CHANNEL: self._model_temp.state_dict(),
                    "metadata": {
                        "window_size": self._window_size,
                        "order": self._order,
                        "vib_feature": self._vib_feature,
                        "temp_feature": self._temp_feature,
                    },
                },
                artifact_path,
            )
            logger.info(
                f"KAN-AD checkpoint saved to '{artifact_path}' "
                f"(vibration + temperature channels)."
            )
        except (OSError, PermissionError) as err:
            msg = f"Failed to save KAN-AD checkpoint to '{artifact_path}': {err}"
            logger.error(msg)
            raise KANADArtifactError(msg) from err

        return artifact_path

    def load(self, filename: Optional[str] = None) -> None:
        """Restores both KAN-AD models from a saved checkpoint.

        Both models are restored from the single checkpoint file and
        immediately set to evaluation mode.

        Args:
            filename: Override artifact filename. Defaults to 'kan_ad.pt'.

        Raises:
            KANADArtifactError: If the artifact is missing or loading fails.
        """
        from kanad.kanad import KANADModel  # type: ignore  # noqa: PLC0415

        artifact_path = self._resolve_artifact_path(filename or "kan_ad.pt")

        if not artifact_path.exists():
            msg = f"KAN-AD checkpoint not found at '{artifact_path}'."
            logger.error(msg)
            raise KANADArtifactError(msg)

        try:
            checkpoint = torch.load(artifact_path, map_location=self._device)
        except Exception as err:
            msg = f"Failed to load KAN-AD checkpoint from '{artifact_path}': {err}"
            logger.error(msg)
            raise KANADArtifactError(msg) from err

        # Restore window/order from checkpoint metadata if present
        meta = checkpoint.get("metadata", {})
        window = int(meta.get("window_size", self._window_size))
        order = int(meta.get("order", self._order))

        try:
            self._model_vib = KANADModel(window=window, order=order).to(self._device)
            self._model_vib.load_state_dict(checkpoint[_VIB_CHANNEL])
            self._model_vib.eval()

            self._model_temp = KANADModel(window=window, order=order).to(self._device)
            self._model_temp.load_state_dict(checkpoint[_TEMP_CHANNEL])
            self._model_temp.eval()

            self._is_fitted = True

            logger.info(
                f"KAN-AD checkpoint loaded from '{artifact_path}'. "
                f"window={window}, order={order}. Both models in eval mode."
            )
        except Exception as err:
            msg = f"Failed to restore KAN-AD model state from checkpoint: {err}"
            logger.error(msg)
            raise KANADArtifactError(msg) from err

    # ------------------------------------------------------------------
    # Private Training
    # ------------------------------------------------------------------

    def _train_single_model(
        self,
        model_class: type,
        windows: torch.Tensor,
        channel_name: str,
    ) -> nn.Module:
        """Trains one KANADModel instance on the provided windows tensor.

        Training objective: predict the last timestep of each window
        (x[:, -1]) from the full window context. Loss: MSE between
        model output and true last timestep.

        Args:
            model_class: The KANADModel class imported from the official repo.
            windows: Float tensor of shape (N, W) for one feature channel.
            channel_name: Channel name for structured logging.

        Returns:
            Trained KANADModel in eval mode.

        Raises:
            KANADAdapterError: If training fails.
        """
        model: nn.Module = model_class(
            window=self._window_size, order=self._order
        ).to(self._device)

        optimizer = optim.Adam(model.parameters(), lr=self._lr)
        loss_fn = nn.MSELoss()

        # Target: last timestep of each window
        targets: torch.Tensor = windows[:, -1].to(self._device)

        dataset = TensorDataset(windows.to(self._device), targets)
        loader = DataLoader(
            dataset,
            batch_size=self._batch_size,
            shuffle=True,
            drop_last=False,
        )

        model.train()

        try:
            for epoch in range(1, self._epochs + 1):
                epoch_loss: float = 0.0
                num_batches: int = 0

                for x_batch, y_batch in loader:
                    optimizer.zero_grad()
                    pred = model(x_batch)

                    # model output shape: (batch, 1) — squeeze to (batch,)
                    loss = loss_fn(pred.squeeze(-1), y_batch)
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    num_batches += 1

                avg_loss = epoch_loss / max(num_batches, 1)

                if epoch % 10 == 0 or epoch == 1 or epoch == self._epochs:
                    logger.debug(
                        f"[KAN-AD | {channel_name}] "
                        f"Epoch {epoch:>4}/{self._epochs} | loss={avg_loss:.6f}"
                    )

        except Exception as err:
            msg = f"KAN-AD training failed for '{channel_name}' channel: {err}"
            logger.error(msg)
            raise KANADAdapterError(msg) from err

        model.eval()
        logger.info(
            f"KAN-AD '{channel_name}' model training complete. "
            f"Final epoch loss: {avg_loss:.6f}."
        )

        return model

    # ------------------------------------------------------------------
    # Private Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _compute_reconstruction_errors(
        self,
        model: nn.Module,
        windows: torch.Tensor,
    ) -> np.ndarray:
        """Computes per-window reconstruction errors for one channel model.

        For each window, the model predicts the last timestep value.
        The reconstruction error is the absolute difference between the
        model's prediction and the true last timestep.

        Args:
            model: A fitted KANADModel in eval mode.
            windows: Float tensor of shape (N, W) for one feature channel.

        Returns:
            1-D float32 NumPy array of shape (N,) — reconstruction errors.

        Raises:
            KANADAdapterError: If inference fails.
        """
        errors_list: list[np.ndarray] = []
        dataset = TensorDataset(windows)
        loader = DataLoader(
            dataset,
            batch_size=self._batch_size,
            shuffle=False,
            drop_last=False,
        )

        try:
            for (x_batch,) in loader:
                x_batch = x_batch.to(self._device)
                pred = model(x_batch).squeeze(-1)          # (batch,)
                true_last = x_batch[:, -1]                 # (batch,)
                error = torch.abs(pred - true_last)        # (batch,)
                errors_list.append(error.cpu().numpy())

        except Exception as err:
            msg = f"KAN-AD reconstruction error computation failed: {err}"
            logger.error(msg)
            raise KANADAdapterError(msg) from err

        return np.concatenate(errors_list, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Private Feature Extraction
    # ------------------------------------------------------------------

    def _extract_channel(
        self,
        scaled_data: ScaledWindowData,
        feature_name: str,
    ) -> torch.Tensor:
        """Extracts a single feature channel from ScaledWindowData.

        Locates the column index of `feature_name` in feature_names,
        then slices scaled_windows[:, :, idx] to produce a (N, W) tensor.

        Args:
            scaled_data: ScaledWindowData with windows of shape (N, W, F).
            feature_name: Name of the feature column to extract.

        Returns:
            float32 PyTorch tensor of shape (N, W).

        Raises:
            KANADFeatureMissingError: If feature_name is not in feature_names.
        """
        if feature_name not in scaled_data.feature_names:
            msg = (
                f"Required feature '{feature_name}' not found in "
                f"ScaledWindowData.feature_names: {scaled_data.feature_names}."
            )
            logger.error(msg)
            raise KANADFeatureMissingError(msg)

        idx: int = scaled_data.feature_names.index(feature_name)
        channel: np.ndarray = scaled_data.scaled_windows[:, :, idx]  # (N, W)

        logger.debug(
            f"Extracted feature '{feature_name}' at index {idx}. "
            f"Channel shape: {channel.shape}."
        )

        return torch.from_numpy(channel.astype(np.float32))

    # ------------------------------------------------------------------
    # Private Scoring
    # ------------------------------------------------------------------

    def _scores_to_labels(self, combined_scores: np.ndarray) -> np.ndarray:
        """Converts combined reconstruction scores to binary anomaly labels.

        Points above the configured percentile threshold are labelled anomalous.

        Label convention (consistent with EILOF adapter):
            1 = anomaly
            0 = normal

        Args:
            combined_scores: 1-D float32 array of combined anomaly scores.

        Returns:
            1-D int8 binary array.
        """
        cutoff = float(np.percentile(combined_scores, self._threshold))
        labels = (combined_scores > cutoff).astype(np.int8)
        logger.debug(
            f"KAN-AD threshold at {self._threshold}th percentile = {cutoff:.4f}. "
            f"Anomalies: {int(np.sum(labels))} / {len(labels)}."
        )
        return labels

    # ------------------------------------------------------------------
    # Private Validation & Utilities
    # ------------------------------------------------------------------

    def _validate_weights(self) -> None:
        """Validates channel weights sum to a sensible value.

        Raises:
            KANADAdapterError: If weights are both zero or negative.
        """
        total = self._vib_weight + self._temp_weight
        if total <= 0.0:
            raise KANADAdapterError(
                f"kan_ad_vib_weight ({self._vib_weight}) + "
                f"kan_ad_temp_weight ({self._temp_weight}) must be > 0."
            )
        if not (0.0 < self._vib_weight <= 1.0):
            raise KANADAdapterError(
                f"kan_ad_vib_weight must be in (0, 1], got {self._vib_weight}."
            )
        if not (0.0 < self._temp_weight <= 1.0):
            raise KANADAdapterError(
                f"kan_ad_temp_weight must be in (0, 1], got {self._temp_weight}."
            )

    @staticmethod
    def _validate_repository() -> None:
        """Validates that the official KAN-AD repository directory exists.

        Raises:
            KANADRepositoryNotFoundError: If integrations/kan_ad/ is missing or empty.
        """
        if not _KAN_AD_REPO_PATH.exists() or not any(_KAN_AD_REPO_PATH.iterdir()):
            msg = (
                f"Official KAN-AD repository not found at "
                f"'{_KAN_AD_REPO_PATH.resolve()}'. "
                "Clone the repository first:\n"
                "    git clone https://github.com/issaccv/KAN-AD integrations/kan_ad/"
            )
            logger.error(msg)
            raise KANADRepositoryNotFoundError(msg)

    @staticmethod
    def _inject_repository_path() -> None:
        """Adds the KAN-AD repository root to sys.path for importability."""
        repo_str = str(_KAN_AD_REPO_PATH.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
            logger.debug(f"Injected '{repo_str}' into sys.path for KAN-AD import.")

    def _validate_scaled_data(self, scaled_data: ScaledWindowData) -> None:
        """Validates ScaledWindowData dimensions and window size consistency.

        Args:
            scaled_data: Input to validate.

        Raises:
            KANADAdapterError: If windows are empty, wrong shape, or window
                dimension does not match configured kan_ad_window.
        """
        if scaled_data is None or scaled_data.scaled_windows is None:
            raise KANADAdapterError("ScaledWindowData is None.")

        windows = scaled_data.scaled_windows

        if windows.ndim != 3:
            raise KANADAdapterError(
                f"Expected 3-D windows (N, W, F), got shape {windows.shape}."
            )
        if windows.size == 0:
            raise KANADAdapterError("scaled_windows is empty.")

        actual_w = windows.shape[1]
        if actual_w != self._window_size:
            raise KANADAdapterError(
                f"Window size mismatch: ScaledWindowData has W={actual_w} but "
                f"KANADAdapter configured with kan_ad_window={self._window_size}. "
                "Ensure windowing.py window_size matches configs/train.yaml kan_ad_window."
            )

    def _assert_fitted(self) -> None:
        """Raises KANADNotFittedError if models have not been trained.

        Raises:
            KANADNotFittedError: If fit() has not been called.
        """
        if not self._is_fitted or self._model_vib is None or self._model_temp is None:
            msg = (
                "KANADAdapter has not been fitted. "
                "Call fit() before predict() or save()."
            )
            logger.error(msg)
            raise KANADNotFittedError(msg)

    @staticmethod
    def _resolve_artifact_path(filename: str) -> Path:
        """Resolves the full checkpoint path from config model directory.

        Args:
            filename: Checkpoint filename (e.g., 'kan_ad.pt').

        Returns:
            Absolute Path for the checkpoint.
        """
        model_dir = Path(getattr(config.environment, "model_path", "models/"))
        return model_dir / filename
