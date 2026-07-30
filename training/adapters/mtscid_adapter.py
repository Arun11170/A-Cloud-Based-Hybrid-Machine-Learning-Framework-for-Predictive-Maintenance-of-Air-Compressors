"""MtsCID Adapter for AirCompressorAI.

Wraps the official MtsCID repository (located in integrations/mtscid/)
without modifying any repository files.

MtsCID (Multivariate Time-Series Channels Inter-Dependence) models multi-channel
time-series windows directly using dual-branch encoders (intra-channel and inter-channel
transformers/convolutions) and a memory-guided latent space.

This adapter bypasses the repository's file-based CSV data loaders (get_loader_segment)
and Solver disk dependencies. It constructs PyTorch DataLoaders directly from the in-memory
ScaledWindowData object (tensor shape: B x L x C) and executes training/inference
using MtsCID's native TransformerVar architecture, loss functions, and memory matrices.

Integration:
    Cloned repository path: integrations/mtscid/
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from preprocessing.scaler import ScaledWindowData
from utils.logger import get_logger

logger = get_logger(__name__)

# Absolute path to the cloned MtsCID repository
_MTSCID_REPO_PATH: Path = Path("integrations/mtscid").resolve()

# Dynamic import of MtsCID modules while preserving sys.path
def _import_mtscid_components() -> Tuple[Any, Any, Any, Any, Any]:
    """Imports official MtsCID model and helper components from integrations/mtscid/.

    Resolves namespace collisions between AirCompressorAI's top-level packages (e.g. utils)
    and MtsCID's internal packages by extending sys.modules['utils'].__path__.

    Returns:
        Tuple containing (TransformerVar, GatheringLoss, EntropyLoss, PolynomialDecayLR, harmonic_loss_compute).

    Raises:
        MtsCIDRepositoryNotFoundError: If integrations/mtscid/ is missing or invalid.
    """
    if not _MTSCID_REPO_PATH.exists() or not (_MTSCID_REPO_PATH / "model" / "Transformer.py").exists():
        raise MtsCIDRepositoryNotFoundError(
            f"MtsCID repository not found at '{_MTSCID_REPO_PATH}'. "
            "Please ensure 'integrations/mtscid/' exists and contains the model source."
        )

    repo_str = str(_MTSCID_REPO_PATH)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    # Resolve namespace collision for 'utils' package by prepending MtsCID's utils path
    mtscid_utils_path = str((_MTSCID_REPO_PATH / "utils").resolve())
    if "utils" not in sys.modules:
        try:
            import utils  # noqa: F401
        except ImportError:
            pass

    if "utils" in sys.modules and hasattr(sys.modules["utils"], "__path__"):
        utils_mod = sys.modules["utils"]
        if mtscid_utils_path in utils_mod.__path__:
            utils_mod.__path__.remove(mtscid_utils_path)
        utils_mod.__path__.insert(0, mtscid_utils_path)

        spec = getattr(utils_mod, "__spec__", None)
        if spec is not None and getattr(spec, "submodule_search_locations", None) is not None:
            if mtscid_utils_path in spec.submodule_search_locations:
                spec.submodule_search_locations.remove(mtscid_utils_path)
            spec.submodule_search_locations.insert(0, mtscid_utils_path)

    # Provide dummy stub for optional kmeans_pytorch if not installed in environment
    if "kmeans_pytorch" not in sys.modules:
        try:
            import kmeans_pytorch  # type: ignore  # noqa: F401
        except ImportError:
            import types
            dummy_kmeans = types.ModuleType("kmeans_pytorch")
            dummy_kmeans.kmeans = None  # type: ignore
            sys.modules["kmeans_pytorch"] = dummy_kmeans

    try:
        from model.Transformer import TransformerVar
        from model.embedding import TokenEmbedding
        from model.loss_functions import EntropyLoss, GatheringLoss
        from model.lr import PolynomialDecayLR
        from utils.utils import harmonic_loss_compute

        # Patch TokenEmbedding.__init__ to ensure multiscale_patch_size divides n_window evenly
        orig_token_emb_init = TokenEmbedding.__init__
        def _patched_token_emb_init(self, *args, **kwargs):
            n_window = kwargs.get("n_window", args[2] if len(args) > 2 else 100)
            patch_size = kwargs.get("multiscale_patch_size", [10, 20])
            valid_patches = [p for p in patch_size if n_window % p == 0]
            if not valid_patches:
                candidate_patch_sizes = [5, 10, 25, 50]
                valid_patches = [p for p in candidate_patch_sizes if n_window % p == 0]
                if not valid_patches:
                    valid_patches = [10] if n_window >= 10 else [n_window]
            kwargs["multiscale_patch_size"] = valid_patches
            orig_token_emb_init(self, *args, **kwargs)

        TokenEmbedding.__init__ = _patched_token_emb_init

        # Patch PolynomialDecayLR.__init__ for PyTorch 2.x _LRScheduler signature compatibility
        def _patched_poly_lr_init(
            self,
            optimizer,
            warmup_updates,
            tot_updates,
            lr,
            end_lr,
            power,
            last_epoch=-1,
            verbose=False,
        ):
            self.warmup_updates = warmup_updates
            self.tot_updates = tot_updates
            self.lr = lr
            self.end_lr = end_lr
            self.power = power
            torch.optim.lr_scheduler._LRScheduler.__init__(self, optimizer, last_epoch=last_epoch)

        PolynomialDecayLR.__init__ = _patched_poly_lr_init

        return TransformerVar, GatheringLoss, EntropyLoss, PolynomialDecayLR, harmonic_loss_compute
    except Exception as exc:
        raise MtsCIDRepositoryNotFoundError(
            f"Failed to import required components from MtsCID repository at '{_MTSCID_REPO_PATH}': {exc}"
        ) from exc






# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class MtsCIDAdapterError(Exception):
    """Base exception for MtsCID adapter operations."""


class MtsCIDRepositoryNotFoundError(MtsCIDAdapterError):
    """Raised when the official MtsCID repository is missing or unimportable."""


class MtsCIDNotFittedError(MtsCIDAdapterError):
    """Raised when predict() or save() is invoked before fit()."""


class MtsCIDTrainingError(MtsCIDAdapterError):
    """Raised when an error occurs during model training."""


class MtsCIDPredictionError(MtsCIDAdapterError):
    """Raised when an error occurs during model inference."""


class MtsCIDArtifactError(MtsCIDAdapterError):
    """Raised when saving or loading a model checkpoint fails."""


# ---------------------------------------------------------------------------
# Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MtsCIDResult:
    """Immutable container for MtsCID anomaly detection output.

    Score convention (project-wide):
        Higher score = more anomalous.

    Attributes:
        scores: Per-window composite anomaly scores. Shape: (num_windows,).
        labels: Binary anomaly labels per window (1 = anomaly, 0 = normal). Shape: (num_windows,).
        timestamps: Timestamps associated with each window. Shape: (num_windows,).
        window_indices: Integer index of each window. Shape: (num_windows,).
    """

    scores: np.ndarray
    labels: np.ndarray
    timestamps: np.ndarray
    window_indices: np.ndarray


# ---------------------------------------------------------------------------
# Adapter Implementation
# ---------------------------------------------------------------------------

class MtsCIDAdapter:
    """Production-ready adapter wrapping MtsCID for AirCompressorAI.

    Responsibilities:
        - Validates repository availability in integrations/mtscid/.
        - Bypasses disk-based CSV loaders (get_loader_segment) by creating PyTorch
          DataLoaders directly from ScaledWindowData in memory (shape: B x L x C).
        - Executes training and inference using the official TransformerVar model,
          GatheringLoss, EntropyLoss, and harmonic_loss_compute functions.
        - Provides save/load functionality to models/mtscid.pt.
    """

    def __init__(
        self,
        win_size: int = 100,
        d_model: Optional[int] = None,
        input_c: Optional[int] = None,
        output_c: Optional[int] = None,
        batch_size: int = 64,
        num_epochs: int = 20,
        peak_lr: float = 2e-3,
        end_lr: float = 5e-5,
        weight_decay: float = 5e-5,
        warmup_epoch: int = 0,
        patience: int = 10,
        alpha: float = 1.0,
        temperature: float = 0.1,
        contamination: float = 0.05,
        aggregation: str = "normal_mean",
        device: Optional[str] = None,
    ) -> None:
        """Initializes the MtsCIDAdapter with model and training hyperparameters.

        Args:
            win_size: Sequence window size expected by MtsCID.
            d_model: Latent feature dimension. If None, set dynamically from input channels.
            input_c: Number of input channels. If None, set dynamically from input data.
            output_c: Number of output channels. If None, set equal to input_c.
            batch_size: Batch size for training and inference DataLoaders.
            num_epochs: Maximum training epochs.
            peak_lr: Initial learning rate for PolynomialDecayLR.
            end_lr: Target final learning rate.
            weight_decay: Weight decay penalty for AdamW optimizer.
            warmup_epoch: Warmup epochs for learning rate scheduler.
            patience: Early stopping patience epochs.
            alpha: Loss weight scaling for EntropyLoss.
            temperature: Temperature parameter for memory gathering loss.
            contamination: Expected anomaly ratio (0.0 to 0.5) for percentile thresholding.
            aggregation: Aggregation mode for harmonic loss compute ('normal_mean', 'mean', 'max', etc.).
            device: PyTorch device ('cuda:0', 'cpu', etc.). Auto-detected if None.
        """
        self.win_size = win_size
        self.d_model = d_model
        self.input_c = input_c
        self.output_c = output_c
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.peak_lr = peak_lr
        self.end_lr = end_lr
        self.weight_decay = weight_decay
        self.warmup_epoch = warmup_epoch
        self.patience = patience
        self.alpha = alpha
        self.temperature = temperature
        self.contamination = contamination
        self.aggregation = aggregation

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model: Optional[nn.Module] = None
        self._threshold: Optional[float] = None
        self._is_fitted: bool = False
        self._config: Dict[str, Any] = {}

    def _build_config(self, input_c: int, win_size: int) -> Dict[str, Any]:
        """Constructs the official configuration dictionary required by TransformerVar.

        Args:
            input_c: Number of channel features.
            win_size: Sequence length of input window.

        Returns:
            Dictionary of model options matching MtsCID's expected schema.
        """
        d_model = self.d_model if self.d_model is not None else input_c
        output_c = self.output_c if self.output_c is not None else input_c

        candidate_patch_sizes = [5, 10, 20, 25]
        patch_size = [p for p in candidate_patch_sizes if win_size % p == 0]
        if not patch_size:
            patch_size = [10] if win_size >= 10 else [win_size]

        return {
            "input_c": input_c,
            "output_c": output_c,
            "d_model": d_model,
            "win_size": win_size,
            "encoder_layers": 1,
            "branches_group_embedding": "False_False",
            "multiscale_kernel_size": [5],
            "multiscale_patch_size": patch_size,
            "branch1_networks": ["fc_linear", "intra_fc_transformer", "multiscale_ts_attention"],
            "branch1_match_dimension": "first",
            "branch2_networks": ["multiscale_conv1d", "inter_fc_transformer"],
            "branch2_match_dimension": "first",
            "decoder_networks": ["linear"],
            "decoder_layers": 1,
            "decoder_group_embedding": "False",
            "embedding_init": "normal",
            "memory_guided": "sinusoid",
            "temperature": self.temperature,
            "aggregation": self.aggregation,
            "device": torch.device(self.device),
        }

    def fit(self, data: ScaledWindowData) -> MtsCIDAdapter:
        """Trains the MtsCID model directly from in-memory ScaledWindowData.

        Bypasses repository CSV loaders and trains via PyTorch DataLoaders.

        Args:
            data: In-memory window dataset containing scaled_windows of shape (B, L, C).

        Returns:
            Self instance marked as fitted.

        Raises:
            MtsCIDTrainingError: If training fails or input shape is invalid.
        """
        logger.info("Initializing MtsCID fit from ScaledWindowData...")
        windows = data.scaled_windows

        if windows.ndim != 3:
            raise MtsCIDTrainingError(
                f"Expected 3D input tensor (B, L, C), got array with shape {windows.shape}."
            )

        num_windows, win_len, num_channels = windows.shape

        if win_len != self.win_size:
            logger.warning(
                f"Input window length ({win_len}) differs from default win_size ({self.win_size}). "
                f"Updating adapter win_size to {win_len}."
            )
            self.win_size = win_len

        self.input_c = num_channels
        self.output_c = num_channels if self.output_c is None else self.output_c

        TransformerVar, _, EntropyLoss, PolynomialDecayLR, _ = _import_mtscid_components()

        self._config = self._build_config(input_c=num_channels, win_size=self.win_size)

        try:
            self.model = TransformerVar(self._config)
            self.model.to(self.device)
        except Exception as exc:
            raise MtsCIDTrainingError(f"Failed to instantiate MtsCID TransformerVar model: {exc}") from exc

        # Prepare PyTorch DataLoader from in-memory tensor
        tensor_x = torch.from_numpy(windows).float()
        dataset = TensorDataset(tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.peak_lr,
            weight_decay=self.weight_decay,
        )

        total_updates = max(1, self.num_epochs * len(loader))
        warmup_updates = self.warmup_epoch * len(loader)

        scheduler = PolynomialDecayLR(
            optimizer,
            warmup_updates=warmup_updates,
            tot_updates=total_updates,
            lr=self.peak_lr,
            end_lr=self.end_lr,
            power=1.0,
        )

        entropy_loss_fn = EntropyLoss()
        rec_loss_fn = nn.MSELoss(reduction="none")

        best_loss = float("inf")
        best_state_dict = None
        patience_counter = 0

        self.model.train()
        logger.info(
            f"Training MtsCID for up to {self.num_epochs} epochs on device '{self.device}' "
            f"({num_windows} windows, shape: {windows.shape})..."
        )

        try:
            for epoch in range(1, self.num_epochs + 1):
                epoch_loss_sum = 0.0
                batch_count = 0

                for (batch_x,) in loader:
                    batch_x = batch_x.to(self.device)
                    optimizer.zero_grad()

                    output_dict = self.model(batch_x, mode="train")
                    out = output_dict["out"]
                    attn = output_dict["attn"]

                    rec_loss = rec_loss_fn(out, batch_x).mean()
                    attn_loss = (
                        torch.zeros_like(rec_loss)
                        if attn is None
                        else entropy_loss_fn(attn) * self.alpha
                    )

                    loss = rec_loss + attn_loss
                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                    epoch_loss_sum += loss.item()
                    batch_count += 1

                avg_epoch_loss = epoch_loss_sum / max(1, batch_count)

                if avg_epoch_loss < best_loss:
                    best_loss = avg_epoch_loss
                    best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    logger.info(f"Early stopping triggered at epoch {epoch} (best loss: {best_loss:.6f}).")
                    break

            if best_state_dict is not None:
                self.model.load_state_dict({k: v.to(self.device) for k, v in best_state_dict.items()})

            self._is_fitted = True
            logger.info("MtsCID model fitting completed successfully.")
            return self

        except Exception as exc:
            raise MtsCIDTrainingError(f"Error encountered during MtsCID model training loop: {exc}") from exc

    def predict(self, data: ScaledWindowData) -> MtsCIDResult:
        """Executes inference on ScaledWindowData and calculates anomaly scores.

        Args:
            data: In-memory window dataset containing scaled_windows of shape (B, L, C).

        Returns:
            MtsCIDResult containing per-window anomaly scores, binary labels, timestamps, and indices.

        Raises:
            MtsCIDNotFittedError: If model has not been trained yet.
            MtsCIDPredictionError: If inference fails.
        """
        if not self._is_fitted or self.model is None:
            raise MtsCIDNotFittedError("MtsCIDAdapter must be fitted using fit() before calling predict().")

        windows = data.scaled_windows
        if windows.ndim != 3:
            raise MtsCIDPredictionError(
                f"Expected 3D input tensor (B, L, C), got array with shape {windows.shape}."
            )

        _, GatheringLoss, _, _, harmonic_loss_compute = _import_mtscid_components()

        tensor_x = torch.from_numpy(windows).float()
        dataset = TensorDataset(tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False)

        rec_criterion = nn.MSELoss(reduction="none")
        gathering_loss_fn = GatheringLoss(reduction="none", memto_framework=True)

        self.model.eval()
        window_scores_list = []

        logger.info(f"Running MtsCID inference on {len(windows)} windows...")

        try:
            with torch.no_grad():
                for (batch_x,) in loader:
                    batch_x = batch_x.to(self.device)
                    output_dict = self.model(batch_x, mode="test")

                    output = output_dict["out"]
                    queries = output_dict["queries"]
                    mem_items = output_dict["mem"]

                    rec_loss = rec_criterion(batch_x, output)
                    latent_score = torch.softmax(
                        gathering_loss_fn(queries, mem_items) / self.temperature,
                        dim=-1,
                    )

                    loss = harmonic_loss_compute(rec_loss, latent_score, self.aggregation)
                    batch_scores = loss.detach().cpu().numpy()

                    # Aggregate loss per window if score is multi-dimensional
                    if batch_scores.ndim > 1:
                        batch_scores = batch_scores.mean(axis=tuple(range(1, batch_scores.ndim)))

                    window_scores_list.append(batch_scores)

            scores = np.concatenate(window_scores_list, axis=0)

            # Determine anomaly threshold based on contamination percentile
            cutoff_percentile = 100.0 - (self.contamination * 100.0)
            self._threshold = float(np.percentile(scores, cutoff_percentile))
            labels = (scores > self._threshold).astype(int)

            timestamps = getattr(data, "timestamps", np.arange(len(scores)))
            window_indices = np.arange(len(scores))

            logger.info(
                f"Inference completed. Calculated {len(scores)} window scores "
                f"(threshold: {self._threshold:.6f}, anomalies: {labels.sum()})."
            )

            return MtsCIDResult(
                scores=scores,
                labels=labels,
                timestamps=timestamps,
                window_indices=window_indices,
            )

        except Exception as exc:
            raise MtsCIDPredictionError(f"Error encountered during MtsCID prediction: {exc}") from exc

    def fit_predict(self, data: ScaledWindowData) -> MtsCIDResult:
        """Fits the MtsCID model and returns predictions on the dataset.

        Args:
            data: In-memory window dataset.

        Returns:
            MtsCIDResult containing anomaly scores and labels.
        """
        return self.fit(data).predict(data)

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Saves a standalone PyTorch checkpoint for the MtsCIDAdapter.

        Args:
            path: Destination file path. Defaults to 'models/mtscid.pt'.

        Returns:
            Path object pointing to the saved checkpoint.

        Raises:
            MtsCIDNotFittedError: If saving before fitting.
            MtsCIDArtifactError: If checkpoint serialization fails.
        """
        if not self._is_fitted or self.model is None:
            raise MtsCIDNotFittedError("Cannot save an unfitted MtsCIDAdapter instance.")

        save_path = Path(path) if path is not None else Path("models/mtscid.pt")

        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_payload = {
                "model_state_dict": self.model.state_dict(),
                "config": self._config,
                "win_size": self.win_size,
                "input_c": self.input_c,
                "output_c": self.output_c,
                "threshold": self._threshold,
                "hyperparameters": {
                    "batch_size": self.batch_size,
                    "num_epochs": self.num_epochs,
                    "peak_lr": self.peak_lr,
                    "end_lr": self.end_lr,
                    "weight_decay": self.weight_decay,
                    "alpha": self.alpha,
                    "temperature": self.temperature,
                    "contamination": self.contamination,
                    "aggregation": self.aggregation,
                },
                "is_fitted": self._is_fitted,
            }
            torch.save(checkpoint_payload, save_path)
            logger.info(f"Successfully saved MtsCID model checkpoint to '{save_path}'.")
            return save_path

        except Exception as exc:
            raise MtsCIDArtifactError(f"Failed to save MtsCID model checkpoint to '{save_path}': {exc}") from exc

    def load(self, path: Optional[Union[str, Path]] = None) -> MtsCIDAdapter:
        """Loads a saved MtsCIDAdapter checkpoint from disk.

        Args:
            path: Source checkpoint file path. Defaults to 'models/mtscid.pt'.

        Returns:
            Self instance restored with checkpoint state.

        Raises:
            MtsCIDArtifactError: If checkpoint loading fails or file does not exist.
        """
        load_path = Path(path) if path is not None else Path("models/mtscid.pt")

        if not load_path.exists():
            raise MtsCIDArtifactError(f"MtsCID model checkpoint file not found at '{load_path}'.")

        TransformerVar, _, _, _, _ = _import_mtscid_components()

        try:
            checkpoint = torch.load(load_path, map_location=self.device)
            self._config = checkpoint["config"]
            self.win_size = checkpoint.get("win_size", self._config.get("win_size"))
            self.input_c = checkpoint.get("input_c", self._config.get("input_c"))
            self.output_c = checkpoint.get("output_c", self._config.get("output_c"))
            self._threshold = checkpoint.get("threshold")

            self.model = TransformerVar(self._config)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)

            self._is_fitted = checkpoint.get("is_fitted", True)
            logger.info(f"Successfully loaded MtsCID model checkpoint from '{load_path}'.")
            return self

        except Exception as exc:
            raise MtsCIDArtifactError(f"Failed to load MtsCID model checkpoint from '{load_path}': {exc}") from exc
