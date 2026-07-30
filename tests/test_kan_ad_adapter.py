"""Unit tests for training/adapters/kan_ad_adapter.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from preprocessing.scaler import ScaledWindowData
from training.adapters.kan_ad_adapter import KANADAdapter, KANADNotFittedError, KANADResult


@pytest.fixture
def mock_scaled_data() -> ScaledWindowData:
    scaled_windows = np.random.rand(4, 50, 2).astype(np.float32)
    timestamps = np.array([f"2026-07-29T10:00:{i:02d}Z" for i in range(4)])
    return ScaledWindowData(
        scaled_windows=scaled_windows,
        timestamps=timestamps,
        feature_names=["acc_magnitude", "temperature"],
        window_size=50,
        stride=10,
        number_of_windows=4,
        scaler_name="standard",
    )


@patch("training.adapters.kan_ad_adapter.KANADAdapter._validate_repository")
@patch("training.adapters.kan_ad_adapter.KANADAdapter._inject_repository_path")
def test_kan_ad_adapter_predict(mock_inject, mock_validate_repo, mock_scaled_data):
    adapter = KANADAdapter(
        vib_feature="acc_magnitude",
        temp_feature="temperature",
        window_size=50,
        vib_weight=0.5,
        temp_weight=0.5,
    )

    # Mock fitted PyTorch models
    mock_model_vib = MagicMock()
    mock_model_temp = MagicMock()

    adapter._model_vib = mock_model_vib
    adapter._model_temp = mock_model_temp
    adapter._is_fitted = True

    with patch.object(adapter, "_compute_reconstruction_errors") as mock_recon:
        mock_recon.side_effect = [
            np.array([0.1, 0.2, 0.5, 0.9], dtype=np.float32),  # Vib errors
            np.array([0.05, 0.1, 0.2, 0.8], dtype=np.float32),  # Temp errors
        ]

        res: KANADResult = adapter.predict(mock_scaled_data)

        assert isinstance(res, KANADResult)
        assert len(res.vibration_scores) == 4
        assert len(res.temperature_scores) == 4
        assert res.combined_score[3] == pytest.approx(0.85)


def test_kan_ad_adapter_unfitted_raises(mock_scaled_data):
    with patch("training.adapters.kan_ad_adapter.KANADAdapter._validate_repository"), patch(
        "training.adapters.kan_ad_adapter.KANADAdapter._inject_repository_path"
    ):
        adapter = KANADAdapter(window_size=50)
        with pytest.raises(KANADNotFittedError):
            adapter.predict(mock_scaled_data)
