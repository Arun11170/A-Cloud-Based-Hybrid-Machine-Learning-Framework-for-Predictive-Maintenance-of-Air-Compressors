"""Unit tests for training/adapters/eilof_adapter.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from preprocessing.scaler import ScaledWindowData
from training.adapters.eilof_adapter import EILOFAdapter, EILOFNotFittedError, EILOFResult


@pytest.fixture
def mock_scaled_data() -> ScaledWindowData:
    scaled_windows = np.random.rand(5, 50, 4).astype(np.float32)
    timestamps = np.array([f"2026-07-29T10:00:{i:02d}Z" for i in range(5)])
    return ScaledWindowData(
        scaled_windows=scaled_windows,
        timestamps=timestamps,
        feature_names=["temperature", "acc_x", "acc_y", "acc_z"],
        window_size=50,
        stride=10,
        number_of_windows=5,
        scaler_name="standard",
    )


@patch("training.adapters.eilof_adapter.EILOFAdapter._verify_eilof_installed")
def test_eilof_adapter_fit_predict(mock_verify, mock_scaled_data):
    adapter = EILOFAdapter(k=5, threshold=90.0)

    # Mock internal model fit and score calculation
    adapter._model = MagicMock()
    adapter._is_fitted = True

    with patch("eilof.local_outlier_factor") as mock_lof:
        mock_lof.return_value = np.array([0.9, 1.2, 0.8, 2.5, 1.1])

        result: EILOFResult = adapter.predict(mock_scaled_data)

        assert isinstance(result, EILOFResult)
        assert len(result.scores) == 5
        assert len(result.labels) == 5
        assert result.labels[3] == 1  # 2.5 > threshold -> outlier


def test_eilof_adapter_unfitted_raises(mock_scaled_data):
    with patch("training.adapters.eilof_adapter.EILOFAdapter._verify_eilof_installed"):
        adapter = EILOFAdapter()
        with pytest.raises(EILOFNotFittedError):
            adapter.predict(mock_scaled_data)
