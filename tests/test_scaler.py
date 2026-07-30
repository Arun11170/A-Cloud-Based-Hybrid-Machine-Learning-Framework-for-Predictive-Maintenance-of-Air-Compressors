"""Unit tests for preprocessing/scaler.py."""

from __future__ import annotations

import numpy as np
import pytest

from preprocessing.scaler import FeatureScaler, ScaledWindowData, ScalerNotFittedError
from preprocessing.windowing import WindowedData


@pytest.fixture
def mock_windowed_data() -> WindowedData:
    windows = np.random.rand(10, 50, 4).astype(np.float32)
    timestamps = np.array([f"2026-07-29T10:00:{i:02d}Z" for i in range(10)])
    return WindowedData(
        windows=windows,
        timestamps=timestamps,
        feature_names=["temperature", "acc_x", "acc_y", "acc_z"],
        window_size=50,
        stride=10,
        number_of_windows=10,
    )


def test_scaler_fit_transform(mock_windowed_data):
    scaler = FeatureScaler(scaler_type="standard")
    scaled: ScaledWindowData = scaler.fit_transform(mock_windowed_data)

    assert isinstance(scaled, ScaledWindowData)
    assert scaled.scaled_windows.shape == (10, 50, 4)
    assert scaled.scaler_name == "standard"
    assert scaler.is_fitted


def test_scaler_transform_before_fit(mock_windowed_data):
    scaler = FeatureScaler(scaler_type="standard")
    with pytest.raises(ScalerNotFittedError):
        scaler.transform(mock_windowed_data)
