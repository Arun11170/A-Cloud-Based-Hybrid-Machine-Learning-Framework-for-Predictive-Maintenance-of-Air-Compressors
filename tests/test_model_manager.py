"""Unit tests for training/model_manager.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from preprocessing.scaler import ScaledWindowData
from training.adapters.eilof_adapter import EILOFResult
from training.adapters.kan_ad_adapter import KANADResult
from training.fusion import FusionResult
from training.model_manager import MachineHealthPrediction, ModelManager, ModelManagerError


@pytest.fixture
def mock_scaled_data() -> ScaledWindowData:
    return ScaledWindowData(
        scaled_windows=np.random.rand(3, 50, 4).astype(np.float32),
        timestamps=np.array(["t1", "t2", "t3"]),
        feature_names=["temperature", "acc_x", "acc_y", "acc_z"],
        window_size=50,
        stride=10,
        number_of_windows=3,
        scaler_name="standard",
    )


@patch("training.model_manager.FeatureScaler")
@patch("training.model_manager.EILOFAdapter")
@patch("training.model_manager.KANADAdapter")
@patch("training.model_manager.HybridFusionEngine")
def test_model_manager_predict_pipeline(
    mock_fusion_cls, mock_kan_cls, mock_eilof_cls, mock_scaler_cls, mock_scaled_data
):
    manager = ModelManager(auto_load=False)

    manager.scaler = MagicMock()
    manager.scaler.is_fitted = True

    mock_eilof = MagicMock()
    mock_eilof.predict.return_value = EILOFResult(
        scores=np.array([1.0, 1.1, 1.2]),
        labels=np.array([0, 0, 0]),
        timestamps=mock_scaled_data.timestamps,
        window_indices=np.array([0, 1, 2]),
    )
    manager.eilof_adapter = mock_eilof

    mock_kan = MagicMock()
    mock_kan.predict.return_value = KANADResult(
        vibration_scores=np.array([0.1, 0.2, 0.3]),
        temperature_scores=np.array([0.05, 0.1, 0.15]),
        combined_score=np.array([0.075, 0.15, 0.225]),
        labels=np.array([0, 0, 0]),
        timestamps=mock_scaled_data.timestamps,
        window_indices=np.array([0, 1, 2]),
    )
    manager.kan_ad_adapter = mock_kan

    mock_fusion = MagicMock()
    mock_fusion.fuse.return_value = FusionResult(
        hybrid_scores=np.array([0.5, 0.6, 0.7]),
        kan_scores=np.array([0.075, 0.15, 0.225]),
        health_status=np.array(["HEALTHY", "HEALTHY", "HEALTHY"]),
        timestamps=mock_scaled_data.timestamps,
        window_indices=np.array([0, 1, 2]),
    )
    manager.fusion_engine = mock_fusion
    manager._is_loaded = True

    pred: MachineHealthPrediction = manager.predict(mock_scaled_data)

    assert isinstance(pred, MachineHealthPrediction)
    assert len(pred.hybrid_score) == 3
    assert pred.health_status[0] == "HEALTHY"


def test_model_manager_unloaded_raises(mock_scaled_data):
    manager = ModelManager(auto_load=False)
    with pytest.raises(ModelManagerError):
        manager.predict(mock_scaled_data)
