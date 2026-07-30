"""Unit tests for api/routes.py via FastAPI TestClient."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient
import pytest

from api.dependencies import get_model_manager
from api.routes import router
from fastapi import FastAPI
from training.model_manager import MachineHealthPrediction

app = FastAPI()
app.include_router(router)
client = TestClient(app)


@pytest.fixture
def mock_model_manager():
    manager = MagicMock()
    manager._is_loaded = True
    manager.verify.return_value = True
    manager._model_version = "1.0.0"

    manager.scaler.transform.return_value = MagicMock()
    manager.predict.return_value = MachineHealthPrediction(
        hybrid_score=np.array([0.45], dtype=np.float32),
        kan_score=np.array([0.1], dtype=np.float32),
        health_status=np.array(["HEALTHY"]),
        timestamps=np.array(["2026-07-29T10:00:00Z"]),
        window_indices=np.array([0]),
        model_version="1.0.0",
    )

    # Intermediate scores for prediction breakdown
    eilof_res = MagicMock()
    eilof_res.scores = np.array([0.8])
    manager.eilof_adapter.predict.return_value = eilof_res

    kan_res = MagicMock()
    kan_res.vibration_scores = np.array([0.1])
    kan_res.temperature_scores = np.array([0.05])
    manager.kan_ad_adapter.predict.return_value = kan_res

    return manager


def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"


def test_health_check(mock_model_manager):
    app.dependency_overrides[get_model_manager] = lambda: mock_model_manager
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    app.dependency_overrides.clear()


def test_predict_endpoint(mock_model_manager):
    app.dependency_overrides[get_model_manager] = lambda: mock_model_manager

    # Construct 50 samples to satisfy window generator minimum size
    samples = []
    for i in range(50):
        samples.append(
            {
                "temperature": 45.0,
                "acc_x": 0.1,
                "acc_y": -0.2,
                "acc_z": 9.8,
                "timestamp": "2026-07-29T10:00:00Z",
            }
        )

    payload = {"samples": samples}
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["health_status"] == "HEALTHY"
    assert data[0]["hybrid_score"] == pytest.approx(0.45)

    app.dependency_overrides.clear()
