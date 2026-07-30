"""Unit tests for preprocessing/fetcher.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from preprocessing.fetcher import DataFetcher, DataValidationError


@pytest.fixture
def mock_supabase_data() -> list[dict]:
    return [
        {
            "id": 1,
            "created_at": "2026-07-29T10:00:00Z",
            "temperature": 45.2,
            "acc_x": 0.1,
            "acc_y": -0.2,
            "acc_z": 9.8,
        },
        {
            "id": 2,
            "created_at": "2026-07-29T10:00:01Z",
            "temperature": 45.4,
            "acc_x": 0.12,
            "acc_y": -0.19,
            "acc_z": 9.81,
        },
    ]


@patch("preprocessing.fetcher.SupabaseClient")
def test_fetch_raw_data_success(mock_client_cls, mock_supabase_data):
    mock_instance = MagicMock()
    mock_instance.execute_query.return_value = mock_supabase_data
    mock_client_cls.return_value = mock_instance

    fetcher = DataFetcher(table_name="sensor_data")
    df = fetcher.fetch_raw_data()

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "temperature" in df.columns
    assert "acc_x" in df.columns


@patch("preprocessing.fetcher.SupabaseClient")
def test_fetch_raw_data_missing_columns(mock_client_cls):
    mock_instance = MagicMock()
    # Missing required 'acc_z' column
    mock_instance.execute_query.return_value = [
        {"id": 1, "created_at": "2026-07-29T10:00:00Z", "temperature": 45.2, "acc_x": 0.1, "acc_y": -0.2}
    ]
    mock_client_cls.return_value = mock_instance

    fetcher = DataFetcher(table_name="sensor_data")
    with pytest.raises(DataValidationError):
        fetcher.fetch_raw_data()
