"""Unit tests for preprocessing/feature_engineering.py."""

from __future__ import annotations

import pandas as pd
import pytest

from preprocessing.feature_engineering import FeatureEngineer, InvalidInputError


@pytest.fixture
def clean_df() -> pd.DataFrame:
    data = []
    for i in range(20):
        data.append(
            {
                "id": i + 1,
                "created_at": f"2026-07-29T10:00:{i:02d}Z",
                "temperature": 40.0 + i * 0.1,
                "acc_x": 0.1,
                "acc_y": 0.2,
                "acc_z": 9.8,
            }
        )
    return pd.DataFrame(data)


def test_feature_engineering_computes_columns(clean_df):
    engineer = FeatureEngineer(rolling_window=5)
    out_df = engineer.compute_features(clean_df)

    assert "acc_magnitude" in out_df.columns
    assert "jerk_x" in out_df.columns
    assert "rolling_mean_acc" in out_df.columns
    assert "temperature_delta" in out_df.columns
    assert len(out_df) == len(clean_df)


def test_feature_engineering_empty_df():
    engineer = FeatureEngineer()
    with pytest.raises(InvalidInputError):
        engineer.compute_features(pd.DataFrame())
