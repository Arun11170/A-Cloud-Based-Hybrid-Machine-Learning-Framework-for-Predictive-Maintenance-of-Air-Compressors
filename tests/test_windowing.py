"""Unit tests for preprocessing/windowing.py."""

from __future__ import annotations

import pandas as pd
import pytest

from preprocessing.windowing import InsufficientDataError, SlidingWindowGenerator, WindowedData


@pytest.fixture
def feature_df() -> pd.DataFrame:
    data = []
    for i in range(100):
        data.append(
            {
                "id": i + 1,
                "created_at": f"2026-07-29T10:{i//60:02d}:{i%60:02d}Z",
                "temperature": 40.0,
                "acc_x": 0.1,
                "acc_y": 0.2,
                "acc_z": 9.8,
                "acc_magnitude": 9.802,
            }
        )
    return pd.DataFrame(data)


def test_sliding_window_generation(feature_df):
    gen = SlidingWindowGenerator(window_size=50, stride=10)
    w_data: WindowedData = gen.generate_windows(feature_df)

    assert isinstance(w_data, WindowedData)
    assert w_data.window_size == 50
    assert w_data.stride == 10
    # For 100 rows, window 50, stride 10 -> (100 - 50)//10 + 1 = 6 windows
    assert w_data.number_of_windows == 6
    assert w_data.windows.shape == (6, 50, 4)  # 4 numeric features
    assert len(w_data.timestamps) == 6


def test_sliding_window_insufficient_data():
    gen = SlidingWindowGenerator(window_size=50, stride=10)
    small_df = pd.DataFrame([{"id": 1, "created_at": "2026-07-29T10:00:00Z", "temperature": 40.0}])
    with pytest.raises(InsufficientDataError):
        gen.generate_windows(small_df)
