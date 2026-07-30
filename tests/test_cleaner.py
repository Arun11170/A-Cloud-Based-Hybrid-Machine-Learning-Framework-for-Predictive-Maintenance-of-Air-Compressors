"""Unit tests for preprocessing/cleaner.py."""

from __future__ import annotations

import pandas as pd
import pytest

from preprocessing.cleaner import DataCleaner, DataCleaningError, InvalidSchemaError


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Valid row
            {"id": 1, "created_at": "2026-07-29T10:00:00Z", "temperature": 45.0, "acc_x": 0.1, "acc_y": 0.1, "acc_z": 9.8},
            # Duplicate timestamp
            {"id": 2, "created_at": "2026-07-29T10:00:00Z", "temperature": 45.0, "acc_x": 0.1, "acc_y": 0.1, "acc_z": 9.8},
            # NaN temperature
            {"id": 3, "created_at": "2026-07-29T10:00:02Z", "temperature": None, "acc_x": 0.1, "acc_y": 0.1, "acc_z": 9.8},
            # Out of bounds temperature (>125°C)
            {"id": 4, "created_at": "2026-07-29T10:00:03Z", "temperature": 150.0, "acc_x": 0.1, "acc_y": 0.1, "acc_z": 9.8},
            # Valid row 2
            {"id": 5, "created_at": "2026-07-29T10:00:04Z", "temperature": 46.0, "acc_x": 0.2, "acc_y": 0.2, "acc_z": 9.81},
        ]
    )


def test_cleaner_removes_invalid_rows(sample_raw_df):
    cleaner = DataCleaner()
    clean_df, report = cleaner.clean(sample_raw_df)

    assert len(clean_df) == 2
    assert report.rows_before == 5
    assert report.rows_after == 2
    assert report.duplicates_removed == 1
    assert report.missing_values_removed == 1
    assert report.invalid_rows_removed == 1


def test_cleaner_invalid_schema():
    cleaner = DataCleaner()
    invalid_df = pd.DataFrame([{"id": 1, "temperature": 40.0}])
    with pytest.raises(InvalidSchemaError):
        cleaner.clean(invalid_df)
