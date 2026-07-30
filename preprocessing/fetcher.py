"""Raw Data Ingestion Module for AirCompressorAI.

Responsible exclusively for downloading raw sensor telemetry records from Supabase,
paginating large datasets, validating database schema compliance, and returning
a clean pandas DataFrame without applying feature processing or data cleaning.
"""

from __future__ import annotations

from typing import List, Optional
import pandas as pd

from utils.config_loader import config
from utils.logger import get_logger
from utils.supabase_client import SupabaseClient, SupabaseError

logger = get_logger(__name__)

REQUIRED_COLUMNS: set[str] = {
    "id",
    "created_at",
    "temperature",
    "acc_x",
    "acc_y",
    "acc_z",
}


class DataFetchError(Exception):
    """Base exception for data fetching operations."""

    pass


class DataValidationError(DataFetchError):
    """Raised when fetched telemetry data fails schema or structure validation."""

    pass


class DataFetcher:
    """Ingestion component to fetch raw telemetry from Supabase cloud database."""

    def __init__(self, table_name: Optional[str] = None) -> None:
        """Initializes DataFetcher.

        Args:
            table_name: Optional target table name override. Defaults to config setting.
        """
        self.table_name: str = table_name or getattr(
            config.environment, "supabase_table", "sensor_data"
        )
        self.supabase_client = SupabaseClient()

    def fetch_raw_data(
        self,
        batch_size: int = 1000,
        max_records: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetches all raw telemetry records from Supabase using automatic pagination.

        Args:
            batch_size: Number of records to request per pagination chunk.
            max_records: Optional cap on total records to retrieve.

        Returns:
            Pandas DataFrame containing raw sensor readings sorted by created_at.

        Raises:
            DataFetchError: If database query or network connection fails, or data is empty.
            DataValidationError: If returned schema is missing required columns.
        """
        logger.info(
            f"Initiating raw telemetry download from Supabase table '{self.table_name}'."
        )

        all_rows: List[dict] = []
        offset: int = 0

        try:
            while True:
                fetch_limit = batch_size
                if max_records and len(all_rows) + batch_size > max_records:
                    fetch_limit = max_records - len(all_rows)

                if fetch_limit <= 0:
                    break

                end_range = offset + fetch_limit - 1
                logger.debug(
                    f"Fetching batch: range({offset}, {end_range}) from '{self.table_name}'."
                )

                response = (
                    self.supabase_client.table(self.table_name)
                    .select("*")
                    .order("created_at", desc=False)
                    .range(offset, end_range)
                    .execute()
                )

                data_chunk = response.data if response and hasattr(response, "data") else []

                if not data_chunk:
                    break

                all_rows.extend(data_chunk)
                logger.debug(f"Retrieved {len(data_chunk)} records (Total: {len(all_rows)}).")

                if len(data_chunk) < fetch_limit:
                    break

                offset += fetch_limit

        except SupabaseError as err:
            msg = f"Supabase SDK failure during data retrieval: {err}"
            logger.error(msg)
            raise DataFetchError(msg) from err
        except Exception as err:
            msg = f"Unexpected error while querying Supabase table '{self.table_name}': {err}"
            logger.error(msg)
            raise DataFetchError(msg) from err

        if not all_rows:
            msg = f"No telemetry records found in Supabase table '{self.table_name}'."
            logger.error(msg)
            raise DataFetchError(msg)

        logger.info(f"Successfully downloaded {len(all_rows)} raw records.")

        # Convert to pandas DataFrame
        df = pd.DataFrame(all_rows)

        # Validate schema and required columns
        self._validate_schema(df)

        # Convert created_at column to datetime
        df["created_at"] = pd.to_datetime(df["created_at"])
        df.sort_values(by="created_at", ascending=True, inplace=True)
        df.reset_index(drop=True, inplace=True)

        logger.info(
            f"Successfully validated DataFrame ({df.shape[0]} rows, {df.shape[1]} columns). "
            f"Time range: {df['created_at'].min()} to {df['created_at'].max()}."
        )

        return df

    def _validate_schema(self, df: pd.DataFrame) -> None:
        """Validates that the returned DataFrame contains all required sensor columns.

        Args:
            df: Raw DataFrame retrieved from database.

        Raises:
            DataValidationError: If any required column is missing.
        """
        missing_columns = REQUIRED_COLUMNS - set(df.columns)
        if missing_columns:
            msg = (
                f"Dataset validation failed. Missing required columns: {sorted(list(missing_columns))}. "
                f"Expected: {sorted(list(REQUIRED_COLUMNS))}."
            )
            logger.error(msg)
            raise DataValidationError(msg)


def fetch_sensor_data(max_records: Optional[int] = None) -> pd.DataFrame:
    """Convenience function to fetch raw sensor telemetry DataFrame.

    Args:
        max_records: Optional limit on total records to fetch.

    Returns:
        Pandas DataFrame containing raw sensor telemetry.
    """
    fetcher = DataFetcher()
    return fetcher.fetch_raw_data(max_records=max_records)
