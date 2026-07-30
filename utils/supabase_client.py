"""Supabase Connection Manager for AirCompressorAI.

Provides a thread-safe singleton wrapper around the official Supabase Python SDK,
managing authentication, connection lifecycle, error handling, and health verification.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from supabase import Client, create_client
from supabase.lib.client_options import ClientOptions

from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)


class SupabaseError(Exception):
    """Base exception for all Supabase integration errors."""

    pass


class SupabaseConnectionError(SupabaseError):
    """Raised when Supabase database connection or network request fails."""

    pass


class SupabaseAuthenticationError(SupabaseError):
    """Raised when Supabase URL or Key authentication credentials are invalid."""

    pass


class SupabaseClient:
    """Singleton Manager for Supabase Cloud Database Client.

    Guarantees thread-safe single-instance connection creation, avoiding connection leakage
    and re-authentication overhead.
    """

    _instance: Optional[SupabaseClient] = None
    _client: Optional[Client] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> SupabaseClient:
        """Enforces thread-safe singleton instance creation."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initializes Supabase connection if not already created."""
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._connect()

    def _connect(self) -> None:
        """Initializes the official Supabase Client using loaded configuration.

        Raises:
            SupabaseAuthenticationError: If credentials are missing or invalid.
            SupabaseConnectionError: If connection initialization fails.
        """
        url: str = getattr(config.environment, "supabase_url", "")
        key: str = getattr(config.environment, "supabase_key", "")

        if not url or not key or "your-supabase" in url:
            msg = "Supabase URL or Key missing/unconfigured in environment settings."
            logger.error(msg)
            raise SupabaseAuthenticationError(msg)

        try:
            logger.info(f"Initializing Supabase client targeting endpoint: {url}")
            self._client = create_client(url, key)
            logger.info("Supabase client successfully initialized.")
        except Exception as err:
            msg = f"Failed to initialize Supabase client: {err}"
            logger.error(msg)
            raise SupabaseConnectionError(msg) from err

    def get_client(self) -> Client:
        """Returns the active official Supabase Client instance.

        Returns:
            Configured Supabase Client instance.

        Raises:
            SupabaseConnectionError: If client instance is uninitialized.
        """
        if self._client is None:
            self._connect()
        if self._client is None:
            raise SupabaseConnectionError("Supabase client connection is uninitialized.")
        return self._client

    def table(self, table_name: Optional[str] = None) -> Any:
        """Obtains a query builder interface for a Supabase table.

        Args:
            table_name: Target table name. Defaults to config.environment.supabase_table.

        Returns:
            Supabase table query builder interface.
        """
        target_table = table_name or getattr(config.environment, "supabase_table", "sensor_data")
        client = self.get_client()
        return client.table(target_table)

    def health_check(self) -> bool:
        """Performs a lightweight query to verify active database connectivity.

        Returns:
            True if connection is healthy and responsive, False otherwise.
        """
        try:
            target_table = getattr(config.environment, "supabase_table", "sensor_data")
            # Execute lightweight query selecting 1 row
            response = self.table(target_table).select("id").limit(1).execute()
            is_healthy = response is not None
            if is_healthy:
                logger.debug(f"Supabase health check passed for table '{target_table}'.")
            else:
                logger.warning(f"Supabase health check returned empty response for table '{target_table}'.")
            return is_healthy
        except Exception as err:
            logger.error(f"Supabase health check failed: {err}")
            return False


def get_supabase_client() -> Client:
    """Convenience function to access the active Supabase Client instance.

    Returns:
        Active Supabase Client instance.
    """
    return SupabaseClient().get_client()
