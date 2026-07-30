"""GET /telemetry routers for the AirCompressorAI FastAPI backend.

All endpoints read from the Supabase sensor_data table. No ML computation
or preprocessing is performed inside these routes.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from deployment.fastapi.schemas import TelemetryHistoryResponse, TelemetryRecord
from utils.logger import get_logger
from utils.supabase_client import SupabaseClient, SupabaseError
from utils.config_loader import config

logger = get_logger(__name__)

router = APIRouter(prefix="/telemetry", tags=["Telemetry"])

# Retrieve the configured Supabase table for raw sensor data
_TELEMETRY_TABLE = getattr(config.environment, "supabase_table", "sensor_data")


def _get_supabase() -> SupabaseClient:
    """Returns the singleton Supabase client."""
    return SupabaseClient()


@router.get(
    "/latest",
    response_model=TelemetryRecord,
    summary="Get Latest Telemetry",
    responses={
        200: {"description": "Most recent raw telemetry record returned."},
        404: {"description": "No telemetry recorded yet."},
        503: {"description": "Supabase unavailable."},
    },
)
def get_latest_telemetry(
    supabase: SupabaseClient = Depends(_get_supabase),
) -> TelemetryRecord:
    """Returns the single most-recent telemetry row from Supabase.

    Ordered by created_at descending so the most recent sample is always
    returned regardless of insertion order.
    """
    logger.debug("Fetching latest telemetry from Supabase.")
    try:
        res = (
            supabase.table(_TELEMETRY_TABLE)
            .select("*")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
    except SupabaseError as err:
        logger.error(f"Supabase error fetching latest telemetry: {err}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {err}",
        ) from err

    if not res.data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No telemetry available yet. The edge device might be offline.",
        )

    row = res.data[0]
    return TelemetryRecord(**row)


@router.get(
    "/history",
    response_model=TelemetryHistoryResponse,
    summary="Get Telemetry History",
    responses={
        200: {"description": "Telemetry history returned."},
        503: {"description": "Supabase unavailable."},
    },
)
def get_telemetry_history(
    limit: int = Query(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of telemetry records to return (1-1000).",
    ),
    supabase: SupabaseClient = Depends(_get_supabase),
) -> TelemetryHistoryResponse:
    """Returns the most recent N telemetry records ordered newest-first.

    The limit parameter is capped at 1000 to prevent oversized payloads.
    """
    logger.debug(f"Fetching telemetry history (limit={limit}).")
    try:
        res = (
            supabase.table(_TELEMETRY_TABLE)
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
    except SupabaseError as err:
        logger.error(f"Supabase error fetching telemetry history: {err}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {err}",
        ) from err

    records = [TelemetryRecord(**row) for row in (res.data or [])]

    return TelemetryHistoryResponse(count=len(records), records=records)
