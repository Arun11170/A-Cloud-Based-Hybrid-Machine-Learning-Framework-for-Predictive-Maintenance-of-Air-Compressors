"""GET /prediction routers for the AirCompressorAI FastAPI backend.

All endpoints read from the Supabase predictions table written by
InferenceService. No ML computation is performed inside these routes.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from deployment.fastapi.schemas import PredictionHistoryResponse, PredictionRecord
from utils.logger import get_logger
from utils.supabase_client import SupabaseClient, SupabaseError

logger = get_logger(__name__)

router = APIRouter(prefix="/prediction", tags=["Prediction"])

# Supabase table written by InferenceService
_PREDICTIONS_TABLE = "predictions"


def _get_supabase() -> SupabaseClient:
    """Returns the singleton Supabase client."""
    return SupabaseClient()


@router.get(
    "/latest",
    response_model=PredictionRecord,
    summary="Get Latest Prediction",
    responses={
        200: {"description": "Most recent prediction returned."},
        404: {"description": "No predictions recorded yet."},
        503: {"description": "Supabase unavailable."},
    },
)
def get_latest_prediction(
    supabase: SupabaseClient = Depends(_get_supabase),
) -> PredictionRecord:
    """Returns the single most-recent prediction row from Supabase.

    Ordered by timestamp descending so the most recent window is always
    returned regardless of insertion order.
    """
    logger.debug("Fetching latest prediction from Supabase.")
    try:
        res = (
            supabase.table(_PREDICTIONS_TABLE)
            .select("*")
            .order("timestamp", desc=True)
            .limit(1)
            .execute()
        )
    except SupabaseError as err:
        logger.error(f"Supabase error fetching latest prediction: {err}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {err}",
        ) from err

    if not res.data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No predictions available yet. Inference service may still be buffering.",
        )

    row = res.data[0]
    return PredictionRecord(**row)


@router.get(
    "/history",
    response_model=PredictionHistoryResponse,
    summary="Get Prediction History",
    responses={
        200: {"description": "Prediction history returned."},
        503: {"description": "Supabase unavailable."},
    },
)
def get_prediction_history(
    limit: int = Query(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of prediction records to return (1-1000).",
    ),
    supabase: SupabaseClient = Depends(_get_supabase),
) -> PredictionHistoryResponse:
    """Returns the most recent N prediction records ordered newest-first.

    The limit parameter is capped at 1000 to prevent oversized payloads.
    """
    logger.debug(f"Fetching prediction history (limit={limit}).")
    try:
        res = (
            supabase.table(_PREDICTIONS_TABLE)
            .select("*")
            .order("timestamp", desc=True)
            .limit(limit)
            .execute()
        )
    except SupabaseError as err:
        logger.error(f"Supabase error fetching prediction history: {err}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {err}",
        ) from err

    records = [PredictionRecord(**row) for row in (res.data or [])]

    return PredictionHistoryResponse(count=len(records), records=records)
