"""POST/GET /training routers for the AirCompressorAI FastAPI backend.

Exposes training lifecycle management endpoints that delegate all ML work
to the existing TrainingService. Long-running training jobs are dispatched
as FastAPI BackgroundTasks so the HTTP response returns immediately (202).
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from deployment.fastapi.dependencies import get_training_service
from deployment.fastapi.schemas import (
    MessageResponse,
    StartLearningRequest,
    TrainingStatusResponse,
    TrainingSummaryResponse,
)
from deployment.training_service import (
    InsufficientDataError,
    NoTrainingHistoryError,
    TrainingAlreadyRunningError,
    TrainingService,
    TrainingServiceError,
    TrainingStatus,
)
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/training", tags=["Training"])


# ---------------------------------------------------------------------------
# Background task wrappers
# ---------------------------------------------------------------------------

def _bg_manual_learning(service: TrainingService, duration_hours: float) -> None:
    """Background task: runs a manual learning session and logs the outcome."""
    logger.info(f"[BG] Manual learning started (duration_hours={duration_hours}).")
    try:
        summary = service.start_manual_learning(duration_hours=duration_hours)
        logger.info(
            f"[BG] Manual learning completed. "
            f"Windows: {summary.number_of_windows}, "
            f"Duration: {summary.training_duration_seconds}s."
        )
    except InsufficientDataError as err:
        logger.warning(f"[BG] Manual learning failed — insufficient data: {err}")
    except TrainingServiceError as err:
        logger.error(f"[BG] Manual learning failed with TrainingServiceError: {err}")
    except Exception as err:
        logger.error(f"[BG] Manual learning raised unexpected exception: {err}", exc_info=True)


def _bg_retrain(service: TrainingService) -> None:
    """Background task: runs an automatic retraining session and logs the outcome."""
    logger.info("[BG] Automatic retraining started.")
    try:
        summary = service.start_retraining()
        logger.info(
            f"[BG] Retraining completed. "
            f"Windows: {summary.number_of_windows}, "
            f"Duration: {summary.training_duration_seconds}s."
        )
    except InsufficientDataError as err:
        logger.warning(f"[BG] Retraining failed — insufficient data: {err}")
    except NoTrainingHistoryError as err:
        logger.error(f"[BG] Retraining failed — no training history: {err}")
    except TrainingServiceError as err:
        logger.error(f"[BG] Retraining failed with TrainingServiceError: {err}")
    except Exception as err:
        logger.error(f"[BG] Retraining raised unexpected exception: {err}", exc_info=True)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/start",
    response_model=MessageResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start Manual Learning Session",
    responses={
        202: {"description": "Learning session accepted and running in the background."},
        409: {"description": "A training session is already in progress."},
        422: {"description": "Invalid request payload."},
    },
)
def start_manual_learning(
    request: StartLearningRequest,
    background_tasks: BackgroundTasks,
    training_service: TrainingService = Depends(get_training_service),
) -> MessageResponse:
    """Starts a manual learning session using fresh telemetry.

    The session runs as a background task — this endpoint returns immediately
    with HTTP 202. Poll GET /training/status to monitor progress and retrieve
    the TrainingSummary once complete.

    The request body must specify duration_hours > 0. The service will collect
    all telemetry that arrives between now and (now + duration_hours).
    """
    current = training_service.get_status()
    if current.status in (TrainingStatus.COLLECTING, TrainingStatus.TRAINING):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"A training session is already active "
                f"(status={current.status.value}). "
                "Call DELETE /training/cancel to stop it first."
            ),
        )

    logger.info(
        f"POST /training/start accepted — "
        f"dispatching background task (duration_hours={request.duration_hours})."
    )
    background_tasks.add_task(
        _bg_manual_learning, training_service, request.duration_hours
    )

    return MessageResponse(
        message=(
            f"Manual learning session started for {request.duration_hours}h. "
            "Poll GET /training/status for progress."
        )
    )


@router.post(
    "/retrain",
    response_model=MessageResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start Automatic Retraining",
    responses={
        202: {"description": "Retraining accepted and running in the background."},
        409: {"description": "A training session is already in progress."},
        428: {"description": "No prior training session found; cannot retrain."},
    },
)
def start_retraining(
    background_tasks: BackgroundTasks,
    training_service: TrainingService = Depends(get_training_service),
) -> MessageResponse:
    """Starts automatic retraining using telemetry since the last session.

    Requires at least one prior successful training session. Runs as a
    background task — returns HTTP 202 immediately. Poll GET /training/status
    for progress.
    """
    current = training_service.get_status()

    if current.status in (TrainingStatus.COLLECTING, TrainingStatus.TRAINING):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"A training session is already active "
                f"(status={current.status.value})."
            ),
        )

    if current.last_training_time is None:
        raise HTTPException(
            status_code=status.HTTP_428_PRECONDITION_REQUIRED,
            detail=(
                "No prior training session has completed. "
                "Run POST /training/start first to establish a training baseline."
            ),
        )

    logger.info("POST /training/retrain accepted — dispatching background retraining task.")
    background_tasks.add_task(_bg_retrain, training_service)

    return MessageResponse(
        message=(
            f"Automatic retraining started from "
            f"{current.last_training_time.isoformat()}. "
            "Poll GET /training/status for progress."
        )
    )


@router.get(
    "/status",
    response_model=TrainingStatusResponse,
    summary="Get Training Service Status",
    responses={
        200: {"description": "Training service status snapshot returned."},
    },
)
def get_training_status(
    training_service: TrainingService = Depends(get_training_service),
) -> TrainingStatusResponse:
    """Returns the current state of the TrainingService.

    Includes:
    - Current lifecycle state (IDLE, COLLECTING, TRAINING, COMPLETED, FAILED, CANCELLED)
    - Timestamps for the collection start and last successful training
    - Full TrainingSummary from the last completed run
    - Last error message if the service is in FAILED state
    """
    snap = training_service.get_status()

    summary_resp: TrainingSummaryResponse | None = None
    if snap.last_training_summary is not None:
        s = snap.last_training_summary
        summary_resp = TrainingSummaryResponse(
            training_timestamp=s.training_timestamp,
            number_of_raw_rows=s.number_of_raw_rows,
            number_of_clean_rows=s.number_of_clean_rows,
            number_of_windows=s.number_of_windows,
            number_of_features=s.number_of_features,
            window_size=s.window_size,
            stride=s.stride,
            scaler_used=s.scaler_used,
            scaler_artifact_path=s.scaler_artifact_path,
            eilof_model_saved=s.eilof_model_saved,
            mtscid_model_saved=s.mtscid_model_saved,
            training_duration_seconds=s.training_duration_seconds,
        )

    return TrainingStatusResponse(
        status=snap.status.value,
        learning_start_time=snap.learning_start_time,
        last_training_time=snap.last_training_time,
        last_training_summary=summary_resp,
        error_message=snap.error_message,
    )


@router.delete(
    "/cancel",
    response_model=MessageResponse,
    summary="Cancel Active Training Session",
    responses={
        200: {"description": "Cancellation signal sent."},
    },
)
def cancel_training(
    training_service: TrainingService = Depends(get_training_service),
) -> MessageResponse:
    """Sends a cooperative cancellation signal to the active training session.

    This is a best-effort signal. If no session is active, the call is silently
    accepted and a status message is returned.
    """
    training_service.cancel_learning()
    current = training_service.get_status()
    return MessageResponse(
        message=f"Cancellation signal sent. Current status: {current.status.value}."
    )
