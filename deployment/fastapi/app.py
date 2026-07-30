"""AirCompressorAI FastAPI Application.

Production-ready FastAPI application for the AirCompressorAI cloud API layer.

Architecture:
    - Lifespan context manager: wires all service singletons on startup, tears
      down gracefully on shutdown.
    - Single shared ModelManager instance is injected into both InferenceService
      and TrainingService so that a hot-reload after training is immediately
      visible to the live inference pipeline.
    - All heavy work (training) runs inside FastAPI BackgroundTasks — HTTP
      responses return immediately.
    - Routers are registered under versioned prefix /api/v1.

Usage:
    uvicorn deployment.fastapi.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from deployment.fastapi.dependencies import initialize_services
from deployment.fastapi.routers import health, prediction, telemetry, training
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------------

_API_TITLE = "AirCompressorAI API"
_API_DESCRIPTION = (
    "Production REST API for real-time anomaly detection and model lifecycle "
    "management of industrial air compressor telemetry.\n\n"
    "**Endpoints**\n"
    "- `/health` — API liveness, model artifact status, and service states.\n"
    "- `/prediction` — Read predictions written by the InferenceService.\n"
    "- `/training` — Trigger and monitor training / retraining sessions.\n"
)
_API_VERSION = "1.0.0"
_API_PREFIX = "/api/v1"


# ---------------------------------------------------------------------------
# Lifespan: startup & shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan context manager.

    Startup:
        - Calls initialize_services() to create singletons for ModelManager,
          InferenceService, and TrainingService.
        - InferenceService is NOT started here by default; start it separately
          or extend this block if co-hosting is required.

    Shutdown:
        - Logs graceful shutdown. Service cleanup (e.g. stopping InferenceService
          polling threads) can be added below the ``yield``.
    """
    # ---- Startup ----
    logger.info("=" * 60)
    logger.info(f"Starting {_API_TITLE} v{_API_VERSION} ...")
    logger.info("=" * 60)

    try:
        initialize_services()
        logger.info("Service initialization complete. API is ready.")
    except Exception as exc:
        # Allow the server to start in a degraded state so the /health endpoint
        # can surface the failure rather than refusing connections entirely.
        logger.critical(
            f"Service initialization raised an unexpected error: {exc}. "
            "API starting in degraded mode.",
            exc_info=True,
        )

    yield  # Application runs here

    # ---- Shutdown ----
    logger.info("Shutting down AirCompressorAI API...")
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Constructs and configures the FastAPI application instance.

    Returns:
        Fully configured FastAPI app ready to be served by uvicorn.
    """
    app = FastAPI(
        title=_API_TITLE,
        description=_API_DESCRIPTION,
        version=_API_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ------------------------------------------------------------------
    # Middleware
    # ------------------------------------------------------------------

    # CORS — allow all origins for internal / dashboard use.
    # Tighten allow_origins in production if the API is public-facing.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging middleware — records method, path, status, and latency.
    @app.middleware("http")
    async def log_requests(request: Request, call_next) -> Response:
        start = time.perf_counter()
        response: Response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            f"{request.method} {request.url.path} "
            f"→ {response.status_code} [{duration_ms}ms]"
        )
        return response

    # ------------------------------------------------------------------
    # Global exception handler — catch-all for unhandled exceptions
    # ------------------------------------------------------------------

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error(
            f"Unhandled exception on {request.method} {request.url.path}: {exc}",
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. See server logs for details."},
        )

    # ------------------------------------------------------------------
    # Routers — all mounted under the versioned API prefix
    # ------------------------------------------------------------------

    app.include_router(health.router, prefix=_API_PREFIX)
    app.include_router(prediction.router, prefix=_API_PREFIX)
    app.include_router(telemetry.router, prefix=_API_PREFIX)
    app.include_router(training.router, prefix=_API_PREFIX)

    # ------------------------------------------------------------------
    # Root redirect to docs
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def root() -> JSONResponse:
        """Redirects clients from root to the interactive API documentation."""
        return JSONResponse(
            content={
                "message": f"Welcome to {_API_TITLE} v{_API_VERSION}",
                "docs": "/docs",
                "health": f"{_API_PREFIX}/health",
            }
        )

    logger.info(
        f"FastAPI app created. Registered routers: "
        f"[health, prediction, telemetry, training] under prefix '{_API_PREFIX}'."
    )
    return app


# ---------------------------------------------------------------------------
# ASGI application instance — referenced by uvicorn
# ---------------------------------------------------------------------------

app: FastAPI = create_app()
