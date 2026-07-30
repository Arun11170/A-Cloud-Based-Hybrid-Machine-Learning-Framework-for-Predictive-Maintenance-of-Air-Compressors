"""Server launcher for the AirCompressorAI FastAPI microservice.

Reads host and port from configs/inference.yaml (via utils.config_loader)
and starts the uvicorn ASGI server programmatically.

Usage (direct):
    python -m deployment.fastapi.start_server

Usage (uvicorn CLI — preferred for production):
    uvicorn deployment.fastapi.app:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import uvicorn

from utils.config_loader import config
from utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Entry point: resolves host/port from config and starts uvicorn."""
    inf_cfg = getattr(config, "inference", None)
    host: str = getattr(inf_cfg, "api_host", "0.0.0.0") if inf_cfg else "0.0.0.0"
    port: int = int(getattr(inf_cfg, "api_port", 8000)) if inf_cfg else 8000

    logger.info(f"Starting AirCompressorAI API on http://{host}:{port}")
    logger.info("Interactive docs available at /docs")

    uvicorn.run(
        "deployment.fastapi.app:app",
        host=host,
        port=port,
        # Single worker: ensures all services share the same process singleton.
        # Scale horizontally using a load balancer, not multiple workers.
        workers=1,
        log_level="info",
        # Disable uvicorn's default access log — request logging is handled
        # by our structured middleware in app.py.
        access_log=False,
    )


if __name__ == "__main__":
    main()
