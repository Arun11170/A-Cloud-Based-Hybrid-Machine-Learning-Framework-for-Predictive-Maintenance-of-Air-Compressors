"""Centralized Logging System for AirCompressorAI.

Provides a thread-safe, single-point root logging configuration using dictConfig(),
console streaming (with optional colorlog support), and rotating file logs.
Imports the singleton config object from utils.config_loader.
"""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
import sys
import threading
from typing import Any

from utils.config_loader import config

# Optional colorlog support for enhanced terminal output
try:
    import colorlog  # type: ignore

    COLORLOG_AVAILABLE = True
except ImportError:
    COLORLOG_AVAILABLE = False


class LoggerManager:
    """Thread-safe Logger Manager configuring the root application logger.

    Uses logging.config.dictConfig() to wire console and rotating file handlers
    without destroying existing third-party loggers.
    """

    _lock = threading.Lock()
    _initialized: bool = False

    @classmethod
    def initialize_logging(cls) -> None:
        """Initializes application-wide root logging configuration once."""
        if cls._initialized:
            return

        with cls._lock:
            if cls._initialized:
                return

            log_level = getattr(config.environment, "log_level", "INFO").upper()
            valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
            if log_level not in valid_levels:
                log_level = "INFO"

            # Create logs/ directory using pathlib
            log_dir = Path("logs")
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                file_path = log_dir / "air_compressor.log"
            except (OSError, PermissionError):
                file_path = Path("air_compressor.log")

            date_fmt = "%Y-%m-%d %H:%M:%S"
            std_format = "%(asctime)s | %(levelname)s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"

            # Construct dictConfig dictionary
            logging_config: dict[str, Any] = {
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {
                    "standard": {
                        "format": std_format,
                        "datefmt": date_fmt,
                    },
                },
                "handlers": {
                    "console": {
                        "class": "logging.StreamHandler",
                        "level": log_level,
                        "formatter": "standard",
                        "stream": sys.stdout,
                    },
                    "file": {
                        "class": "logging.handlers.RotatingFileHandler",
                        "level": log_level,
                        "formatter": "standard",
                        "filename": str(file_path),
                        "maxBytes": 10 * 1024 * 1024,  # 10 MB limit
                        "backupCount": 5,  # 5 backup files
                        "encoding": "utf-8",
                    },
                },
                "root": {
                    "level": log_level,
                    "handlers": ["console", "file"],
                },
            }

            # Inject colorlog formatter if available
            if COLORLOG_AVAILABLE:
                color_format = (
                    "%(log_color)s%(asctime)s | %(levelname)-8s | %(name)s | "
                    "%(funcName)s:%(lineno)d | %(message)s"
                )
                logging_config["formatters"]["colored"] = {
                    "()": "colorlog.ColoredFormatter",
                    "format": color_format,
                    "datefmt": date_fmt,
                    "log_colors": {
                        "DEBUG": "cyan",
                        "INFO": "green",
                        "WARNING": "yellow",
                        "ERROR": "red",
                        "CRITICAL": "bold_red",
                    },
                }
                logging_config["handlers"]["console"]["formatter"] = "colored"

            try:
                logging.config.dictConfig(logging_config)
            except Exception as err:
                # Emergency fallback to basic configuration if dictConfig fails
                logging.basicConfig(level=getattr(logging, log_level, logging.INFO))
                logging.warning(f"Failed to configure dictConfig logging: {err}")

            cls._initialized = True


def get_logger(name: str) -> logging.Logger:
    """Obtains a named logger inheriting from the configured root logger.

    Args:
        name: Name of the calling module (typically passing __name__).

    Returns:
        Configured logging.Logger instance.
    """
    LoggerManager.initialize_logging()
    return logging.getLogger(name)
