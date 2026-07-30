"""AirCompressorAI Training Pipeline Entry Point.

Executable script to instantiate and execute the complete machine learning
training pipeline orchestrated by Trainer.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root directory is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.trainer import Trainer, PipelineTrainingError
from utils.logger import get_logger

logger = get_logger(__name__)


def main() -> int:
    """Instantiates the Trainer and runs the full training pipeline.

    Returns:
        Exit code: 0 if successful, 1 if an error occurred.
    """
    logger.info("Initializing AirCompressorAI training pipeline script...")

    try:
        trainer = Trainer()
        summary = trainer.train()
        logger.info("AirCompressorAI training pipeline script executed successfully.")
        logger.info(
            f"Training Summary: Processed {summary.number_of_clean_rows} clean rows into "
            f"{summary.number_of_windows} windows in {summary.training_duration_seconds}s."
        )
        return 0
    except PipelineTrainingError as err:
        logger.error(f"Pipeline training failed: {err}", exc_info=True)
        return 1
    except Exception as err:
        logger.critical(f"Uncaught exception during pipeline execution: {err}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
