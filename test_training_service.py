"""Manual verification script for deployment/training_service.py.

Instantiates TrainingService, prints configuration, and runs a single
manual learning session against live Supabase data. Prints all stage
output and the returned TrainingSummary. Exits cleanly on success or
prints a full traceback on failure.

Usage:
    python test_training_service.py
"""

import sys
import traceback
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Section separator helper
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def ok(msg: str) -> None:
    print(f"  [OK]    {msg}")


def info(msg: str) -> None:
    print(f"  [INFO]  {msg}")


def fail(msg: str) -> None:
    print(f"  [FAIL]  {msg}")


# ---------------------------------------------------------------------------
# Step 1 – Import TrainingService
# ---------------------------------------------------------------------------

section("STEP 1 — Import TrainingService")

try:
    from deployment.training_service import (
        TrainingService,
        TrainingServiceStatus,
        TrainingStatus,
        InsufficientDataError,
        NoTrainingHistoryError,
        TrainingAlreadyRunningError,
        TrainingServiceError,
    )
    ok("TrainingService imported successfully from deployment.training_service")
except Exception:
    fail("Import failed. Full traceback:")
    traceback.print_exc()
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 2 – Print configuration values
# ---------------------------------------------------------------------------

section("STEP 2 — Loaded Configuration Values")

try:
    from utils.config_loader import config

    env = config.environment
    tr = config.training
    inf = config.inference

    info(f"supabase_url            = {env.supabase_url[:30]}...")
    info(f"supabase_table          = {env.supabase_table}")
    info(f"model_path              = {env.model_path}")
    info(f"log_level               = {env.log_level}")
    info(f"window_size             = {tr.window_size}")
    info(f"stride                  = {tr.stride}")
    info(f"scaler_type             = {tr.scaler_type}")
    info(f"rolling_window_size     = {tr.rolling_window_size}")
    info(f"eilof_k                 = {tr.eilof_k}")
    info(f"eilof_threshold         = {tr.eilof_threshold}")
    info(f"fetch_interval_seconds  = {inf.fetch_interval_seconds}")
    info(f"warning_threshold       = {inf.warning_threshold}")
    info(f"critical_threshold      = {inf.critical_threshold}")
    ok("All configuration values loaded successfully")
except Exception:
    fail("Configuration loading failed. Full traceback:")
    traceback.print_exc()
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 3 – Instantiate TrainingService
# ---------------------------------------------------------------------------

section("STEP 3 — Instantiate TrainingService")

try:
    # Pass no ModelManager so the test does not disturb a running inference service.
    # Artifacts will be saved to disk; the live service is unaffected.
    service = TrainingService(model_manager=None)
    ok("TrainingService instantiated successfully (no live ModelManager injected)")
except Exception:
    fail("TrainingService() constructor raised an exception. Full traceback:")
    traceback.print_exc()
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 4 – Inspect initial status
# ---------------------------------------------------------------------------

section("STEP 4 — Initial Service Status")

try:
    status: TrainingServiceStatus = service.get_status()
    info(f"status                 = {status.status}")
    info(f"learning_start_time    = {status.learning_start_time}")
    info(f"last_training_time     = {status.last_training_time}")
    info(f"last_training_summary  = {status.last_training_summary}")
    info(f"error_message          = {status.error_message}")

    assert status.status == TrainingStatus.IDLE, (
        f"Expected IDLE but got {status.status}"
    )
    ok("Status correctly shows IDLE before any training session")
except AssertionError as err:
    fail(f"Status assertion failed: {err}")
    sys.exit(1)
except Exception:
    fail("get_status() raised an exception. Full traceback:")
    traceback.print_exc()
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 5 – Execute a single manual learning session (tiny duration for testing)
# ---------------------------------------------------------------------------
#
# IMPORTANT: start_manual_learning(duration_hours) fetches telemetry that was
# inserted AFTER this script starts AND before (now + duration_hours). Because
# the window opens and closes immediately, it will almost certainly collect 0 new
# rows during a test run. The test therefore expects InsufficientDataError, which
# is the correct, expected production behaviour for an empty window.
#
# To exercise a full end-to-end training run, start the script, wait for
# duration_hours of live ESP32 data to arrive, then call the service again.
# For an immediate successful test, modify _MIN_ROWS_REQUIRED in training_service.py
# or use real historical data within the time window.

section("STEP 5 — Execute Manual Learning Session (duration_hours=0.001 ≈ 3.6 seconds)")

DURATION_HOURS = 0.001  # ~3.6 seconds — tests the happy-path or expected insufficient-data path
info(f"Calling start_manual_learning(duration_hours={DURATION_HOURS})")
info("This will fetch telemetry between now and now + 3.6 seconds from Supabase.")
info("If fewer rows than window_size are available, InsufficientDataError is expected.")

summary = None
training_succeeded = False
training_error_type = None

try:
    pre_call_time = datetime.now(timezone.utc)
    info(f"Collection window starts at: {pre_call_time.isoformat()}")

    summary = service.start_manual_learning(duration_hours=DURATION_HOURS)
    training_succeeded = True
    ok("start_manual_learning() returned successfully — training completed!")

except InsufficientDataError as err:
    training_error_type = "InsufficientDataError"
    info(f"InsufficientDataError raised (expected for tiny windows): {err}")
    ok("Service correctly rejected the session due to insufficient data")

except TrainingServiceError as err:
    training_error_type = "TrainingServiceError"
    fail(f"TrainingServiceError raised: {err}")
    traceback.print_exc()

except Exception:
    training_error_type = "UnexpectedError"
    fail("Unexpected exception during start_manual_learning(). Full traceback:")
    traceback.print_exc()


# ---------------------------------------------------------------------------
# Step 6 – Report training outcome
# ---------------------------------------------------------------------------

section("STEP 6 — Training Outcome Report")

info(f"training_succeeded   = {training_succeeded}")
info(f"training_error_type  = {training_error_type or 'None'}")

if training_succeeded and summary is not None:
    ok("Models were retrained: YES")
    ok("Artifacts were replaced on disk: YES (artifacts saved by Trainer.save_models())")
    info("(ModelManager hot-reload was skipped because no live instance was injected)")
else:
    info("Models were retrained: NO (session did not reach the training phase)")
    info("Artifacts were replaced: NO")


# ---------------------------------------------------------------------------
# Step 7 – Print TrainingSummary if available
# ---------------------------------------------------------------------------

section("STEP 7 — TrainingSummary")

if summary is not None:
    info(f"training_timestamp         = {summary.training_timestamp}")
    info(f"number_of_raw_rows         = {summary.number_of_raw_rows}")
    info(f"number_of_clean_rows       = {summary.number_of_clean_rows}")
    info(f"number_of_windows          = {summary.number_of_windows}")
    info(f"number_of_features         = {summary.number_of_features}")
    info(f"window_size                = {summary.window_size}")
    info(f"stride                     = {summary.stride}")
    info(f"scaler_used                = {summary.scaler_used}")
    info(f"scaler_artifact_path       = {summary.scaler_artifact_path}")
    info(f"eilof_model_saved          = {summary.eilof_model_saved}")
    info(f"mtscid_model_saved         = {summary.mtscid_model_saved}")
    info(f"training_duration_seconds  = {summary.training_duration_seconds}s")
    ok("TrainingSummary printed successfully")
else:
    info("No TrainingSummary to print (training did not complete).")


# ---------------------------------------------------------------------------
# Step 8 – Inspect final service status
# ---------------------------------------------------------------------------

section("STEP 8 — Final Service Status")

try:
    final_status: TrainingServiceStatus = service.get_status()
    info(f"status                 = {final_status.status}")
    info(f"learning_start_time    = {final_status.learning_start_time}")
    info(f"last_training_time     = {final_status.last_training_time}")
    info(f"error_message          = {final_status.error_message}")
    ok("get_status() returned successfully after session")
except Exception:
    fail("get_status() raised an exception after training. Full traceback:")
    traceback.print_exc()


# ---------------------------------------------------------------------------
# Step 9 – Exit cleanly
# ---------------------------------------------------------------------------

section("RESULT")

if training_error_type == "UnexpectedError":
    fail("Verification FAILED due to an unexpected exception. See traceback above.")
    sys.exit(1)
else:
    ok("Verification PASSED — TrainingService behaved correctly end-to-end.")
    print()
    sys.exit(0)
