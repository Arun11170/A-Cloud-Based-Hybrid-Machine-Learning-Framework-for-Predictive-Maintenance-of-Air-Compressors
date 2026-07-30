"""Script for end-to-end runtime verification of the inference service."""

import sys
import traceback
from deployment.inference_service import InferenceService

def main():
    print("=" * 70)
    print("Initializing AirCompressorAI Inference Service Test...")
    print("=" * 70)
    
    try:
        service = InferenceService()
    except Exception as e:
        print(f"[ERROR] Failed to initialize InferenceService: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("[SUCCESS] InferenceService instantiated successfully.")
    print("[INFO] Starting InferenceService in BLOCKING mode.")
    print("[INFO] Press Ctrl+C to stop the service gracefully.\n")

    try:
        # Launching in blocking mode so the main thread drives the polling loop
        service.start(blocking=True)
    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt (Ctrl+C) received. Initiating shutdown...")
    except Exception as e:
        print(f"\n[ERROR] An unexpected exception occurred during runtime: {e}")
        traceback.print_exc()
    finally:
        print("[INFO] Stopping InferenceService...")
        try:
            service.stop()
            print("[SUCCESS] InferenceService stopped gracefully.")
        except Exception as e:
            print(f"[ERROR] Exception occurred while stopping service: {e}")
            traceback.print_exc()
            
        print("=" * 70)

if __name__ == "__main__":
    main()
