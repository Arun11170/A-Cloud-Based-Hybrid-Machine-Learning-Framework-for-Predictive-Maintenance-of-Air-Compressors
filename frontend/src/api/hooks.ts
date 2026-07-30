import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { API } from "./services";
import type { StartLearningRequest } from "./types";

// Default polling interval for live data (2 seconds)
export const DEFAULT_POLL_INTERVAL = 2000;

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------

export function useHealth() {
  return useQuery({
    queryKey: ["health"],
    queryFn: API.health.getHealth,
    refetchInterval: DEFAULT_POLL_INTERVAL,
  });
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

export function useLatestTelemetry() {
  return useQuery({
    queryKey: ["telemetry", "latest"],
    queryFn: API.telemetry.getLatest,
    refetchInterval: DEFAULT_POLL_INTERVAL,
  });
}

export function useTelemetryHistory(limit: number = 100) {
  return useQuery({
    queryKey: ["telemetry", "history", limit],
    queryFn: () => API.telemetry.getHistory(limit),
    // History usually doesn't need to poll as aggressively, but we can keep it synced
    refetchInterval: DEFAULT_POLL_INTERVAL * 2,
  });
}

// ---------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------

export function useLatestPrediction() {
  return useQuery({
    queryKey: ["prediction", "latest"],
    queryFn: API.prediction.getLatest,
    refetchInterval: DEFAULT_POLL_INTERVAL,
  });
}

export function usePredictionHistory(limit: number = 100) {
  return useQuery({
    queryKey: ["prediction", "history", limit],
    queryFn: () => API.prediction.getHistory(limit),
    refetchInterval: DEFAULT_POLL_INTERVAL * 2,
  });
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

export function useTrainingStatus() {
  return useQuery({
    queryKey: ["training", "status"],
    queryFn: API.training.getStatus,
    refetchInterval: DEFAULT_POLL_INTERVAL,
  });
}

export function useStartTrainingMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: StartLearningRequest) => API.training.start(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["training", "status"] });
    },
  });
}

export function useRetrainMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => API.training.retrain(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["training", "status"] });
    },
  });
}

export function useCancelTrainingMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => API.training.cancel(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["training", "status"] });
    },
  });
}
