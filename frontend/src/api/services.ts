import { apiClient } from "./client";
import type {
  HealthResponse,
  PredictionRecord,
  PredictionHistoryResponse,
  TelemetryRecord,
  TelemetryHistoryResponse,
  StartLearningRequest,
  TrainingStatusResponse,
  MessageResponse,
} from "./types";

export const API = {
  health: {
    getHealth: async (): Promise<HealthResponse> => {
      const { data } = await apiClient.get<HealthResponse>("/health");
      return data;
    },
  },
  telemetry: {
    getLatest: async (): Promise<TelemetryRecord> => {
      const { data } = await apiClient.get<TelemetryRecord>("/telemetry/latest");
      return data;
    },
    getHistory: async (limit: number = 100): Promise<TelemetryHistoryResponse> => {
      const { data } = await apiClient.get<TelemetryHistoryResponse>("/telemetry/history", {
        params: { limit },
      });
      return data;
    },
  },
  prediction: {
    getLatest: async (): Promise<PredictionRecord> => {
      const { data } = await apiClient.get<PredictionRecord>("/prediction/latest");
      return data;
    },
    getHistory: async (limit: number = 100): Promise<PredictionHistoryResponse> => {
      const { data } = await apiClient.get<PredictionHistoryResponse>("/prediction/history", {
        params: { limit },
      });
      return data;
    },
  },
  training: {
    getStatus: async (): Promise<TrainingStatusResponse> => {
      const { data } = await apiClient.get<TrainingStatusResponse>("/training/status");
      return data;
    },
    start: async (payload: StartLearningRequest): Promise<MessageResponse> => {
      const { data } = await apiClient.post<MessageResponse>("/training/start", payload);
      return data;
    },
    retrain: async (): Promise<MessageResponse> => {
      const { data } = await apiClient.post<MessageResponse>("/training/retrain");
      return data;
    },
    cancel: async (): Promise<MessageResponse> => {
      const { data } = await apiClient.delete<MessageResponse>("/training/cancel");
      return data;
    },
  },
};
