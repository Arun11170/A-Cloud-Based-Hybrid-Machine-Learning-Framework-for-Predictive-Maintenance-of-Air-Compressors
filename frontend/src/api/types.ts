export interface MessageResponse {
  message: string;
}

export interface ModelArtifactInfo {
  path: string;
  exists: boolean;
}

export interface ModelHealthInfo {
  is_loaded: boolean;
  model_version: string;
  scaler: ModelArtifactInfo;
  eilof: ModelArtifactInfo;
  mtscid: ModelArtifactInfo;
}

export interface ServiceHealthInfo {
  inference_service_running: boolean;
  training_service_status: string;
}

export interface HealthResponse {
  status: "healthy" | "degraded";
  version: string;
  uptime_seconds: number;
  timestamp: string;
  model: ModelHealthInfo;
  services: ServiceHealthInfo;
}

export interface PredictionRecord {
  id?: number;
  timestamp: string;
  eilof_score: number;
  mtscid_score: number;
  hybrid_score: number;
  health_state: "HEALTHY" | "WARNING" | "CRITICAL";
}

export interface PredictionHistoryResponse {
  count: number;
  records: PredictionRecord[];
}

export interface TelemetryRecord {
  id?: number;
  created_at: string;
  temperature: number;
  acc_x: number;
  acc_y: number;
  acc_z: number;
}

export interface TelemetryHistoryResponse {
  count: number;
  records: TelemetryRecord[];
}

export interface StartLearningRequest {
  duration_hours: number;
}

export interface TrainingSummaryResponse {
  training_timestamp: string;
  number_of_raw_rows: number;
  number_of_clean_rows: number;
  number_of_windows: number;
  number_of_features: number;
  window_size: number;
  stride: number;
  scaler_used: string;
  scaler_artifact_path: string;
  eilof_model_saved: string;
  mtscid_model_saved: string;
  training_duration_seconds: number;
}

export interface TrainingStatusResponse {
  status: string;
  learning_start_time?: string;
  last_training_time?: string;
  last_training_summary?: TrainingSummaryResponse;
  error_message?: string;
}
