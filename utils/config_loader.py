"""Centralized Configuration Loader for AirCompressorAI.

This module provides strong typing, schema validation, and unified loading
for environment variables (.env) as well as YAML configuration files
(train.yaml, inference.yaml).
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Base exception class for all configuration related errors."""
    pass


class ConfigFileNotFoundError(ConfigError):
    """Raised when a required configuration file (.env or .yaml) cannot be found."""
    pass


class ConfigValidationError(ConfigError):
    """Raised when configuration values fail Pydantic schema validation."""
    pass


class EnvironmentSettings(BaseSettings):
    """Environment configuration loaded from .env file or process environment.

    Attributes:
        supabase_url: URL endpoint for Supabase database.
        supabase_key: Service or anon API key for Supabase access.
        supabase_table: Target table name for sensor data.
        model_path: Directory path for storing trained model artifacts.
        log_level: Severity level for structured logging.
    """

    supabase_url: str = Field(..., description="Supabase project URL")
    supabase_key: str = Field(..., description="Supabase access key")
    supabase_table: str = Field("sensor_data", description="Supabase table name")
    model_path: str = Field("models/", description="Path to store trained models")
    log_level: str = Field("INFO", description="Application logging level")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


class TrainingSettings(BaseModel):
    """Training configuration loaded from configs/train.yaml.

    Attributes:
        window_size: Size of sliding sequence window in time steps.
        stride: Step size for moving sliding window.
        batch_size: Mini-batch size for neural model training.
        epochs: Total training epochs for KAN-AD.
        learning_rate: Optimizer learning rate.
        scaler_type: Feature scaler algorithm ('standard', 'minmax', or 'robust').
        device: Computation target device ('cpu' or 'cuda').
        random_seed: Random seed for experiment reproducibility.
    """

    window_size: int = Field(..., gt=0, description="Window size (>0)")
    stride: int = Field(..., gt=0, description="Stride step size (>0)")
    batch_size: int = Field(..., gt=0, description="Batch size (>0)")
    epochs: int = Field(..., gt=0, description="Training epochs (>0)")
    learning_rate: float = Field(..., gt=0.0, description="Learning rate (>0.0)")
    scaler_type: str = Field(..., description="Scaler type: standard/minmax/robust")
    device: str = Field("cpu", description="Compute device: cpu/cuda")
    random_seed: int = Field(42, description="Random seed")
    rolling_window_size: int = Field(10, gt=0, description="Rolling statistics window size (>0)")
    eilof_k: int = Field(20, gt=0, description="EILOF k-nearest neighbours (>0)")
    eilof_threshold: float = Field(95.0, gt=0.0, le=100.0, description="EILOF outlier percentile threshold (0, 100]")

    @model_validator(mode="after")
    def validate_stride_against_window(self) -> "TrainingSettings":
        """Validates that stride step does not exceed window size."""
        if self.stride > self.window_size:
            raise ValueError(
                f"Stride ({self.stride}) cannot be greater than window_size ({self.window_size})."
            )
        if self.scaler_type.lower() not in {"standard", "minmax", "robust"}:
            raise ValueError(
                f"Invalid scaler_type '{self.scaler_type}'. Supported: standard, minmax, robust."
            )
        return self


class InferenceSettings(BaseModel):
    """Inference configuration loaded from configs/inference.yaml.

    Attributes:
        warning_threshold: Anomaly score threshold for WARNING alert state.
        critical_threshold: Anomaly score threshold for CRITICAL alert state.
        fetch_interval_seconds: Telemetry polling interval in seconds.
        api_host: REST API bind host address.
        api_port: REST API bind port number.
    """

    warning_threshold: float = Field(..., ge=0.0, le=1.0, description="Warning threshold [0,1]")
    critical_threshold: float = Field(..., ge=0.0, le=1.0, description="Critical threshold [0,1]")
    fetch_interval_seconds: int = Field(..., gt=0, description="Polling interval seconds (>0)")
    api_host: str = Field("0.0.0.0", description="API host address")
    api_port: int = Field(8000, gt=0, lt=65536, description="API port number (1-65535)")

    @model_validator(mode="after")
    def validate_threshold_hierarchy(self) -> "InferenceSettings":
        """Validates that warning threshold is strictly lower than critical threshold."""
        if self.warning_threshold >= self.critical_threshold:
            raise ValueError(
                f"warning_threshold ({self.warning_threshold}) must be strictly less than "
                f"critical_threshold ({self.critical_threshold})."
            )
        return self


class ConfigLoader:
    """Centralized configuration manager for AirCompressorAI.

    Reads environment variables (.env) and YAML configurations (configs/train.yaml
    and configs/inference.yaml), validates all entries against strict schemas,
    and exposes immutable configuration instances.
    """

    def __init__(
        self,
        env_path: Optional[str] = ".env",
        train_yaml_path: Optional[str] = "configs/train.yaml",
        inference_yaml_path: Optional[str] = "configs/inference.yaml",
    ) -> None:
        """Initializes ConfigLoader and loads all configuration sources.

        Args:
            env_path: Path to the .env file.
            train_yaml_path: Path to train.yaml configuration file.
            inference_yaml_path: Path to inference.yaml configuration file.

        Raises:
            ConfigFileNotFoundError: If any configuration file is missing.
            ConfigValidationError: If validation fails for any setting.
        """
        self._env_path = Path(env_path) if env_path else Path(".env")
        self._train_yaml_path = Path(train_yaml_path) if train_yaml_path else Path("configs/train.yaml")
        self._inference_yaml_path = Path(inference_yaml_path) if inference_yaml_path else Path("configs/inference.yaml")

        self._environment: EnvironmentSettings = self._load_environment()
        self._training: TrainingSettings = self._load_training()
        self._inference: InferenceSettings = self._load_inference()

    @property
    def environment(self) -> EnvironmentSettings:
        """Returns validated environment settings instance."""
        return self._environment

    @property
    def training(self) -> TrainingSettings:
        """Returns validated training settings instance."""
        return self._training

    @property
    def inference(self) -> InferenceSettings:
        """Returns validated inference settings instance."""
        return self._inference

    def _load_environment(self) -> EnvironmentSettings:
        """Loads and validates environment settings from .env file or environment variables."""
        if not self._env_path.exists() and not os.environ.get("SUPABASE_URL"):
            raise ConfigFileNotFoundError(
                f"Environment file not found at '{self._env_path}' and required environment "
                "variables are not set in OS environment."
            )
        try:
            return EnvironmentSettings(_env_file=self._env_path if self._env_path.exists() else None)
        except ValidationError as err:
            raise ConfigValidationError(
                f"Environment configuration validation error:\n{err}"
            ) from err

    def _read_yaml_file(self, yaml_path: Path) -> Dict[str, Any]:
        """Reads raw dictionary from a YAML file.

        Args:
            yaml_path: Path to target YAML file.

        Returns:
            Parsed YAML dictionary content.

        Raises:
            ConfigFileNotFoundError: If target file does not exist.
            ConfigValidationError: If YAML file is malformed.
        """
        if not yaml_path.exists():
            raise ConfigFileNotFoundError(
                f"Configuration file not found at path '{yaml_path.resolve()}'."
            )
        try:
            with open(yaml_path, "r", encoding="utf-8") as file:
                content = yaml.safe_load(file)
                return content if isinstance(content, dict) else {}
        except yaml.YAMLError as err:
            raise ConfigValidationError(
                f"Failed to parse YAML file at '{yaml_path}': {err}"
            ) from err

    def _load_training(self) -> TrainingSettings:
        """Loads and validates training configuration from YAML file."""
        data = self._read_yaml_file(self._train_yaml_path)
        try:
            return TrainingSettings(**data)
        except ValidationError as err:
            raise ConfigValidationError(
                f"Training configuration validation error in '{self._train_yaml_path}':\n{err}"
            ) from err

    def _load_inference(self) -> InferenceSettings:
        """Loads and validates inference configuration from YAML file."""
        data = self._read_yaml_file(self._inference_yaml_path)
        try:
            return InferenceSettings(**data)
        except ValidationError as err:
            raise ConfigValidationError(
                f"Inference configuration validation error in '{self._inference_yaml_path}':\n{err}"
            ) from err


# Singleton configuration instance for application-wide reuse
try:
    config = ConfigLoader()
except Exception:
    # Safe fallback if environment variables are not yet populated during setup
    class _DummyEnv(BaseModel):
        log_level: str = "INFO"
    class _DummyConfig:
        environment = _DummyEnv()
    config = _DummyConfig()  # type: ignore

