"""Centralized application configuration loaded from environment variables."""

from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the AI Fraud Investigation System."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "AI Fraud Investigation System"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    database_url: str = "sqlite:///./data/fraud_investigation.db"
    model_dir: str = "models"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    max_batch_size: int = Field(default=100, ge=1, le=1000)
    max_transaction_amount: Decimal = Field(default=Decimal("100000000.00"), gt=Decimal("0"))
    future_timestamp_tolerance_seconds: int = Field(default=300, ge=0, le=86400)

    # Phase 4 Hybrid Risk Scoring configuration
    risk_ml_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    risk_anomaly_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    risk_rule_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    risk_tier_medium_min: float = Field(default=30.0, gt=0.0, lt=100.0)
    risk_tier_high_min: float = Field(default=60.0, gt=0.0, lt=100.0)
    risk_tier_critical_min: float = Field(default=80.0, gt=0.0, le=100.0)
    risk_allow_missing_model: bool = False

    # Rule parameters
    risk_velocity_window_minutes: int = Field(default=60, ge=1, le=1440)
    risk_velocity_tx_threshold: int = Field(default=3, ge=1)
    risk_burst_baseline_hours: int = Field(default=24, ge=1, le=720)
    risk_burst_count_threshold: int = Field(default=3, ge=1)
    risk_burst_ratio_threshold: float = Field(default=3.0, ge=1.0)
    risk_high_drain_ratio: float = Field(default=0.85, gt=0.0, le=1.0)
    risk_late_night_start_hour: int = Field(default=22, ge=0, le=23)
    risk_late_night_end_hour: int = Field(default=6, ge=0, le=23)
    risk_late_night_amount_threshold: Decimal = Field(default=Decimal("5000.00"), gt=Decimal("0"))
    risk_new_counterparty_amount_threshold: Decimal = Field(
        default=Decimal("1000.00"), gt=Decimal("0")
    )

    # Phase 5 AI Fraud Investigation Agent configuration (LLM strictly disabled by default)
    agent_sequence_lookback_hours: int = Field(default=24, ge=1, le=720)
    agent_sequence_lookahead_hours: int = Field(default=24, ge=1, le=720)
    agent_structuring_amount_min: Decimal = Field(default=Decimal("5000.00"), gt=Decimal("0"))
    agent_structuring_reporting_threshold: Decimal = Field(
        default=Decimal("10000.00"), gt=Decimal("0")
    )
    agent_llm_enabled: bool = False
    agent_llm_provider: str | None = None

    @field_validator("api_v1_prefix")
    @classmethod
    def validate_prefix(cls, value: str) -> str:
        """Ensure the API prefix starts with a leading slash and has no trailing slash."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'")
        return cleaned.rstrip("/") or "/"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for the process lifetime."""
    return Settings()
