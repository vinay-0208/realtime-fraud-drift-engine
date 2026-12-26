"""Centralized runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with strict separation of secrets from source code."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Service metadata
    app_name: str = Field(default="realtime-fraud-drift-engine")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=4)

    # Redis (Online Feature Store)
    redis_host: str = Field(default="redis")
    redis_port: int = Field(default=6379)
    redis_db: int = Field(default=0)
    redis_password: str | None = Field(default=None)
    redis_socket_timeout_ms: float = Field(
        default=8.0,
        description="Strict Redis socket timeout in milliseconds to protect <50ms p99 SLA.",
    )
    redis_connect_timeout_ms: float = Field(default=20.0)
    redis_max_connections: int = Field(default=128)
    redis_entity_ttl_sec: int = Field(default=2_678_400)  # 31 days
    redis_aux_ttl_sec: int = Field(default=7_200)  # 2 hours
    redis_idempotency_ttl_sec: int = Field(default=60)

    # PostgreSQL (Transactions, Audit Logs & Drift Reports)
    postgres_host: str = Field(default="postgres")
    postgres_port: int = Field(default=5432)
    postgres_db: str = Field(default="fraud_db")
    postgres_user: str = Field(default="fraud_user")
    postgres_password: str = Field(default="")
    postgres_pool_min_size: int = Field(default=2)
    postgres_pool_max_size: int = Field(default=16)

    # Model Artifacts & Financial Cost Matrix
    artifacts_dir: Path = Field(default=Path("artifacts"))
    model_version: str = Field(default="xgboost-iforest-sigmoid-v1.0.0")
    fraud_chargeback_loss: float = Field(default=250.0)
    customer_friction_cost: float = Field(default=15.0)
    max_fpr_target: float = Field(default=0.01)

    # Drift Worker Settings
    drift_worker_port: int = Field(default=8001)
    drift_check_interval_sec: int = Field(default=900)  # 15 minutes
    drift_window_size: int = Field(default=5000)
    drift_psi_warning_threshold: float = Field(default=0.10)
    drift_psi_critical_threshold: float = Field(default=0.25)
    drift_ks_alpha: float = Field(default=0.01)

    @property
    def redis_socket_timeout_sec(self) -> float:
        return self.redis_socket_timeout_ms / 1000.0

    @property
    def redis_connect_timeout_sec(self) -> float:
        return self.redis_connect_timeout_ms / 1000.0

    @property
    def postgres_dsn(self) -> str:
        encoded_user = quote_plus(self.postgres_user)
        password_part = f":{quote_plus(self.postgres_password)}" if self.postgres_password else ""
        return (
            f"postgresql://{encoded_user}{password_part}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
