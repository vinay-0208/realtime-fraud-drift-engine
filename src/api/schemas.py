"""Pydantic v2 request and response schemas for the Real-Time Fraud Scoring API."""

from __future__ import annotations

import math
import time
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

DecisionType = Literal["APPROVE", "CHALLENGE_2FA", "BLOCK"]
DirectionType = Literal["increases_risk", "decreases_risk"]

MIN_VALID_TIMESTAMP_SEC: float = 946_684_800.0  # 2000-01-01T00:00:00Z
MAX_FUTURE_CLOCK_SKEW_SEC: float = 300.0
MAX_FEATURES_KEYS: int = 64
MAX_FEATURE_KEY_LEN: int = 64


class ScoreRequest(BaseModel):
    """Inbound real-time payment transaction payload for `POST /score`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    transaction_id: str = Field(..., min_length=1, max_length=128)
    entity_id: str = Field(..., min_length=1, max_length=128)
    timestamp: float = Field(
        default_factory=time.time,
        ge=MIN_VALID_TIMESTAMP_SEC,
        validation_alias=AliasChoices("timestamp", "event_timestamp"),
        description="Unix epoch timestamp in seconds.",
    )
    amount: float = Field(..., ge=0.0, le=10_000_000.0)
    currency: str = Field(default="USD", min_length=3, max_length=8)
    merchant_id: str = Field(default="unknown_merchant", min_length=1, max_length=128)
    merchant_category: str = Field(default="general", min_length=1, max_length=64)
    device_id: str = Field(default="unknown_device", min_length=1, max_length=128)
    device_type: str = Field(default="unknown", min_length=1, max_length=64)
    features: dict[str, float] = Field(
        default_factory=dict,
        description="Optional numeric latent covariates (e.g. V1..V14).",
    )

    @field_validator("amount", "timestamp")
    @classmethod
    def _validate_finite_scalar(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Value must be a finite number.")
        return float(v)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp_not_far_future(cls, v: float) -> float:
        if v > time.time() + MAX_FUTURE_CLOCK_SKEW_SEC:
            raise ValueError("Timestamp exceeds allowed future clock skew (+300s).")
        return float(v)

    @field_validator("features")
    @classmethod
    def _validate_finite_features(cls, feats: dict[str, float]) -> dict[str, float]:
        if len(feats) > MAX_FEATURES_KEYS:
            raise ValueError(f"Features map exceeds maximum allowed keys ({MAX_FEATURES_KEYS}).")
        for key, val in feats.items():
            if len(key) > MAX_FEATURE_KEY_LEN:
                raise ValueError(
                    f"Feature key '{key[:16]}...' exceeds max length ({MAX_FEATURE_KEY_LEN})."
                )
            if not math.isfinite(val):
                raise ValueError(f"Feature '{key}' must be finite.")
        return feats


class ReasonCode(BaseModel):
    """Per-transaction TreeSHAP adverse-action compliance attribution item."""

    feature: str
    value: float
    shap_impact: float
    direction: DirectionType
    description: str


class ScoreResponse(BaseModel):
    """Synchronous fraud scoring decision response returned by `POST /score`."""

    transaction_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    decision: DecisionType
    latency_ms: float = Field(..., ge=0.0)
    model_version: str
    reason_codes: list[ReasonCode]
    redis_fallback: bool = False
    idempotent_replay: bool = False


class HealthResponse(BaseModel):
    """Readiness probe payload returned by `GET /health`."""

    status: Literal["healthy", "degraded", "unhealthy"]
    model_loaded: bool
    model_version: str | None = None
    redis_ok: bool
    postgres_ok: bool
    thresholds: dict[str, float] | None = None
