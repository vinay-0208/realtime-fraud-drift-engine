"""Real-time fraud scoring service with Redis circuit breaker, idempotency, and TreeSHAP."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import orjson
import redis

from src.api.explainer import TreeShapReasonExtractor
from src.api.metrics import (
    DECISION_OUTCOMES_TOTAL,
    REDIS_FALLBACK_TOTAL,
    SCORE_LATENCY_SECONDS,
    SCORE_REQUESTS_TOTAL,
)
from src.api.schemas import ReasonCode, ScoreRequest, ScoreResponse
from src.config import Settings
from src.features.online import OnlineVelocityResult, RedisFeatureStore
from src.features.spec import FeatureSpec, cold_start_velocity_features
from src.models.calibration import CalibratedFraudModel
from src.models.features_pipeline import FraudFeaturePipeline
from src.models.metrics import ThresholdConfig, route_decision

logger = logging.getLogger(__name__)


class RedisCircuitBreaker:
    """Thread-safe fail-fast circuit breaker with single-probe half-open recovery."""

    def __init__(self, failure_threshold: int = 5, cooldown_sec: float = 5.0) -> None:
        self.failure_threshold = int(failure_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self._consecutive_failures: int = 0
        self._opened_until: float = 0.0
        self._half_open_in_flight: bool = False
        self._lock = threading.Lock()

    def is_open(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        with self._lock:
            return current < self._opened_until or self._half_open_in_flight

    def allow_request(self, now: float | None = None) -> bool:
        """Return True if a request may call Redis; allows only one probe after cooldown."""
        current = time.monotonic() if now is None else now
        with self._lock:
            if current < self._opened_until:
                return False
            if self._opened_until > 0.0:
                if self._half_open_in_flight:
                    return False
                self._half_open_in_flight = True
                return True
            return True

    def record_success(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        with self._lock:
            # Ignore stale pre-outage successes while an active open window is still in effect
            if current < self._opened_until and not self._half_open_in_flight:
                return
            self._consecutive_failures = 0
            self._opened_until = 0.0
            self._half_open_in_flight = False

    def record_failure(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        with self._lock:
            if self._half_open_in_flight:
                self._half_open_in_flight = False
                self._consecutive_failures = self.failure_threshold
                self._opened_until = current + self.cooldown_sec
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._opened_until = current + self.cooldown_sec

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_until = 0.0
            self._half_open_in_flight = False


class FraudScoringService:
    """Orchestrates Redis feature hydration, calibrated inference, and TreeSHAP attribution."""

    def __init__(
        self,
        model_version: str,
        preprocessor: FraudFeaturePipeline,
        calibrated_model: CalibratedFraudModel,
        explainer: TreeShapReasonExtractor,
        thresholds: ThresholdConfig,
        feature_store: RedisFeatureStore,
        circuit_breaker: RedisCircuitBreaker | None = None,
    ) -> None:
        self.model_version = model_version
        self.preprocessor = preprocessor
        self.calibrated_model = calibrated_model
        self.explainer = explainer
        self.thresholds = thresholds
        self.feature_store = feature_store
        self.circuit_breaker = circuit_breaker or RedisCircuitBreaker()
        self._inference_lock = threading.Lock()

    @classmethod
    def from_artifacts(
        cls,
        settings: Settings,
        feature_store: RedisFeatureStore | None = None,
        artifacts_dir: str | Path | None = None,
    ) -> FraudScoringService:
        """Load persisted Milestone 3 artifacts and pre-initialize TreeSHAP explainer once."""
        art_dir = Path(artifacts_dir) if artifacts_dir is not None else Path(settings.artifacts_dir)
        bundle_path = art_dir / "model_bundle.joblib"
        thresh_path = art_dir / "thresholds.json"

        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {bundle_path}. Run `python -m src.models.train` first."
            )
        if not thresh_path.exists():
            raise FileNotFoundError(
                f"Thresholds config not found at {thresh_path}. Run `python -m src.models.train` first."
            )

        bundle: dict[str, Any] = joblib.load(bundle_path)
        thresh_raw: dict[str, Any] = json.loads(thresh_path.read_text(encoding="utf-8"))

        model_version = str(bundle.get("model_version", settings.model_version))
        preprocessor: FraudFeaturePipeline = bundle["preprocessor"]
        calibrated_model: CalibratedFraudModel = bundle["calibrated_model"]
        base_booster = bundle["base_booster"]
        feature_names: list[str] = list(bundle["feature_names"])
        feature_spec = FeatureSpec.from_dict(bundle["feature_spec"])

        # Enforce single-threaded inference to eliminate thread-pool overhead on single rows
        if preprocessor.isolation_forest is not None:
            preprocessor.isolation_forest.n_jobs = 1
        if hasattr(base_booster, "set_params"):
            try:
                base_booster.set_params(n_jobs=1)
            except Exception:
                logger.debug("Booster does not accept n_jobs=1 override.", exc_info=True)

        thresholds = ThresholdConfig(
            tau_challenge=float(thresh_raw["tau_challenge"]),
            tau_block=float(thresh_raw["tau_block"]),
            max_block_fpr=float(thresh_raw.get("max_block_fpr", settings.max_fpr_target)),
            max_challenge_fpr=float(thresh_raw.get("max_challenge_fpr", 0.05)),
            fraud_loss=float(thresh_raw.get("fraud_loss", settings.fraud_chargeback_loss)),
            false_block_cost=float(thresh_raw.get("false_block_cost", settings.customer_friction_cost)),
            challenge_cost=float(thresh_raw.get("challenge_cost", 2.0)),
            challenge_catch_rate=float(thresh_raw.get("challenge_catch_rate", 0.85)),
            model_version=str(thresh_raw.get("model_version", model_version)),
        )

        # Ensure online Redis feature store shares the exact Train-fitted FeatureSpec prior
        if feature_store is None:
            active_store = RedisFeatureStore.from_settings(settings, spec=feature_spec)
        else:
            feature_store.spec = feature_spec
            active_store = feature_store

        explainer = TreeShapReasonExtractor(base_booster=base_booster, feature_names=feature_names)
        logger.info(
            "Loaded fraud model=%s | features=%d | tau_challenge=%.6f | tau_block=%.6f",
            model_version,
            len(feature_names),
            thresholds.tau_challenge,
            thresholds.tau_block,
        )
        return cls(
            model_version=model_version,
            preprocessor=preprocessor,
            calibrated_model=calibrated_model,
            explainer=explainer,
            thresholds=thresholds,
            feature_store=active_store,
        )

    def _hydrate_velocity(self, req: ScoreRequest, check_breaker: bool = True) -> OnlineVelocityResult:
        """Fetch online velocity features guarded by timeout + circuit breaker."""
        if check_breaker and not self.circuit_breaker.allow_request():
            REDIS_FALLBACK_TOTAL.labels(reason="circuit_open").inc()
            return OnlineVelocityResult(
                features=cold_start_velocity_features(self.feature_store.spec),
                redis_fallback=True,
                fallback_reason="circuit_open",
                redis_latency_ms=0.0,
            )

        res = self.feature_store.fetch_and_update_velocity(
            transaction_id=req.transaction_id,
            entity_id=req.entity_id,
            event_timestamp=req.timestamp,
            amount=req.amount,
            merchant_id=req.merchant_id,
            device_id=req.device_id,
            record_event=True,
        )
        if res.redis_fallback:
            reason = res.fallback_reason or "redis_error"
            REDIS_FALLBACK_TOTAL.labels(reason=reason).inc()
            if reason == "corrupt_member":
                self.circuit_breaker.record_success()
            else:
                self.circuit_breaker.record_failure()
        else:
            self.circuit_breaker.record_success()
        return res

    def score_transaction(self, req: ScoreRequest) -> tuple[ScoreResponse, dict[str, Any]]:
        """Score a single transaction synchronously within the <50ms p99 SLA.

        Returns `(ScoreResponse, audit_record)` so the FastAPI route can enqueue
        non-blocking PostgreSQL persistence via `BackgroundTasks`.
        """
        t_start = time.perf_counter()

        # 1. 60-second idempotency cache check (avoids double-counting velocity on gateway retries)
        vel_res: OnlineVelocityResult | None = None
        redis_allowed = self.circuit_breaker.allow_request()
        if not redis_allowed:
            REDIS_FALLBACK_TOTAL.labels(reason="circuit_open").inc()
            vel_res = OnlineVelocityResult(
                features=cold_start_velocity_features(self.feature_store.spec),
                redis_fallback=True,
                fallback_reason="circuit_open",
                redis_latency_ms=0.0,
            )
        else:
            try:
                cached_bytes = self.feature_store.get_idempotent_response(
                    req.transaction_id, raise_on_error=True
                )
            except redis.RedisError as exc:
                self.circuit_breaker.record_failure()
                reason = "timeout" if isinstance(exc, redis.TimeoutError) else "redis_error"
                REDIS_FALLBACK_TOTAL.labels(reason=reason).inc()
                logger.warning("Redis idempotency check failed (%s): %s", reason, exc)
                vel_res = OnlineVelocityResult(
                    features=cold_start_velocity_features(self.feature_store.spec),
                    redis_fallback=True,
                    fallback_reason=reason,
                    redis_latency_ms=0.0,
                )
                cached_bytes = None

            if cached_bytes is not None:
                self.circuit_breaker.record_success()
                cached = orjson.loads(cached_bytes)
                elapsed_sec = time.perf_counter() - t_start
                elapsed_ms = round(elapsed_sec * 1000.0, 3)

                response = ScoreResponse(
                    transaction_id=req.transaction_id,
                    risk_score=float(cached["risk_score"]),
                    decision=cached["decision"],
                    latency_ms=elapsed_ms,
                    model_version=str(cached["model_version"]),
                    reason_codes=[ReasonCode(**rc) for rc in cached["reason_codes"]],
                    redis_fallback=bool(cached.get("redis_fallback", False)),
                    idempotent_replay=True,
                )
                SCORE_REQUESTS_TOTAL.labels(status="200").inc()
                SCORE_LATENCY_SECONDS.observe(elapsed_sec)
                DECISION_OUTCOMES_TOTAL.labels(decision=response.decision).inc()

                audit_record = {
                    "transaction_id": req.transaction_id,
                    "entity_id": req.entity_id,
                    "event_timestamp": req.timestamp,
                    "amount": req.amount,
                    "currency": req.currency,
                    "merchant_id": req.merchant_id,
                    "merchant_category": req.merchant_category,
                    "device_id": req.device_id,
                    "device_type": req.device_type,
                    "raw_features": req.features,
                    "velocity_features": cached.get("velocity_features", {}),
                    "iforest_anomaly_score": cached.get("anomaly_score"),
                    "raw_score": cached.get("raw_score"),
                    "risk_score": response.risk_score,
                    "decision": response.decision,
                    "latency_ms": elapsed_ms,
                    "model_version": response.model_version,
                    "reason_codes": [rc.model_dump() for rc in response.reason_codes],
                    "redis_fallback": response.redis_fallback,
                    "idempotent_replay": True,
                }
                return response, audit_record

        # 2. Online Redis ZSET velocity hydration (+ graceful cold-start fallback)
        if vel_res is None:
            vel_res = self._hydrate_velocity(req, check_breaker=False)

        # 3-5. Thread-safe CPU inference (IForest + calibrated XGBoost/LGBM + TreeSHAP)
        with self._inference_lock:
            x_row, anomaly_score = self.preprocessor.transform_single(
                amount=req.amount,
                merchant_category=req.merchant_category,
                device_type=req.device_type,
                velocity_features=vel_res.features,
                raw_features=req.features,
            )

            raw_prob, risk_score = self.calibrated_model.predict_single_proba(x_row)
            decision = route_decision(
                risk_score=risk_score,
                tau_challenge=self.thresholds.tau_challenge,
                tau_block=self.thresholds.tau_block,
            )

            prefer_positive = decision in {"BLOCK", "CHALLENGE_2FA"}
            reason_codes = self.explainer.extract_top_k(
                x_row=x_row,
                k=3,
                prefer_positive=prefer_positive,
            )

        elapsed_sec = time.perf_counter() - t_start
        elapsed_ms = round(elapsed_sec * 1000.0, 3)

        response = ScoreResponse(
            transaction_id=req.transaction_id,
            risk_score=round(float(risk_score), 6),
            decision=decision,
            latency_ms=elapsed_ms,
            model_version=self.model_version,
            reason_codes=reason_codes,
            redis_fallback=vel_res.redis_fallback,
            idempotent_replay=False,
        )

        # 6. Persist 60s idempotency cache entry if Redis is healthy
        if not vel_res.redis_fallback:
            cache_payload = orjson.dumps(
                {
                    "risk_score": response.risk_score,
                    "raw_score": round(float(raw_prob), 6),
                    "anomaly_score": round(float(anomaly_score), 6),
                    "decision": response.decision,
                    "model_version": response.model_version,
                    "reason_codes": [rc.model_dump() for rc in reason_codes],
                    "velocity_features": vel_res.features,
                    "redis_fallback": False,
                }
            )
            try:
                self.feature_store.set_idempotent_response(
                    req.transaction_id,
                    cache_payload,
                    raise_on_error=True,
                )
            except redis.RedisError as exc:
                self.circuit_breaker.record_failure()
                logger.warning("Redis idempotency cache write failed: %s", exc)

        # 7. Record Prometheus operational metrics
        SCORE_REQUESTS_TOTAL.labels(status="200").inc()
        SCORE_LATENCY_SECONDS.observe(elapsed_sec)
        DECISION_OUTCOMES_TOTAL.labels(decision=decision).inc()

        audit_record: dict[str, Any] = {
            "transaction_id": req.transaction_id,
            "entity_id": req.entity_id,
            "event_timestamp": req.timestamp,
            "amount": req.amount,
            "currency": req.currency,
            "merchant_id": req.merchant_id,
            "merchant_category": req.merchant_category,
            "device_id": req.device_id,
            "device_type": req.device_type,
            "raw_features": req.features,
            "velocity_features": vel_res.features,
            "iforest_anomaly_score": round(float(anomaly_score), 6),
            "raw_score": round(float(raw_prob), 6),
            "risk_score": response.risk_score,
            "decision": response.decision,
            "latency_ms": elapsed_ms,
            "model_version": response.model_version,
            "reason_codes": [rc.model_dump() for rc in reason_codes],
            "redis_fallback": vel_res.redis_fallback,
            "idempotent_replay": False,
        }
        return response, audit_record
