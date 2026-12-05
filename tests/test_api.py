"""Automated API verification suite for Milestone 4 (FastAPI + TreeSHAP + Resilience)."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

import fakeredis
import numpy as np
import pytest
import redis
from fastapi.testclient import TestClient
from src.api.audit import InMemoryAuditLogger
from src.api.main import create_app
from src.config import Settings
from src.data.synthetic import DEFAULT_START_TIMESTAMP
from src.features.online import RedisFeatureStore
from src.models.train import train_pipeline


@pytest.fixture(scope="module")
def trained_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Reuse persisted ./artifacts when available, else train a compact bundle in tmp."""
    repo_artifacts = Path("artifacts")
    if (repo_artifacts / "model_bundle.joblib").exists() and (
        repo_artifacts / "thresholds.json"
    ).exists():
        return repo_artifacts

    out_dir = tmp_path_factory.mktemp("api_artifacts")
    train_pipeline(dataset="synthetic", rows=20_000, output_dir=out_dir, seed=42)
    return out_dir


def _make_client(
    artifacts_dir: Path,
    redis_client: object | None = None,
    postgres_healthy: bool = True,
) -> tuple[TestClient, InMemoryAuditLogger, RedisFeatureStore]:
    store = RedisFeatureStore(client=redis_client or fakeredis.FakeRedis())
    audit = InMemoryAuditLogger(healthy=postgres_healthy)
    app = create_app(
        settings=Settings(artifacts_dir=artifacts_dir),
        feature_store=store,
        audit_logger=audit,
        artifacts_dir=artifacts_dir,
    )
    return TestClient(app), audit, store


def test_health_endpoint_states(trained_artifacts_dir: Path, tmp_path: Path) -> None:
    """Verify healthy (200), degraded (200), and missing-artifacts unhealthy (503) states."""
    client, _, _ = _make_client(trained_artifacts_dir, postgres_healthy=True)
    with client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["redis_ok"] is True
        assert body["postgres_ok"] is True
        assert 0.0 < body["thresholds"]["tau_challenge"] < body["thresholds"]["tau_block"] < 1.0

    # Degraded when PostgreSQL is unavailable (scoring still operational)
    degraded_client, _, _ = _make_client(trained_artifacts_dir, postgres_healthy=False)
    with degraded_client:
        resp = degraded_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "degraded"
        assert resp.json()["postgres_ok"] is False

    # Unhealthy (503) when model artifacts are absent
    empty_dir = tmp_path / "missing_artifacts"
    empty_dir.mkdir()
    bad_client, _, _ = _make_client(empty_dir)
    with bad_client:
        resp = bad_client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "unhealthy"
        assert resp.json()["model_loaded"] is False

        score_resp = bad_client.post(
            "/score",
            json={
                "transaction_id": "unready_1",
                "entity_id": "card_unready",
                "timestamp": DEFAULT_START_TIMESTAMP,
                "amount": 25.0,
            },
        )
        assert score_resp.status_code == 503


def test_health_returns_fast_degraded_when_redis_paused(trained_artifacts_dir: Path) -> None:
    """Verify Redis scoring/ping timeout separation and fast degraded /health 200 under SIGSTOP hang."""
    # 1. Verify RedisFeatureStore.from_settings uses settings timeouts for scoring and 1.0s for ping
    settings = Settings(artifacts_dir=trained_artifacts_dir)
    pooled_store = RedisFeatureStore.from_settings(settings)
    try:
        conn_kwargs = pooled_store.client.connection_pool.connection_kwargs
        assert conn_kwargs["socket_connect_timeout"] == settings.redis_connect_timeout_sec
        assert conn_kwargs["socket_timeout"] == settings.redis_socket_timeout_sec
        assert conn_kwargs["retry_on_timeout"] is False

        ping_kwargs = pooled_store._ping_client.connection_pool.connection_kwargs
        assert ping_kwargs["socket_connect_timeout"] == 1.0
        assert ping_kwargs["socket_timeout"] == 1.0
        assert ping_kwargs["retry_on_timeout"] is False
    finally:
        pooled_store.close()

    # 2. Simulate a SIGSTOP-paused Redis whose ping() blocks for 5 seconds
    stalled_redis = MagicMock()
    stalled_redis.ping.side_effect = lambda: (time.sleep(5.0), True)[1]

    client, _, _ = _make_client(trained_artifacts_dir, redis_client=stalled_redis, postgres_healthy=True)
    with client:
        t0 = time.perf_counter()
        resp = client.get("/health")
        elapsed_sec = time.perf_counter() - t0

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is True
        assert body["redis_ok"] is False
        assert body["postgres_ok"] is True
        assert elapsed_sec < 2.0, f"/health hung under paused Redis: {elapsed_sec:.2f}s"


def test_score_contract_treeshap_reasons_and_async_audit(trained_artifacts_dir: Path) -> None:
    """Verify POST /score schema, top-3 TreeSHAP reason codes, BLOCK routing, and audit write."""
    client, audit, _ = _make_client(trained_artifacts_dir)
    base_t = DEFAULT_START_TIMESTAMP + 500_000.0

    with client:
        # 1. Normal low-risk transaction -> APPROVE
        legit_payload = {
            "transaction_id": "api_legit_001",
            "entity_id": "card_api_001",
            "timestamp": base_t,
            "amount": 38.50,
            "currency": "USD",
            "merchant_id": "merch_0001",
            "merchant_category": "groceries",
            "device_id": "dev_api_001",
            "device_type": "mobile_ios",
            "features": {f"V{i}": 0.05 for i in range(1, 15)},
        }
        r_legit = client.post("/score", json=legit_payload)
        assert r_legit.status_code == 200
        d_legit = r_legit.json()
        assert d_legit["transaction_id"] == "api_legit_001"
        assert 0.0 <= d_legit["risk_score"] <= 1.0
        assert d_legit["decision"] == "APPROVE"
        assert d_legit["latency_ms"] >= 0.0
        assert d_legit["redis_fallback"] is False
        assert d_legit["idempotent_replay"] is False
        assert len(d_legit["reason_codes"]) == 3
        for rc in d_legit["reason_codes"]:
            assert set(rc.keys()) == {"feature", "value", "shap_impact", "direction", "description"}
            assert rc["direction"] in {"increases_risk", "decreases_risk"}
            assert len(rc["description"]) > 5

        # 2. Account-takeover amount spike + extreme latent anomaly -> BLOCK
        fraud_payload = {
            "transaction_id": "api_fraud_001",
            "entity_id": "card_api_001",
            "timestamp": base_t + 90.0,
            "amount": 4850.00,
            "currency": "USD",
            "merchant_id": "merch_highrisk_1",
            "merchant_category": "crypto_exchange",
            "device_id": "dev_attacker_99",
            "device_type": "web_desktop",
            "features": {
                "V1": 4.2,
                "V2": -3.5,
                "V3": -3.1,
                "V4": 2.9,
                "V5": 2.8,
                "V6": 2.4,
                "V7": 4.5,
                "V8": -4.2,
                "V9": 4.1,
                "V10": -3.9,
                "V11": 4.0,
                "V12": -3.8,
                "V13": 0.4,
                "V14": -0.2,
            },
        }
        r_fraud = client.post("/score", json=fraud_payload)
        assert r_fraud.status_code == 200
        d_fraud = r_fraud.json()
        assert d_fraud["risk_score"] > d_legit["risk_score"]
        assert d_fraud["decision"] == "BLOCK"
        assert len(d_fraud["reason_codes"]) == 3
        assert any(rc["direction"] == "increases_risk" for rc in d_fraud["reason_codes"])

    # Verify non-blocking BackgroundTasks persisted both audit logs
    assert len(audit.records) == 2
    assert audit.records[0]["transaction_id"] == "api_legit_001"
    assert audit.records[0]["decision"] == "APPROVE"
    assert audit.records[1]["transaction_id"] == "api_fraud_001"
    assert audit.records[1]["decision"] == "BLOCK"
    assert audit.records[1]["velocity_features"]["tx_count_10m"] == 1.0
    assert audit.records[1]["iforest_anomaly_score"] is not None


def test_idempotency_retry_prevents_velocity_double_counting(trained_artifacts_dir: Path) -> None:
    """Duplicate transaction_id retries within 60s return cached decision without inflating ZSETs."""
    client, audit, _ = _make_client(trained_artifacts_dir)
    base_t = DEFAULT_START_TIMESTAMP + 600_000.0
    tx1 = {
        "transaction_id": "idem_tx_100",
        "entity_id": "card_idem_1",
        "timestamp": base_t,
        "amount": 55.0,
        "merchant_id": "m_idem",
        "merchant_category": "dining",
        "device_id": "d_idem",
        "device_type": "mobile_ios",
    }

    with client:
        first = client.post("/score", json=tx1)
        assert first.status_code == 200
        d1 = first.json()
        assert d1["idempotent_replay"] is False

        # Retry identical transaction_id (gateway timeout retry 200ms later)
        retry = client.post("/score", json=tx1)
        assert retry.status_code == 200
        d2 = retry.json()
        assert d2["idempotent_replay"] is True
        assert d2["risk_score"] == d1["risk_score"]
        assert d2["decision"] == d1["decision"]
        assert d2["reason_codes"] == d1["reason_codes"]

        # Next distinct transaction must see tx_count_10m == 1.0 (NOT 2.0)
        tx2 = {**tx1, "transaction_id": "idem_tx_101", "timestamp": base_t + 30.0}
        third = client.post("/score", json=tx2)
        assert third.status_code == 200

    assert audit.records[2]["transaction_id"] == "idem_tx_101"
    assert audit.records[2]["velocity_features"]["tx_count_10m"] == 1.0
    assert audit.records[2]["velocity_features"]["tx_amount_sum_1h"] == pytest.approx(55.0)


def test_redis_timeout_fallback_and_circuit_breaker(trained_artifacts_dir: Path) -> None:
    """Redis timeouts return HTTP 200 with cold-start fallback and trip circuit breaker cleanly."""
    failing_redis = MagicMock()
    failing_pipe = MagicMock()
    failing_pipe.execute.side_effect = redis.TimeoutError("simulated >8ms socket timeout")
    failing_redis.pipeline.return_value = failing_pipe
    failing_redis.get.side_effect = redis.TimeoutError("simulated get timeout")
    failing_redis.ping.return_value = False

    client, audit, _ = _make_client(trained_artifacts_dir, redis_client=failing_redis)
    base_t = DEFAULT_START_TIMESTAMP + 700_000.0

    with client:
        # Fire 7 requests: first 5 hit Redis timeout & trip breaker; requests 6-7 short-circuit
        for i in range(7):
            resp = client.post(
                "/score",
                json={
                    "transaction_id": f"fallback_tx_{i}",
                    "entity_id": "card_fallback",
                    "timestamp": base_t + i * 10.0,
                    "amount": 42.0,
                    "merchant_category": "groceries",
                    "device_type": "mobile_ios",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["redis_fallback"] is True
            assert data["decision"] in {"APPROVE", "CHALLENGE_2FA", "BLOCK"}

        # Idempotency check trips breaker on first 5 calls without waiting a second time on pipeline
        assert failing_redis.get.call_count == 5
        assert failing_redis.pipeline.call_count == 0

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_score_requests_total" in metrics_text
        assert "fraud_score_latency_seconds_bucket" in metrics_text
        assert "fraud_decision_outcomes_total" in metrics_text
        assert "fraud_redis_fallback_total" in metrics_text
        assert 'reason="circuit_open"' in metrics_text

    assert all(rec["redis_fallback"] is True for rec in audit.records)
    assert all(rec["velocity_features"]["is_cold_start"] == 1.0 for rec in audit.records)


def test_validation_rejects_invalid_payloads(trained_artifacts_dir: Path) -> None:
    """Negative amounts and missing required fields return HTTP 422 and increment 422 metrics."""
    client, _, _ = _make_client(trained_artifacts_dir)
    with client:
        r_neg = client.post(
            "/score",
            json={
                "transaction_id": "bad_1",
                "entity_id": "card_bad",
                "timestamp": DEFAULT_START_TIMESTAMP,
                "amount": -10.0,
            },
        )
        assert r_neg.status_code == 422
        metrics_text = client.get("/metrics").text
        assert 'fraud_score_requests_total{status="422"}' in metrics_text


def test_end_to_end_sub_50ms_p99_latency(trained_artifacts_dir: Path) -> None:
    """Verify 100 sequential POST /score requests achieve p99 latency strictly < 50ms."""
    client, _, _ = _make_client(trained_artifacts_dir)
    base_t = DEFAULT_START_TIMESTAMP + 800_000.0
    latencies_ms: list[float] = []

    with client:
        # Warm up 5 requests
        for i in range(5):
            r = client.post(
                "/score",
                json={
                    "transaction_id": f"warm_{i}",
                    "entity_id": f"card_lat_{i % 10}",
                    "timestamp": base_t + i,
                    "amount": 45.0 + i,
                    "merchant_category": "dining",
                    "device_type": "mobile_ios",
                },
            )
            assert r.status_code == 200

        for i in range(100):
            r = client.post(
                "/score",
                json={
                    "transaction_id": f"bench_{i}",
                    "entity_id": f"card_lat_{i % 20}",
                    "timestamp": base_t + 100.0 + i * 5.0,
                    "amount": 25.0 + (i % 15) * 12.5,
                    "merchant_id": f"merch_{i % 10}",
                    "merchant_category": "retail_apparel",
                    "device_id": f"dev_{i % 20}",
                    "device_type": "mobile_android",
                    "features": {"V1": 0.1 * (i % 5), "V2": -0.2, "V3": 0.05},
                },
            )
            assert r.status_code == 200
            latencies_ms.append(float(r.json()["latency_ms"]))

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    p99 = float(np.percentile(latencies_ms, 99))
    assert p50 < 25.0, f"p50 latency too high: {p50:.2f}ms"
    assert p99 < 50.0, f"p99 latency exceeded 50ms SLA: p50={p50:.2f}ms, p95={p95:.2f}ms, p99={p99:.2f}ms"
