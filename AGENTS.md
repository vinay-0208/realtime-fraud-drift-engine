# AGENTS.md — `realtime-fraud-drift-engine`

Project-specific engineering contract for AI agents and contributors working on the **Real-Time Fraud Detection & Drift Monitoring Engine**.

## 1. Architecture Overview
- **Offline Training & Baseline Pipeline** (`src/data/`, `src/features/offline.py`, `src/models/train.py`):
  - Time-ordered ingestion (ULB Credit Card Fraud, IEEE-CIS, or deterministic synthetic generator with `< 0.2%` fraud rate).
  - Strict chronological split: **70% Train / 15% Calibration & Threshold Validation / 15% Holdout Test**.
  - Point-in-time causal behavioral features (`[t - Δt, t)`).
  - Unsupervised `IsolationForest` meta-feature (`iforest_anomaly_score`) + LightGBM / XGBoost / Logistic Regression benchmark.
  - Post-hoc Platt / Isotonic probability calibration + expected-loss thresholding (`APPROVE`, `CHALLENGE_2FA`, `BLOCK`).
  - Persists model binaries, calibrator, threshold config, feature spec, TreeSHAP explainer metadata, and reference baseline Parquet to `artifacts/`.
- **Online Scoring Service** (`src/api/`, `src/features/online.py`):
  - FastAPI + Uvicorn (`ORJSONResponse`), Pydantic v2 schemas, pre-loaded model + `shap.TreeExplainer` in lifespan.
  - Single-round-trip Redis ZSET pipeline (`vel:{entity_id}`, `vel:m:{merchant_id}`, `vel:d:{device_id}`) with `socket_timeout=8ms` and 60s idempotency cache (`idem:{transaction_id}`).
  - Non-blocking async audit persistence to PostgreSQL `scoring_audit_logs` via `BackgroundTasks`.
  - Prometheus metrics at `GET /metrics`; readiness probe at `GET /health`.
- **Observability & Drift Worker** (`src/drift/worker.py`, `monitoring/`):
  - Scheduled Evidently AI worker querying recent PostgreSQL `scoring_audit_logs` vs. `artifacts/reference_baseline.parquet`.
  - Computes 10-bin quantile PSI + two-sample KS p-values, persists to `drift_reports`, exposes Prometheus gauges (`fraud_drift_psi_score`, `fraud_drift_ks_pvalue`), and triggers alerts when `PSI > 0.25`.

## 2. Non-Negotiable Engineering Invariants
1. **Zero Data Leakage**:
   - Every dataset split, rolling window, imputer, scaler, frequency encoder, Isolation Forest, and probability calibrator MUST preserve strict chronological order by `event_timestamp`.
   - NEVER use `train_test_split(..., shuffle=True)` or random K-fold CV.
   - All rolling aggregations MUST strictly exclude the target transaction and any future events (`t_i < t_target`).
2. **Zero Training-Serving Skew**:
   - Offline (`src/features/offline.py`) and online (`src/features/online.py`) feature engines MUST share the exact mathematical specification in `src/features/spec.py`:
     - Causal windows `[t - Δt, t)` for `10m` (`600s`), `1h` (`3600s`), `24h` (`86400s`), `30d` (`2592000s`).
     - Cold-start defaults: `is_cold_start = 1`, `ratio_to_30d_user_avg = 1.0`, `time_since_last_tx_sec = 2592000.0`, Bayesian smoothing prior fallback for `tx_amount_avg_24h` / `tx_amount_avg_30d`.
     - Ratio floor `epsilon = 1.0`: `amount / max(tx_amount_avg_30d, 1.0)`.
   - Automated parity tests (`tests/test_feature_parity.py`) MUST pass within `1e-6` tolerance.
3. **Sub-50ms Latency Budget (`POST /score`)**:
   - Validation `< 1ms`, Redis pipeline `< 4ms`, IForest + LightGBM `< 2.5ms`, TreeSHAP `< 3.5ms`, serialization `< 1.5ms` -> target `< 12.5ms` avg, `< 50ms` p99.
   - Never initialize models or SHAP explainers inside request handlers.
   - Never block `POST /score` on PostgreSQL writes.
4. **Resilience & Security**:
   - NEVER hardcode passwords, API keys, or DSNs; load exclusively via `src/config.py` / `.env` (`.env` is gitignored; `.env.example` documents all variables).
   - Redis failures/timeouts (`> 8ms`) MUST degrade gracefully to cold-start velocity defaults, increment `fraud_redis_fallback_total`, and return HTTP 200.
   - Duplicate `transaction_id` retries within 60s MUST return cached decisions from `idem:{transaction_id}` without inflating velocity windows.

## 3. Canonical Feature & Metric Contracts
- **Velocity Features**: `tx_count_10m`, `tx_count_1h`, `tx_amount_sum_1h`, `tx_amount_avg_24h`, `tx_count_30d`, `tx_amount_avg_30d`, `ratio_to_30d_user_avg`, `time_since_last_tx_sec`, `is_cold_start`, `merchant_tx_count_1h`, `device_tx_count_1h`.
- **Prometheus Metrics**:
  - `fraud_score_requests_total` (Counter, labels: `status`)
  - `fraud_score_latency_seconds` (Histogram, buckets tuned around 1ms–250ms)
  - `fraud_decision_outcomes_total` (Counter, labels: `decision`)
  - `fraud_redis_fallback_total` (Counter, labels: `reason`)
  - `fraud_audit_write_failures_total` (Counter, labels: `reason`)
  - `fraud_drift_psi_score` (Gauge, labels: `feature`)
  - `fraud_drift_ks_pvalue` (Gauge, labels: `feature`)
  - `fraud_drift_alert_active` (Gauge, labels: `feature`)

## 4. Coding Standards
- Python 3.11+ compatible typing (`from __future__ import annotations`, explicit type hints, Pydantic v2 models).
- Flat control flow with guard clauses; keep route handlers thin (delegate feature/model/DB logic to dedicated modules).
- Forward slashes (`/`) in relative paths across code, scripts, and Dockerfiles; no hardcoded absolute user paths.
- Deterministic RNG seeds (`42`) for synthetic data generation, training, and tests.

## 5. Verification Commands
- **Validate Compose Config**: `docker compose config --quiet` (or `.\scripts\validate-compose.ps1`)
- **Feature Parity Tests**: `pytest tests/test_feature_parity.py -v`
- **Chronological Training**: `python -m src.models.train` (or `make train` / `.\scripts\train.ps1`)
- **API & Drift Tests**: `pytest tests/test_api.py tests/test_drift.py -v`
- **Full Test Suite**: `pytest -v`
- **Load Benchmark**: `python scripts/load_test.py` (or `k6 run tests/load/score_load_test.js`)
- **Drift Simulation**: `python scripts/simulate_drift.py`
