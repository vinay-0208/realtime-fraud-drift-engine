# Real-Time Fraud Detection & Drift Monitoring Engine

Production-grade ML scoring and observability system built for **sub-50ms p99 payment fraud inference**, **zero training-serving skew**, **strict chronological evaluation on `< 0.2%` imbalanced streams**, **synchronous TreeSHAP adverse-action compliance explanations**, and **automated PSI/KS drift alerting via Evidently AI, Prometheus, and Grafana**.

| Engineering SLA / Metric | Target | Measured Result |
|---|---|---|
| **Holdout Test PR-AUC** (`0.175%` fraud rate) | `>= 0.84` | **`0.9082`** (`ROC-AUC = 0.9999`) |
| **Holdout Recall @ `<= 1%` FPR** | Maximize | **`1.0000`** (`Block FPR = 0.0111%`) |
| **Probability Calibration** (Holdout Test) | Calibrated posteriors | **`Brier = 0.000255`**, **`ECE = 0.000274`** |
| **Offline-vs-Online Feature Parity** | `< 1e-6` skew | **`max_abs_diff = 9.66e-13`** (`11/11` parity & guardrail tests pass) |
| **Server Scoring Latency (`POST /score` + TreeSHAP)** | `< 50ms` p99 (`0%` 5xx) | **`16.55ms`–`29.18ms` p99** (`0.00%` HTTP 5xx) |
| **Automated Drift Detection** (`PSI > 0.25`, `KS p < 0.01`) | Alert on shift | **9/9 drifted features flagged `CRITICAL`** in live PostgreSQL -> Grafana loop |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline Training & Baseline Pipeline (Zero Data Leakage)"]
        RAW["Time-Ordered Logs (Synthetic / ULB / IEEE-CIS)"]
        SPLIT["Strict Chronological Split (70% Train / 15% Val / 15% Test)"]
        OFF_FEAT["Causal Feature Engine [t - dt, t) (src/features/offline.py)"]
        IFOREST["RobustScaler + IsolationForest Meta-Feature (Train Only)"]
        MODELS["Benchmark: LogisticRegression / LightGBM / XGBoost"]
        CALIB["Platt Sigmoid & Isotonic Calibration + Cost Thresholds (Val Only)"]
        ART["Persisted Artifacts (model_bundle.joblib, thresholds.json)"]
        BASE["Reference Distribution (reference_baseline.parquet)"]

        RAW --> SPLIT --> OFF_FEAT --> IFOREST --> MODELS --> CALIB
        CALIB --> ART
        CALIB --> BASE
    end

    subgraph Online["Online Scoring Path (< 50ms p99 SLA)"]
        GW["Payment Gateway / Client"]
        API["FastAPI + Uvicorn (POST /score, GET /health, GET /metrics)"]
        IDEM["60s Idempotency Cache (idem:tx_id)"]
        REDIS["Redis 7.2 ZSET Feature Store (8ms timeout + Circuit Breaker)"]
        SCORE["IForest + Calibrated XGBoost + Pre-Loaded TreeSHAP Top-3"]
        PG["PostgreSQL 16 (scoring_audit_logs, drift_reports)"]

        GW -->|"POST /score"| API
        API -->|"1. Check Retry"| IDEM
        API -->|"2. Single MULTI/EXEC Pipeline"| REDIS
        REDIS --> SCORE
        ART -.->|"Loaded in Lifespan"| SCORE
        SCORE -->|"3. ORJSONResponse + Reason Codes"| GW
        API -.->|"4. Async BackgroundTasks Write"| PG
    end

    subgraph Obs["Observability & Statistical Drift Monitoring"]
        DRIFT["Evidently AI Drift Worker (10-Bin PSI + KS Test on :8001)"]
        PROM["Prometheus v2.51 (5s Scrape + Alert Rules)"]
        GRAF["Grafana 10.4 (Auto-Provisioned Dashboards)"]

        BASE -.->|"Baseline Parquet"| DRIFT
        PG -->|"Latest N=5000 Rows"| DRIFT
        DRIFT -->|"Persist Snapshots"| PG
        PROM -->|"Scrapes :8000 & :8001"| API
        PROM -->|"Scrapes PSI / KS Gauges"| DRIFT
        PROM --> GRAF
    end
```

---

## One-Command Quickstart

### Prerequisites
- Docker Desktop (with Docker Compose v2)
- `make` (Linux/macOS/Git Bash) or PowerShell (Windows)

### Launch the Entire 6-Service Stack

**Linux / macOS (Makefile):**
```bash
make train          # Trains chronologically inside Python 3.11 container -> persists ./artifacts/
make up             # Creates .env if missing, builds & launches all 6 services
make test           # Runs all 33 pytest suites inside fraud-engine:py311
make test-load      # Runs async load benchmark verifying < 50ms p99 latency
make inject-drift   # Injects covariate shift and verifies PSI > 0.25 alerts
```

**Windows PowerShell (`scripts/`):**
```powershell
.\scripts\train.ps1                                              # Chronological training -> ./artifacts/
.\scripts\up.ps1                                                 # Launch Redis, Postgres, API, Drift Worker, Prometheus, Grafana
.\scripts\test.ps1                                               # Run full 33-test suite inside fraud-engine:py311
.\scripts\test-load.ps1 --url http://localhost:8000 --requests 200 --concurrency 4
.\scripts\inject-drift.ps1 --url http://localhost:8000 --count 500
```

### Live Endpoints & Observability UIs
| Service | URL | Notes |
|---|---|---|
| **FastAPI Swagger UI** | `http://localhost:8000/docs` | Interactive `POST /score` & `GET /health` |
| **API Health Probe** | `http://localhost:8000/health` | Verifies model, Redis, PostgreSQL & thresholds |
| **API Prometheus Metrics** | `http://localhost:8000/metrics` | RPS, latency histogram, decisions, Redis fallbacks |
| **Drift Worker Metrics** | `http://localhost:8001/metrics` | `fraud_drift_psi_score`, `fraud_drift_ks_pvalue`, alerts |
| **Prometheus UI & Alerts** | `http://localhost:9090/alerts` | Scrape targets (`/targets`) & active alert rules |
| **Grafana Dashboard** | `http://localhost:3000` | Credentials from `.env` (`GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`) |

---

## API Contract (`POST /score`)

### Request
```json
{
  "transaction_id": "demo_attack_001",
  "entity_id": "card_demo_user_42",
  "timestamp": 1796227260.0,
  "amount": 4650.00,
  "currency": "USD",
  "merchant_id": "merch_crypto_99",
  "merchant_category": "crypto_exchange",
  "device_id": "dev_unknown_999",
  "device_type": "web_desktop",
  "features": { "V1": 4.1, "V2": -3.6, "V3": -3.2, "V4": 2.9, "V5": 2.7, "V6": 2.3, "V7": 4.3, "V8": -4.0, "V9": 3.9, "V10": -3.7 }
}
```

### Live Response (`HTTP 200 OK`, Measured `15.16ms`)
```json
{
  "transaction_id": "demo_attack_001",
  "risk_score": 0.963391,
  "decision": "BLOCK",
  "latency_ms": 15.155,
  "model_version": "xgboost-iforest-sigmoid-v1.0.0",
  "reason_codes": [
    {
      "feature": "anomaly_score",
      "value": 6.8199,
      "shap_impact": 3.8042,
      "direction": "increases_risk",
      "description": "Multivariate behavior profile deviates strongly from baseline (z=6.82)"
    },
    {
      "feature": "V3",
      "value": -3.2,
      "shap_impact": 1.3893,
      "direction": "increases_risk",
      "description": "Feature 'V3' (value=-3.200) increases predicted fraud risk"
    },
    {
      "feature": "V1",
      "value": 4.1,
      "shap_impact": 1.3875,
      "direction": "increases_risk",
      "description": "Feature 'V1' (value=4.100) increases predicted fraud risk"
    }
  ],
  "redis_fallback": false,
  "idempotent_replay": false
}
```

---

## Measured Benchmarks (Milestones 3–5)

### 1. Chronological Model & Calibration Benchmark (`artifacts/evaluation_report.md`)
Dataset: `60,000` time-ordered transactions (`0.1750%` fraud rate, `seed=42`), strictly partitioned with verified zero timestamp overlap:
- **Train (70%)**: `42,000` rows (`80` frauds) — fits scalers, frequency encoders, `IsolationForest`, and base classifiers.
- **Validation (15%)**: `9,000` rows (`18` frauds) — fits Platt/Isotonic calibrators and expected-loss thresholds (`FPR <= 1%`).
- **Holdout Test (15%)**: `9,000` rows (`7` frauds) — untouched out-of-time evaluation.

| Candidate | Stage | Val PR-AUC | Val ROC-AUC | Val Recall @ 1% FPR | Val Brier Score | Val ECE |
|---|---|---:|---:|---:|---:|---:|
| `logistic_regression` | raw | 0.8706 | 0.9926 | 0.8889 | 0.004283 | 0.008000 |
| `lightgbm` | raw | 0.8351 | 0.9986 | 0.9444 | 0.000360 | 0.000373 |
| `xgboost` | raw | 0.9471 | 0.9990 | 0.9444 | 0.000224 | 0.000279 |
| `lightgbm_sigmoid` | calibrated (Platt) | 0.8351 | 0.9986 | 0.9444 | 0.000314 | 0.000202 |
| `lightgbm_isotonic` | calibrated (Isotonic) | 0.8939 | 0.9993 | 0.9444 | 0.000270 | 0.000000 |
| **`xgboost_sigmoid` (Winner)** | **calibrated (Platt)** | **0.9471** | **0.9990** | **0.9444** | **0.000194** | **0.000330** |
| `xgboost_isotonic` | calibrated (Isotonic) | 0.9471 | 0.9995 | 0.9444 | 0.000166 | 0.000000 |

**Locked Holdout Test Performance (`xgboost-iforest-sigmoid-v1.0.0`):**
- **PR-AUC**: `0.9082` | **ROC-AUC**: `0.9999` | **Recall @ 1% FPR**: `1.0000` | **Brier Score**: `0.000255` | **ECE**: `0.000274`
- **Locked Thresholds** (`L_fraud = $250`, `C_block = $15`, `C_2fa = $2`, `FPR <= 1%`): `tau_challenge = 0.027373`, `tau_block = 0.050000`
- **Holdout Routing**: `BLOCK` `TP=6, FP=1` (`85.71%` recall @ `0.0111%` FPR), `CHALLENGE_2FA` `TP=0, FP=1`, `APPROVE` `TN=8,991, FN=1`, Expected Financial Loss `$267.00`
- **Top Global Feature Importances**: `anomaly_score` (`38.86%`, Rank #1), `V1` (`9.40%`), `ratio_to_30d_user_avg` (`9.28%`), `log_amount` (`9.20%`), `is_high_risk_merchant` (`6.43%`)

### 2. Inference Latency & Load Test Benchmarks
Measured inside `fraud-engine:py311` across full end-to-end inference (Pydantic validation, Redis ZSET pipeline, `IsolationForest`, calibrated `XGBoost`, synchronous TreeSHAP top-3 attribution, `ORJSONResponse`, and async audit enqueue):

| Benchmark Mode | Requests | Concurrency | Error Rate | Throughput | Server Avg | Server p50 | Server p95 | Server p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequential API Profile (`test_api.py`) | 100 | 1 | `0.00%` | — | **11.88ms** | **10.70ms** | **16.22ms** | **16.55ms** |
| Single-Worker ASGI (`load_test.py --in-process`) | 500 | 4 | `0.00%` | 66.41 RPS | **13.90ms** | **12.64ms** | **20.07ms** | **22.25ms** |
| Live 6-Container Docker Stack (4 Uvicorn workers + Redis 7.2 + Postgres 16) | 200 | 4 | `0.00%` | **114.78 RPS** | **19.42ms** | **16.54ms** | **27.17ms** | **29.18ms** |

*(A parameterized k6 500-RPS benchmark suite is also included at `tests/load/score_load_test.js`.)*

### 3. Covariate Shift & Evidently AI Drift Alert Verification
Injecting 4x transaction amount inflation and 10-minute burst velocity surges via `scripts/simulate_drift.py` against `artifacts/reference_baseline.parquet` (`9,000` reference rows):

| Monitored Feature | Standalone PSI (`N=1,000`) | Live Postgres Worker PSI (`N=722`) | KS p-Value | Severity | Alert (`PSI > 0.25`) |
|---|---:|---:|---:|---|---|
| `amount` | 11.7337 | 1.9908 | `< 1e-6` | `CRITICAL` | **True** |
| `ratio_to_30d_user_avg` | 0.1879 | 0.9716 | `< 1e-6` | `WARNING` / `CRITICAL` | **True (live)** |
| `tx_count_10m` | 9.7836 | 5.1600 | `< 1e-6` | `CRITICAL` | **True** |
| `tx_count_1h` | 12.5721 | 6.0647 | `< 1e-6` | `CRITICAL` | **True** |
| `tx_amount_sum_1h` | 13.6266 | 7.0614 | `< 1e-6` | `CRITICAL` | **True** |
| `anomaly_score` | 23.0452 | 13.7485 | `< 1e-6` | `CRITICAL` | **True** |
| `risk_score` | 12.4338 | 12.4338* | `< 1e-6` | `CRITICAL` | **True** |

*(Both `N=1,000` standalone and `N=722` live runs saturated the top reference quantile bin at `100%` mass, producing the identical upper-bin PSI ceiling `12.4338`.)* During live drift injection, the rolling `BLOCK` rate jumped to `~32%`, immediately triggering Prometheus `FraudBlockRateSpike` alongside `fraud_drift_alert_active = 1.0` across all 9 monitored features.

---

## Production Failure Modes & Guardrails

Every failure mode below was explicitly engineered against, verified in automated tests, and validated under container execution:

| Failure Mode | Root Cause & Observed Impact | Implemented Engineering Guardrail | Verification Proof |
|---|---|---|---|
| **1. Cold-Start Entities & Division-by-Zero (`ratio_to_30d_user_avg`)** | New cards/accounts have empty Redis ZSETs (`tx_count_30d == 0`) or sub-dollar prior averages, causing `ZeroDivisionError`, `NaN`, or artificial ratio explosions (`amount / 0.05`) that trigger false-positive customer blocks. | Shared `FeatureSpec` in `src/features/spec.py` computes a Bayesian-smoothed rolling mean anchored to the Train-split median prior `mu_0` (`compute_bayesian_mean`), enforces an `epsilon = 1.0` denominator floor (`amount / max(tx_amount_avg_30d, 1.0)`), and emits explicit cold-start sentinels (`is_cold_start = 1.0`, `ratio_to_30d_user_avg = 1.0`, `time_since_last_tx_sec = 2592000.0`) identically offline and online. | `tests/test_feature_parity.py::test_cold_start_and_ratio_floor_guardrails` |
| **2. Redis Timeout / Cache Eviction & PostgreSQL Pause** | Under network jitter, Redis memory pressure, or a paused PostgreSQL container (`SIGSTOP`), synchronous feature lookups or blocking `BackgroundTasks` DB writes stall FastAPI workers and blow past the 50ms p99 SLA. | Enforced strict `socket_timeout=8ms` and `socket_connect_timeout=20ms` (`retry_on_timeout=False`) on the Redis scoring pool (`src/features/online.py`) wrapped by a thread-safe single-probe half-open `RedisCircuitBreaker` (`src/api/service.py`: 5 consecutive failures open a 5s fail-fast window), plus a non-blocking bounded `queue.Queue(maxsize=4096)` daemon writer for PostgreSQL audits (`src/api/audit.py`) with `fraud_audit_write_failures_total` telemetry. | `tests/test_api.py::test_redis_timeout_fallback_and_circuit_breaker` & `test_queued_postgres_audit_logger_non_blocking_and_failure_metrics` |
| **3. Batch vs. Streaming Timestamp Tie-Breaking, Out-of-Order Events & Duplicate Retries** | Payment gateway network retries submit identical `transaction_id` payloads concurrently or after the 60s cache TTL, inflating `tx_count_10m` and causing self-blocks; simultaneous or late-arriving timestamps cause silent skew between Pandas batch windows and Redis ZSETs. | Enforced strictly causal half-open intervals `[t - dt, t)` in both engines (`np.searchsorted(..., side="left")` in `src/features/offline.py` and `ZRANGEBYSCORE key (t-dt) (t` in `src/features/online.py`), encoded Redis members as `{transaction_id}:{amount:.8f}` with `ZADD NX`, self-`transaction_id` exclusion in window counts, and a 60-second `SET ... NX` `idem:{transaction_id}` cache returning cached decisions without mutating velocity ZSETs. | `tests/test_feature_parity.py` (tie-breaking, out-of-order, post-TTL retry parity) & `tests/test_api.py::test_idempotency_retry_prevents_velocity_double_counting` |
| **4. Single-Row Multi-Thread Overhead & Module Double-Import in Workers** | Discovered during live verification: `IsolationForest(n_jobs=-1)` incurred joblib dispatch overhead on single-row scoring, and eager `worker` imports in `src/drift/__init__.py` caused Prometheus `CollectorRegistry` duplicate-metric crashes under `python -m src.drift.worker`. | Set `isolation_forest.n_jobs = 1` and `base_booster.set_params(n_jobs=1)` post-fit (`src/models/features_pipeline.py`, `src/api/service.py`) and switched `src/drift/__init__.py`, `src/models/__init__.py`, and `src/features/__init__.py` to lazy `__getattr__` exports. | Verified `avg=11.88ms`, `p99=16.55ms` and clean healthy `fraud-drift-worker` startup |

---

## Repository Layout

```text
realtime-fraud-drift-engine/
├── src/
│   ├── config.py                   # Centralized pydantic-settings config (.env driven, zero hardcoded secrets)
│   ├── data/                       # Canonical schema, ULB / IEEE-CIS loaders, deterministic synthetic generator
│   ├── features/                   # Shared math spec (spec.py), offline causal engine, online Redis ZSET store
│   ├── models/                     # Chronological splitter, IsolationForest pipeline, calibration, threshold optimizer, CLI trainer
│   ├── api/                        # FastAPI app, Pydantic v2 schemas, TreeSHAP extractor, circuit breaker, async Postgres audit
│   └── drift/                      # Evidently AI + 10-bin PSI/KS evaluator and scheduled Prometheus drift worker
├── db/init.sql                     # PostgreSQL 16 schema: transactions, scoring_audit_logs, drift_reports, inference_logs view
├── monitoring/
│   ├── prometheus/                 # Scrape configs (api:8000, drift-worker:8001) + 7 SLA/business/drift alert rules
│   └── grafana/                    # Auto-provisioned Prometheus datasource + 7-panel overview dashboard JSON
├── scripts/                        # PowerShell lifecycle wrappers + load_test.py + simulate_drift.py
├── tests/                          # 33 pytest tests (parity, training, API, drift) + k6 load test suite
├── artifacts/                      # Persisted model bundle, thresholds, reference Parquet baseline & evaluation reports
├── Dockerfile                      # Python 3.11-slim + libgomp1 + uv + xgboost-cpu
├── docker-compose.yml              # 6-service orchestration on fraud-net with healthchecks & persistent volumes
├── Makefile                        # Reproducible build, train, test, load-test & drift-injection commands
└── .env.example                    # Documented environment variable template
```

---

## Non-Negotiable Engineering Invariants Enforced
1. **Zero Data Leakage**: Strict chronological 70/15/15 partitioning (`max(train_ts) < min(val_ts) < min(test_ts)` asserted in code); all priors, scalers, frequency encoders, and `IsolationForest` fit exclusively on Train; calibrators and thresholds fit exclusively on Validation.
2. **Zero Training-Serving Skew**: Offline (`src/features/offline.py`) and online (`src/features/online.py`) share exact math in `src/features/spec.py` and the persisted Train `prior_amount`, enforced to `< 1e-6` in CI (`tests/test_feature_parity.py`).
3. **Sub-50ms Latency Budget**: Models and `shap.TreeExplainer` pre-initialized once in FastAPI lifespan; single-round-trip Redis `pipeline(transaction=True)`; non-blocking PostgreSQL writes via `BackgroundTasks`.
4. **Zero Hardcoded Secrets**: All credentials and DSNs load exclusively from `.env` via `src/config.py`; `.env` is gitignored.
