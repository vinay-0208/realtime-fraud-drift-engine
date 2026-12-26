# Progress Log

## Session: 2026-12-02

### Current Status
- **Phase:** ALL 6 MILESTONES COMPLETE
- **Started:** 2026-12-02

### Milestone 1 — Actions Taken
- Read `docs/implementation-plan.pdf` (10 pages) in full and recorded architectural constraints, feature definitions, latency budgets, and alerting rules in `findings.md`.
- Initialized `planning-with-files` tracking (`task_plan.md`, `findings.md`, `progress.md`) and authored `AGENTS.md`.
- Created modular package layout: `src/` (`api`, `features`, `models`, `drift`, `data`, `config.py`), `db/init.sql`, `tests/load/`, `monitoring/prometheus/`, `monitoring/grafana/`, `scripts/`, and `artifacts/`.
- Authored `docker-compose.yml` orchestrating 6 services (`redis`, `postgres`, `api`, `drift-worker`, `prometheus`, `grafana`) on `fraud-net` with healthchecks and named volumes.
- Authored `Dockerfile`, `.dockerignore`, `.env.example`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `Makefile`, and Windows PowerShell equivalents (`scripts/*.ps1`).
- Provisioned Prometheus scrape config + 7 alert rules (`FraudAPILatencyP99Critical`, `FraudBlockRateSpike`, `FraudBlockRateDropToZero`, `FraudRedisFallbackActive`, `FraudDataDriftWarning`, `FraudDataDriftCritical`, `FraudKSDriftSignificant`) and Grafana datasource + overview dashboard JSON.

### Milestone 1 — Verification Results
| Check | Command | Expected | Actual | Status |
|-------|---------|----------|--------|--------|
| Plan format validation | `check-complete.ps1 -Validate -PlanFile task_plan.md` | Valid 6-phase plan | `[planning-with-files] Plan format valid (6 phases).` | PASS |
| Directory layout check | `Get-ChildItem -Recurse -Force` (excluding `.git`) | All Milestone 1 dirs & files present | Verified all directories and 36 scaffold files | PASS |
| Python, TOML & Grafana JSON syntax | `py_compile` on `src/*.py`, `tomllib.loads(pyproject.toml)`, `json.loads(fraud_engine_overview.json)` | Exit 0 | `Python, TOML, and Grafana JSON checks passed` | PASS |
| YAML syntax validation | `yaml.safe_load` on `docker-compose.yml` + 4 Prometheus/Grafana YAMLs | Exit 0 | `Validated 5 YAML files successfully` | PASS |
| Docker Compose config | `docker compose --env-file .env.example config --quiet` | Exit 0, zero errors | Exit 0 (clean output) | PASS |
| PowerShell script syntax | AST parse of `scripts/*.ps1` (7 scripts) | Zero parse errors | `All PowerShell scripts parsed cleanly` | PASS |

### Errors
| Error | Resolution |
|-------|------------|
| Initial sandboxed `docker compose` could not read `~/.docker/config.json` | Re-ran `docker compose --env-file .env.example config --quiet` with elevated execution; exited 0 cleanly. |

### Milestone 2 — Actions Taken
- Updated `Makefile`, `docker-compose.yml`, and `scripts/{test,train,test-load,inject-drift}.ps1` to run inside the shared Python 3.11 Docker image (`fraud-engine:py311`) with the workspace mounted to `/app` so trained artifacts persist directly to `./artifacts`.
- Implemented canonical dataset pipeline in `src/data/`:
  - `schema.py`: schema validation & strict chronological `(event_timestamp, transaction_id)` sorting.
  - `synthetic.py`: deterministic synthetic transaction generator (`seed=42`, `< 0.2%` fraud rate across burst velocity, ATO amount spikes, shared-device rings, and zero-day multivariate anomalies).
  - `loader.py`: unified `load_dataset()` supporting `"synthetic"`, `"ulb"` (Credit Card Fraud), and `"ieee_cis"` (`card1 + addr1 + P_emaildomain` composite entity key).
- Implemented zero-skew point-in-time feature store in `src/features/`:
  - `spec.py`: shared `[t - Δt, t)` window math, Bayesian smoothing prior, ratio floor `epsilon=1.0`, cold-start sentinels, and `{transaction_id}:{amount:.8f}` ZSET codec.
  - `offline.py`: vectorized `np.searchsorted` strictly causal engine with duplicate `transaction_id` deduplication and unsorted-input invariance.
  - `online.py`: single-round-trip atomic Redis `pipeline(transaction=True)` (`ZREMRANGEBYSCORE`, `ZRANGEBYSCORE`, `ZCOUNT`, `ZADD`, `EXPIRE`), 60s `idem:{tx_id}` cache, and 8ms timeout/connection graceful fallback.
- Authored `tests/test_feature_parity.py` covering 1,500-event stream parity (`< 1e-6`), cold-start & ratio floor, exact `[t - Δt, t)` boundaries, same-timestamp ties, out-of-order arrivals, duplicate `transaction_id` idempotency, Redis failure fallbacks, and synthetic/ULB/IEEE-CIS loaders.

### Milestone 2 — Verification Results (Partial — Awaiting Docker Daemon)
| Check | Command | Expected | Actual | Status |
|-------|---------|----------|--------|--------|
| Python & PowerShell syntax | `py_compile` (`src/`, `tests/`) + PS AST parse (`scripts/*.ps1`) | Exit 0 | `All Python files compiled cleanly` / `All PowerShell scripts parsed cleanly` | PASS |
| Offline causal math vs spec reference | `compute_offline_velocity_features` vs `compute_velocity_from_history` on 2,000 events | `max_abs_diff < 1e-6` | `max_abs_diff=9.66e-13`, `monotonic=True` | PASS |
| Docker image build | `docker build -t fraud-engine:py311 .` | Build image | Blocked: Docker Desktop daemon not running (`npipe:////./pipe/dockerDesktopLinuxEngine` not found) | BLOCKED |

### Milestone 3 — Actions Taken (Code Complete — Awaiting Docker Desktop Start)
- Added `compute_offline_features` canonical alias in `src/features/offline.py` and `src/features/__init__.py`.
- Implemented modular Milestone 3 pipeline in `src/models/`:
  - `metrics.py`: `PR-AUC`, `ROC-AUC`, `Recall @ 1% FPR`, `Brier Score`, `ECE`, 3-tier financial threshold optimizer (`tau_challenge`, `tau_block` enforcing `FPR <= 1%` and `0 < tau_challenge < tau_block < 1`), and confusion/economics evaluator.
  - `calibration.py`: `CalibratedFraudModel` + version-safe `fit_prefit_calibrator` (`FrozenEstimator` + single-split exact prefit for sklearn 1.6–1.8+, fallback to `cv="prefit"` on 1.5).
  - `features_pipeline.py`: `FraudFeaturePipeline` fitting frequency encoders, medians, `RobustScaler`, and `IsolationForest(n_estimators=200, contamination="auto", random_state=42)` strictly on Train (`anomaly_score` z-standardized), switching to `n_jobs=1` post-fit for fast single-row inference (`transform_single`).
  - `train.py`: strict 70/15/15 `chronological_split` with non-overlap assertions, Logistic Regression / LightGBM / XGBoost benchmark, Validation Platt vs. Isotonic calibration, locked Holdout Test evaluation, artifact persistence (`model_bundle.joblib`, `thresholds.json`, `reference_baseline.parquet`, `evaluation_report.json`, `evaluation_report.md`), and CLI (`--dataset`, `--rows`, `--output-dir`, `--seed`).
- Authored `tests/test_training.py` verifying strict chronological non-overlap, zero leakage, single-row vs. batch transform parity, artifact reload, `0 < tau_challenge < tau_block < 1`, Test `PR-AUC > 0.75`, and `shap.TreeExplainer` single-row latency `< 10ms`.
- Verified Python compilation (`20` files) and zero-warning prefit calibration + `FraudFeaturePipeline` + threshold optimization smoke test on host Python 3.14; full Docker build & container test/train execution blocked until Docker Desktop is started interactively.

### Milestones 2 & 3 — Container Verification Results (`fraud-engine:py311`, Python 3.11.18)
| Check | Command | Expected | Actual | Status |
|---|---|---|---|---|
| Docker image build | `docker build -t fraud-engine:py311 .` (`uv` + `xgboost-cpu`) | Exit 0 | Built & cached (`python 3.11.18`, `lightgbm 4.6.0`, `xgboost-cpu 2.1.4`, `scikit-learn 1.6.1`, `shap 0.47.2`, `evidently 0.6.7`) | PASS |
| Milestone 2 feature parity suite | `.\scripts\test.ps1 -Target tests/test_feature_parity.py` | 8/8 pass (`< 1e-6` skew) | `8 passed` inside `fraud-engine:py311` | PASS |
| Milestone 3 chronological training | `.\scripts\train.ps1` (`60,000` rows, `seed=42`) | Artifacts persisted; zero split overlap | Winner `xgboost-iforest-sigmoid-v1.0.0`: Val PR-AUC `0.9471`, Test PR-AUC `0.9082`, Test ROC-AUC `0.9999`, Test Recall@1%FPR `1.0000`, Brier `0.000255`, ECE `0.000274`, `tau_challenge=0.027373`, `tau_block=0.050000`; persisted all 5 artifacts in `./artifacts/` | PASS |
| Full pytest suite | `.\scripts\test.ps1` | All tests pass (`TreeSHAP < 10ms`) | `11 passed in 19.64s` (`test_feature_parity.py` 8/8 + `test_training.py` 3/3) | PASS |
| Static lint (`ruff`) | `docker run --rm -v "${PWD}:/app" -w /app fraud-engine:py311 ruff check src tests` | 0 errors | `All checks passed!` | PASS |

### Milestone 4 — Actions Taken & Verification Results (`fraud-engine:py311`)
- Implemented modular FastAPI scoring & compliance service in `src/api/`:
  - `schemas.py`: Pydantic v2 `ScoreRequest` (accepting `timestamp` / `event_timestamp` with strict finite/range checks), `ReasonCode` (`feature`, `value`, `shap_impact`, `direction`, `description`), `ScoreResponse`, and `HealthResponse`.
  - `metrics.py`: Prometheus counters & histograms (`fraud_score_requests_total`, `fraud_score_latency_seconds`, `fraud_decision_outcomes_total`, `fraud_redis_fallback_total`).
  - `explainer.py`: Pre-initialized `TreeShapReasonExtractor` with startup C++ warm-up and regulatory adverse-action compliance templates.
  - `audit.py`: Non-blocking `PostgresAuditLogger` (`psycopg_pool.ConnectionPool` writing parameterized JSONB rows into `scoring_audit_logs` via `BackgroundTasks`) + `InMemoryAuditLogger`.
  - `service.py`: `FraudScoringService` loading `artifacts/model_bundle.joblib` + `thresholds.json`, synchronizing online `FeatureSpec` prior with Train median, enforcing `RedisCircuitBreaker` (5 failures -> 5s open cooldown) + 60s `idem:{transaction_id}` cache + calibrated inference + TreeSHAP attribution.
  - `main.py`: Thin FastAPI app (`ORJSONResponse`), lifespan startup/shutdown, `POST /score`, `GET /health`, `GET /metrics`.
- Authored `tests/test_api.py` (6 test suites) covering health readiness states, `POST /score` contract & BLOCK/APPROVE routing, top-3 TreeSHAP reason codes, async audit persistence, 60s idempotency deduplication, Redis timeout fallback + circuit breaker tripping, Prometheus metrics exposition, payload validation (422), and 100-request `< 50ms` p99 latency.

| Check | Command | Expected | Actual | Status |
|---|---|---|---|---|
| API test suite | `.\scripts\test.ps1 -Target tests/test_api.py` | 6/6 pass | `6 passed in 10.71s` | PASS |
| 100-req end-to-end latency | `POST /score` x100 (post-warmup) inside `fraud-engine:py311` | `avg < 12.5ms`, `p99 < 50ms` | `avg=11.88ms`, `p50=10.70ms`, `p95=16.22ms`, `p99=16.55ms`, `max=16.69ms` | PASS |
| Full pytest regression suite | `.\scripts\test.ps1` | All tests pass | `17 passed in 17.24s` (`test_api.py` 6 + `test_feature_parity.py` 8 + `test_training.py` 3) | PASS |
| Static lint (`ruff`) | `docker run --rm -v "${PWD}:/app" -w /app fraud-engine:py311 ruff check src tests` | 0 errors | `All checks passed!` | PASS |

### Milestone 5 — Actions Taken & Verification Results (`fraud-engine:py311`)
- Implemented Evidently AI statistical drift monitoring in `src/drift/`:
  - `evaluator.py`: combines Evidently AI `Report(metrics=[DataDriftPreset(num_stattest="psi", num_stattest_threshold=0.25)])` with exact 10-bin reference-quantile PSI (including zero-inflated velocity feature handling) and two-sample KS tests (`scipy.stats.ks_2samp`), classifying `OK` (`< 0.10`), `WARNING` (`0.10–0.25`), and `CRITICAL` (`> 0.25`).
  - `worker.py`: scheduled & `--once` drift worker querying PostgreSQL `scoring_audit_logs` vs. `artifacts/reference_baseline.parquet`, persisting rows to `drift_reports`, and exposing Prometheus gauges (`fraud_drift_psi_score`, `fraud_drift_ks_pvalue`, `fraud_drift_alert_active`, `fraud_drift_sample_size`, `fraud_drift_last_run_timestamp`) on `:8001/metrics`.
- Updated `monitoring/grafana/dashboards/fraud_engine_overview.json` to 7 panels (RPS/5xx, p50/p95/p99 latency vs. 50ms SLA, decision distribution, PSI trends, KS p-values, active critical drift alert count, and 15m Redis fallback count).
- Authored `tests/test_drift.py` (4 suites), `scripts/load_test.py`, `tests/load/score_load_test.js` (k6 500-RPS suite), and `scripts/simulate_drift.py`. Fixed PowerShell CLI argument forwarding in `scripts/{train,test-load,inject-drift}.ps1`.

| Check | Command | Expected | Actual | Status |
|---|---|---|---|---|
| Full pytest regression suite | `.\scripts\test.ps1` | All 4 test modules pass | `21 passed in 13.76s` (`test_api` 6, `test_drift` 4, `test_feature_parity` 8, `test_training` 3) | PASS |
| Load benchmark (500 req, C=4) | `.\scripts\test-load.ps1 --in-process --requests 500 --concurrency 4` | `0` errors, `server p99 < 50ms` | `0` errors (`0.00%`), `server avg=13.90ms`, `p50=12.64ms`, `p95=20.07ms`, `p99=22.25ms`, `max=23.63ms`, `66.41 RPS` single-worker -> persisted `artifacts/load_test_results.json` | PASS |
| Drift simulation (1,000 shifted txns) | `.\scripts\inject-drift.ps1 --standalone --count 1000` | `PSI > 0.25` & `KS p < 0.01` CRITICAL alerts | `dataset_drift=True`, `8` CRITICAL alerts (`amount` PSI=11.73, `tx_count_10m` PSI=9.78, `anomaly_score` PSI=23.05, `risk_score` PSI=12.43, all `KS p=0.000000`), block rate spiked to `35.6%` -> persisted `artifacts/drift_simulation_results.json` | PASS |
| Static lint (`ruff`) | `docker run --rm -v "${PWD}:/app" -w /app fraud-engine:py311 ruff check src tests scripts` | 0 errors | `All checks passed!` | PASS |
| Grafana dashboard JSON | `json.loads(fraud_engine_overview.json)` | Valid JSON | `Grafana dashboard valid panels: 7` | PASS |

### Live Deployment & Milestone 6 — Actions Taken & Final Verification
- Launched all 6 services (`fraud-api`, `fraud-drift-worker`, `fraud-redis`, `fraud-postgres`, `fraud-prometheus`, `fraud-grafana`) via `.\scripts\up.ps1`; fixed `python -m src.drift.worker` Prometheus `CollectorRegistry` double-import bug in `src/drift/__init__.py` via lazy `__getattr__` exports.
- Verified live `POST /score` (`APPROVE` risk `0.000226` & `BLOCK` risk `0.963391` with top-3 TreeSHAP reason codes), live 200-req HTTP load burst (`114.78 RPS`, `0` errors, server `p99=29.18ms`), and live 500-txn drift injection populating PostgreSQL (`722` audit rows) -> Evidently AI drift worker (`PSI > 0.25` across all 9 features) -> Prometheus/Grafana alerts.
- Authored recruiter-ready `README.md` with Mermaid system architecture diagram, one-command quickstart (Makefile + PowerShell), API contract, measured Milestone 3–5 benchmark tables, and 4 documented Production Failure Modes & Guardrails.

| Final Check | Command | Actual | Status |
|---|---|---|---|
| Full pytest regression suite | `.\scripts\test.ps1` | `21 passed in 12.36s` | PASS |
| Static lint (`ruff`) | `docker run --rm -v "${PWD}:/app" -w /app fraud-engine:py311 ruff check src tests scripts` | `All checks passed!` | PASS |
| Compose validation | `docker compose --env-file .env.example config --quiet` | Exit 0 (`docker-compose.yml valid`) | PASS |
| Live stack health | `docker compose --env-file .env ps` | All 6 containers Up / healthy | PASS |

### Audit Hardening Pass — Actions Taken & Verification Results
- **Multiprocess Metrics & Container Hardening**:
  - Configured `PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc` in `Dockerfile` startup command and `docker-compose.yml` `api` service, wiping stale `.db` files on startup; updated `render_prometheus_metrics()` in `src/api/metrics.py` to aggregate via `CollectorRegistry()` + `multiprocess.MultiProcessCollector(registry)` when `PROMETHEUS_MULTIPROC_DIR` is set (falling back to `generate_latest()` in standalone `pytest`).
  - Added non-root `appuser` (UID/GID `10001`) in `Dockerfile`, bound all host ports in `docker-compose.yml` to `127.0.0.1`, and removed `--web.enable-lifecycle` from Prometheus.
- **Event-Loop Isolation, Timeouts & Pool Guardrails**:
  - Switched `POST /score` in `src/api/main.py` to synchronous `def` (threadpool execution), added `RequestValidationError` handler incrementing `fraud_score_requests_total{status="422"}`, and logged unexpected non-timeout exceptions in `_bounded_ping`.
  - Recorded `get_idempotent_response` `RedisError` exceptions against `self.circuit_breaker` in `src/api/service.py` to skip redundant `pipeline()` waits on paused Redis.
  - Separated scoring (`settings.redis_socket_timeout_sec` / `settings.redis_connect_timeout_sec`) vs. `/health` ping (`1.0s` timeouts) pools in `src/features/online.py`, and clamped `ZREMRANGEBYSCORE` prune cutoffs to `min(event_timestamp, time.time())`.
  - Added `options="-c statement_timeout=1500"` and TCP keepalives to `PostgresAuditLogger` (`src/api/audit.py`) and `PostgresDriftRepository` (`src/drift/worker.py`).
  - Updated `Makefile` `test-load` and `inject-drift` targets with `--add-host=host.docker.internal:host-gateway` and `--url http://host.docker.internal:8000/score`.
- **Defensive Edge Cases**:
  - Filtered finite values per column in `src/drift/evaluator.py` (logging Evidently fallback warnings), replaced `assert` chronological checks with `RuntimeError` in `src/models/train.py`, and corrected `load_ulb_creditcard` docstring in `src/data/loader.py`.

| Hardening Check | Command | Actual | Status |
|---|---|---|---|
| Static lint (`ruff`) | `docker run --rm -v "${PWD}:/app" -w /app fraud-engine:py311 ruff check --no-cache src tests scripts` | `All checks passed!` | PASS |
| Full pytest suite | `.\scripts\test.ps1` | `24 passed in 57.51s` | PASS |
| Live Compose smoke check | `up.ps1 -NoBuild` -> `id`, `/health`, 20x `/score`, 2x `/metrics`, `down.ps1` | `uid=10001(appuser)`, `status=healthy`, `fraud_score_requests_total{status="200"} 20.0` on both scrapes across 4 workers, clean teardown | PASS |

### Adversarial Audit Hardening Pass (Group A + Group B) — Actions Taken & Verification Results
- **Status**: `complete` — `ruff check src tests scripts` (`All checks passed!`), `.\scripts\test.ps1` (`33 passed in 17.28s`), `.\scripts\validate-compose.ps1` (`docker-compose.yml syntax is valid.`), Grafana JSON (`7` panels valid), and live 6-container Compose smoke check + teardown (`PASS`).
- **Verified Artifacts**:
  - **C1 (Non-Blocking Audit Queue & Failure Metrics)**: Converted `PostgresAuditLogger` in `src/api/audit.py` to non-blocking `queue.Queue(maxsize=4096)` drained by a dedicated daemon thread with bounded `<= 2.0s` shutdown flush; added `AUDIT_WRITE_FAILURES_TOTAL` (`fraud_audit_write_failures_total{reason="db_error|queue_full"}`) in `src/api/metrics.py`.
  - **C2 (Pre-Init Metrics, PromQL Null-Safety & Multiprocess Isolation)**: Added `init_metrics()` (`src/api/metrics.py`, invoked in `src/api/main.py` lifespan) and `init_drift_metrics()` (`src/drift/worker.py`); added `or vector(0)` guards to `monitoring/prometheus/alert_rules.yml` and `monitoring/grafana/dashboards/fraud_engine_overview.json`; scoped `PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc` strictly inline to the `uvicorn` command in `docker-compose.yml` (verified `UNSET` inside `docker exec fraud-api`).
  - **H1 (Atomic Duplicate `transaction_id` Self-Exclusion & `ZADD NX`)**: Added `decode_entity_member()` (`src/features/spec.py`), excluded matching `transaction_id` from entity/merchant/device windows via `ZSCORE` + member filtering, and switched `ZADD` and `SET idem:{tx_id}` to `nx=True` (`src/features/online.py`).
  - **H2 + Prior #8 (Thread-Safe Inference, Single-Probe Half-Open Breaker & Single-Pass Calibration)**: Added `threading.Lock` + single-probe `_half_open_in_flight` gate and stale-success guard to `RedisCircuitBreaker`, guarded CPU-only model + TreeSHAP inference with `self._inference_lock` (`src/api/service.py`), and updated `CalibratedFraudModel.predict_single_proba` (`src/models/calibration.py`) to run the base booster once (`diff = 0.0` vs `CalibratedClassifierCV.predict_proba`).
  - **H3 (Non-Root Cache & UID Compatibility)**: Added `ENV RUFF_CACHE_DIR=/tmp/ruff_cache` and pinned `"uv>=0.13,<0.14"` in `Dockerfile`, set `cache_dir = "/tmp/pytest_cache"` in `pyproject.toml`, added `--user "$$(id -u):$$(id -g)"` in `Makefile`, and mounted `./artifacts:/app/artifacts:ro` on `api` in `docker-compose.yml`.
  - **H4, H5, M1–M3, M5, L1–L3**: Excluded `redis_fallback = FALSE`, scoped to latest `model_version`, batched `executemany`, and set `statement_timeout=5000` in `src/drift/worker.py`; enforced `np.isfinite` checks in `src/data/schema.py` and `src/features/offline.py`; bounded `ScoreRequest.features` (`<= 64` keys, `<= 64`-char names) and `timestamp` (`>= 2000-01-01`, `<= now + 300s`) in `src/api/schemas.py`; handled corrupt ZSET members (`corrupt_member`), recorded `set_idempotent_response` errors, and tightened `redis_connect_timeout_ms=20.0` (`src/config.py`, `.env.example`); aligned TreeSHAP compliance descriptions (`src/api/explainer.py`); synchronized `drifted_feature_share` (`src/drift/evaluator.py`) and reset omitted gauges (`src/drift/worker.py`); URL-encoded `postgres_dsn` credentials (`src/config.py`), added required env guards in `docker-compose.yml` + `scripts/validate-compose.ps1`, aligned default `model_version` (`xgboost-iforest-sigmoid-v1.0.0`), and synced `AGENTS.md` and `README.md` + 9 new regression tests (`33` total).
- **Untouched Boundaries**: Preserved frozen training artifacts (`artifacts/model_bundle.joblib`, `artifacts/thresholds.json`, `artifacts/reference_baseline.parquet`, `artifacts/evaluation_report.{json,md}`), skipped **M4** calibration split refactor, preserved `GET /health` HTTP `200` degraded status and unauthenticated `127.0.0.1` `POST /score` contracts.
- **Stop/Escalate Condition**: Any regression in the 33-test suite, `ruff check`, Compose validation, or non-root/multiprocess live smoke check halts push and triggers targeted debugging (max 3 attempts).

| Adversarial Hardening Gate | Command | Actual | Status |
|---|---|---|---|
| Docker image rebuild | `docker build -t fraud-engine:py311 .` | Built cleanly (`uv 0.13.12`, `appuser` UID `10001`) | PASS |
| Static lint (`ruff`) | `docker run --rm -v "${PWD}:/app" -w /app fraud-engine:py311 ruff check src tests scripts` | `All checks passed!` (zero cache permission errors) | PASS |
| Full pytest regression suite | `.\scripts\test.ps1` | `33 passed in 17.28s` (`cachedir: /tmp/pytest_cache`) | PASS |
| Compose & Grafana JSON | `.\scripts\validate-compose.ps1` + JSON parse | `docker-compose.yml syntax is valid.` / `7` panels | PASS |
| Live 6-service smoke check | `up.ps1 -NoBuild` -> `id`, `env`, `/health`, `/metrics`, 20x `/score`, `down.ps1` | `uid=10001(appuser)`, `exec PROMETHEUS_MULTIPROC_DIR=UNSET`, `status=healthy`, pre-init `BLOCK` & `audit_fail` present, `20.0` on both scrapes, `Remaining fraud-* containers: NONE` | PASS |
