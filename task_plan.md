# Task Plan: Real-Time Fraud Detection & Drift Monitoring Engine

## Goal
Build and verify `realtime-fraud-drift-engine` across all 6 milestones: containerized infrastructure, zero-skew point-in-time feature store, chronological ML training + calibration, sub-50ms FastAPI + TreeSHAP scoring API, Evidently AI drift monitoring + Prometheus/Grafana observability, and recruiter-ready documentation.

## Next Step
Start Phase 6 (Milestone 6): author recruiter-ready `README.md` with Mermaid system architecture diagram, one-command `docker compose up` quickstart, measured benchmark tables from Milestones 3–5, and 3 concrete Production Failure Modes & Guardrails, then run final regression verification.

## Current Phase
Phase 6

## Phases

### Phase 1: Milestone 1 — Repository Scaffold, Infrastructure & Database Schema
- [x] Read `docs/implementation-plan.pdf` in full and log requirements in `findings.md`
- [x] Create `AGENTS.md`, `task_plan.md`, and `progress.md`
- [x] Scaffold modular directory layout (`src/api`, `src/features`, `src/models`, `src/drift`, `src/data`, `tests`, `monitoring`, `scripts`, `artifacts`, `db`)
- [x] Author `docker-compose.yml`, `Dockerfile`, `.dockerignore`, `db/init.sql`, `.env.example`, `requirements.txt`, `pyproject.toml`
- [x] Author Prometheus/Grafana provisioning & alert configs, `Makefile`, and Windows PowerShell scripts in `scripts/`
- [x] Verify directory layout, Python/YAML/JSON/TOML/PowerShell syntax, and Docker Compose config validity; log results in `progress.md`
- **Status:** complete

### Phase 2: Milestone 2 — Time-Ordered Dataset Pipeline & Zero-Skew Feature Store
- [x] Update `Makefile` and `scripts/*.ps1` to execute tests/training inside Python 3.11 Docker image (`fraud-engine:py311`) with workspace/artifacts mounted
- [x] Implement dataset ingestion supporting Credit Card Fraud (ULB), IEEE-CIS, and deterministic synthetic time-ordered generator (`< 0.2%` fraud rate)
- [x] Implement offline strictly causal point-in-time feature engine (`[t - Δt, t)`)
- [x] Implement online atomic Redis ZSET pipeline feature engine with TTL, idempotency, and cold-start handling
- [x] Build `fraud-engine:py311` and pass `tests/test_feature_parity.py` (8/8) + `ruff check` inside container
- **Status:** complete

### Phase 3: Milestone 3 — Chronological Training, Anomaly Meta-Feature & Probability Calibration
- [x] Implement strict chronological 70/15/15 splitter in `src/models/train.py` with explicit non-overlap assertions
- [x] Implement `FraudFeaturePipeline` (`RobustScaler` + `IsolationForest` `anomaly_score`), `calibration.py` (Platt/Isotonic), and `metrics.py` (`PR-AUC`, `ROC-AUC`, `Recall @ 1% FPR`, `Brier`, `ECE`, `tau_challenge`, `tau_block`)
- [x] Implement benchmark comparison (Logistic Regression, LightGBM, XGBoost), artifact persistence (`model_bundle.joblib`, `thresholds.json`, `reference_baseline.parquet`, `evaluation_report.{json,md}`), and `tests/test_training.py`
- [x] Run `.\scripts\train.ps1`, `.\scripts\test.ps1` (11/11 passed), and `ruff check` (0 errors) inside `fraud-engine:py311`
- **Status:** complete

### Phase 4: Milestone 4 — Sub-50ms FastAPI Inference & TreeSHAP Compliance API
- [x] Implement `src/api/main.py` with Pydantic v2 schemas (`POST /score`, `GET /health`, `GET /metrics`)
- [x] Pre-initialize model artifacts and `shap.TreeExplainer` in FastAPI lifespan
- [x] Implement Redis 8ms timeout circuit-breaker fallback, 60s idempotency cache, and async PostgreSQL audit logging
- [x] Verify sub-50ms latency (`avg=11.88ms`, `p50=10.70ms`, `p99=16.55ms`), compliance reason codes, Prometheus metrics, and resilience behavior (`17/17` pytest, `0` ruff errors)
- **Status:** complete

### Phase 5: Milestone 5 — Observability, Evidently AI Drift Worker & Verification Suite
- [x] Implement `src/drift/evaluator.py` & `src/drift/worker.py` using Evidently AI (`0.6.7`) for 10-bin PSI + KS tests, PostgreSQL `drift_reports` persistence, and Prometheus gauges on `:8001`
- [x] Finalize Grafana dashboard (`7` panels) and Prometheus alert rules (`PSI > 0.25`, p99 `> 50ms`, block-rate anomaly)
- [x] Implement and pass `tests/test_api.py` (6/6) and `tests/test_drift.py` (4/4) — `21/21` total pytest passing, `0` ruff errors
- [x] Create and run `scripts/load_test.py` (`server p99=22.25ms`, `0%` errors), `tests/load/score_load_test.js` (k6), and `scripts/simulate_drift.py` (`8` CRITICAL `PSI > 0.25` alerts triggered)
- **Status:** complete

### Phase 6: Milestone 6 — Recruiter-Ready README & Failure-Mode Documentation
- [ ] Author `README.md` with Mermaid architecture diagram, one-command `docker compose up` quickstart, and measured benchmark tables from Milestones 3–5
- [ ] Document 3 concrete production failure modes & implemented guardrails (cold-start division-by-zero, Redis timeout fallback, duplicate/out-of-order event retries)
- [ ] Run full regression test suite and finalize `progress.md`
- **Status:** pending

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use root `task_plan.md`, `findings.md`, `progress.md` alongside `AGENTS.md` | Explicitly requested by the user prompt for milestone-by-milestone tracking. |
| Enforce 6-phase plan mapping 1:1 to Milestones 1–6 | Keeps verification gates crisp and directly aligned with user milestones. |
| Unified Prometheus metric prefix `fraud_*` across API, drift worker, alerts, and Grafana | Aligns PDF Section 6 and prompt metric requirements cleanly with zero naming drift. |
| Shared `python:3.11-slim` `Dockerfile` (`fraud-engine:py311`) with `uv` + `xgboost-cpu` | Exact runtime parity across `lightgbm 4.6.0`, `xgboost-cpu 2.1.4`, `scikit-learn 1.6.1`, `shap 0.47.2`, and `evidently 0.6.7`, removing ~350 MB of unused CUDA bloat and caching wheels via BuildKit. |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| `docker compose` failed inside sandbox due to `~/.docker/config.json` access restriction | Verified `docker compose --env-file .env.example config --quiet` outside sandbox (exit code 0) and validated all YAML files inside sandbox. |
| Docker Desktop engine exited when standalone `docker desktop start` command finished (Windows Job Object cleanup) | Run `docker desktop start` in the same shell session as Docker build/test/train invocations when Docker Desktop isn't already open in the interactive desktop session. |
| `evidently>=0.4.30` conflicted with `numpy 2.4` / `scipy 1.17` / `scikit-learn 1.9` | Pinned clean mutually compatible ranges (`numpy<2.1`, `scipy<1.15`, `scikit-learn<1.7`, `evidently<0.7`, `xgboost-cpu>=2.1,<3.0`) in `requirements.txt` and `pyproject.toml`. |
| `ruff check` flagged 2 import-order (`I001`) items in `tests/` | Fixed with `ruff check --fix src tests`; verified `All checks passed!`. |
