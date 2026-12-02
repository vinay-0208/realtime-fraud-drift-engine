# Findings & Decisions

## Requirements (Extracted from `docs/implementation-plan.pdf` & Prompt)
- **Project**: `realtime-fraud-drift-engine` — Real-Time Fraud Detection & Drift Monitoring Engine.
- **Latency Target**: `< 50ms` p99 load-test target (`< 12.5ms` avg, `< 100ms` hard SLA) at `>= 500 RPS` with `0.00%` HTTP 5xx.
- **Class Imbalance**: `< 0.2%` positive rate (ULB Credit Card Fraud 0.172%; synthetic generator `< 0.2%`; IEEE-CIS ~3.50%).
- **Drift Alert Threshold**: `PSI > 0.25` (critical) and `0.10 <= PSI <= 0.25` (warning), plus two-sample KS test (`p < 0.01`).
- **Stack**: FastAPI, Uvicorn, Pydantic v2, Redis 7.2 (ZSET feature store), PostgreSQL 16, LightGBM, XGBoost, scikit-learn (LogisticRegression, IsolationForest, CalibratedClassifierCV), SHAP (`TreeExplainer`), Evidently AI, Prometheus, Grafana, Docker Compose.

## Research Findings
- **Local Environment**: Windows OS, Python `3.14.4` installed on host (`py --list`), Docker `29.5.2` installed. Containers target `python:3.11-slim` per PDF Section 6.3 (`Custom Python 3.11`) for maximum ML wheel compatibility (`lightgbm`, `xgboost`, `shap`, `evidently`).
- **Workspace Initial State**: Clean git repo (`0579a1e`) containing `.gitignore` and `docs/implementation-plan.pdf`.
- **Feature Contract (`[t - Δt, t)` strictly causal)**:
  - `tx_count_10m`: prior count for `entity_id` in `[t - 600, t)`
  - `tx_count_1h`: prior count for `entity_id` in `[t - 3600, t)`
  - `tx_amount_sum_1h`: prior amount sum for `entity_id` in `[t - 3600, t)`
  - `tx_amount_avg_24h`: prior amount mean for `entity_id` in `[t - 86400, t)` (prior fallback when count == 0)
  - `tx_count_30d` & `tx_amount_avg_30d`: prior count and Bayesian-smoothed mean in `[t - 2592000, t)` (global prior fallback when count == 0)
  - `ratio_to_30d_user_avg`: `amount_t / max(tx_amount_avg_30d, 1.0)`, defaults to `1.0` when `tx_count_30d == 0`
  - `time_since_last_tx_sec`: `t - max(ts_prev)` capped at `2592000.0` (defaults to `2592000.0` when cold-start)
  - `is_cold_start`: `1` when `tx_count_30d == 0` else `0`
  - `merchant_tx_count_1h`: prior count for `merchant_id` in `[t - 3600, t)`
  - `device_tx_count_1h`: prior count for `device_id` in `[t - 3600, t)`
- **Redis Key Design**:
  - `vel:{entity_id}` ZSET, TTL `2678400`s (31d), score = `float(event_timestamp)`, member = `{transaction_id}:{amount:.4f}`.
  - `vel:m:{merchant_id}` and `vel:d:{device_id}` ZSETs, TTL `7200`s (2h), score = `float(event_timestamp)`, member = `{transaction_id}`.
  - `idem:{transaction_id}` string key, TTL `60`s, caching JSON decision payload to guard against gateway retry double-counting.
- **Chronological Partitioning & Calibration**:
  - Strict sort by `event_timestamp`: 70% Train / 15% Calibration & Threshold Validation / 15% Holdout Test.
  - Unsupervised `IsolationForest(n_estimators=200, max_samples=256, contamination="auto")` fit strictly on Train split; meta-feature `iforest_anomaly_score = -decision_function(x)`.
  - Models benchmarked: Logistic Regression (L2, `C=0.1`, `class_weight="balanced"`), XGBoost (`max_depth=6`, `learning_rate=0.03`, `scale_pos_weight`), LightGBM (`num_leaves=31`, `min_child_samples=50`, `learning_rate=0.03`, `is_unbalance=True`) + `iforest_anomaly_score`.
  - Calibration on 15% Validation split (`CalibratedClassifierCV` / Platt sigmoid vs Isotonic) evaluated by Brier Score & ECE; expected-loss decision rule `tau_BLOCK = C_friction / (L_fraud + C_friction)` plus `Recall @ <= 1% FPR` check.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Unified Prometheus metric names (`fraud_score_requests_total`, `fraud_score_latency_seconds`, `fraud_decision_outcomes_total`, `fraud_redis_fallback_total`, `fraud_drift_psi_score`, `fraud_drift_ks_pvalue`) | Satisfies both PDF Section 6 naming conventions and prompt metric requirements cleanly without conflicting names. |
| PostgreSQL tables `transactions`, `scoring_audit_logs`, `drift_reports` + compatibility view `inference_logs` | Satisfies prompt Milestone 1 schema requirements while remaining compatible with PDF Section 6.3 (`inference_logs`) references. |
| Single Python 3.11 `Dockerfile` shared by `api` and `drift-worker` with distinct entrypoints | Eliminates duplicated image layers and guarantees identical Python/feature dependencies across services. |
| Strict `socket_timeout=0.008` (8ms) on Redis pools with graceful fallback | Prevents Redis latency spikes from violating the `< 50ms` p99 SLA while never dropping payment authorization requests. |
| Canonical column name `time_since_last_tx_sec` | Explicitly requested in Milestone 2; documented alongside PDF `secs_since_last_tx` mapping. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| `docker compose` inside sandbox reported `Access is denied` reading user `~/.docker/config.json` | Will test Docker Compose validation cleanly with `DOCKER_CONFIG` or appropriate command check during Milestone 1 verification. |
| `scikit-learn 1.8.0` removed `cv="prefit"` and `FrozenEstimator` with default `cv=None` emitted 5-fold stratification warnings on extreme imbalance | Passed `cv=[(all_idx, all_idx)]` with `FrozenEstimator` in `src/models/calibration.py`, achieving zero-warning exact prefit calibration across sklearn 1.5–1.8+. |
| `IsolationForest(n_jobs=-1)` incurs multi-thread dispatch overhead on single-row scoring | Fit with `n_jobs=-1`, then switch `isolation_forest.n_jobs = 1` (and winning tree booster `n_jobs = 1`) before persistence for sub-2ms single-row inference. |
| `Start-Process "Docker Desktop.exe"` from background shell did not bring up Docker Desktop GUI/engine (`com.docker.service` stopped, `dockerDesktopLinuxEngine` pipe absent) | User must launch Docker Desktop interactively from Windows Start Menu / system tray before container builds and verification can run. |

## Resources
- [implementation-plan.pdf](file:///c:/realtime-fraud-drift-engine/docs/implementation-plan.pdf)
