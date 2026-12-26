"""Scheduled Evidently AI drift monitoring worker exposing Prometheus gauges on :8001.

Queries the latest production window from PostgreSQL `scoring_audit_logs`, compares
against `artifacts/reference_baseline.parquet` via `evaluate_drift()`, persists
snapshots to PostgreSQL `drift_reports`, and updates Prometheus gauges scraped by
Prometheus + Grafana alert rules.

Usage:
    python -m src.drift.worker          # continuous scheduled loop + :8001/metrics
    python -m src.drift.worker --once   # single evaluation run
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import psycopg
from prometheus_client import Gauge, start_http_server
from psycopg.types.json import Jsonb

from src.config import Settings, get_settings
from src.drift.evaluator import (
    DEFAULT_MONITORED_FEATURES,
    DriftEvaluationReport,
    evaluate_drift,
)

logger = logging.getLogger(__name__)

# Canonical Prometheus gauges matching AGENTS.md, alert_rules.yml, and Grafana dashboard
DRIFT_PSI_GAUGE = Gauge(
    "fraud_drift_psi_score",
    "Population Stability Index (PSI) for monitored fraud features and risk_score.",
    labelnames=("feature",),
)

DRIFT_KS_PVALUE_GAUGE = Gauge(
    "fraud_drift_ks_pvalue",
    "Two-sample Kolmogorov-Smirnov test p-value for monitored fraud features.",
    labelnames=("feature",),
)

DRIFT_ALERT_ACTIVE_GAUGE = Gauge(
    "fraud_drift_alert_active",
    "1 when feature PSI exceeds critical threshold (> 0.25), else 0.",
    labelnames=("feature",),
)

DRIFT_SAMPLE_SIZE_GAUGE = Gauge(
    "fraud_drift_sample_size",
    "Number of recent production transactions evaluated in the latest drift run.",
)

DRIFT_LAST_RUN_TIMESTAMP_GAUGE = Gauge(
    "fraud_drift_last_run_timestamp",
    "Unix epoch timestamp of the last completed drift evaluation run.",
)

FETCH_PRODUCTION_WINDOW_SQL = """
SELECT
    event_timestamp,
    created_at,
    amount,
    iforest_anomaly_score AS anomaly_score,
    risk_score,
    decision,
    model_version,
    (velocity_features->>'tx_count_10m')::double precision AS tx_count_10m,
    (velocity_features->>'tx_count_1h')::double precision AS tx_count_1h,
    (velocity_features->>'tx_amount_sum_1h')::double precision AS tx_amount_sum_1h,
    (velocity_features->>'tx_amount_avg_24h')::double precision AS tx_amount_avg_24h,
    (velocity_features->>'tx_count_30d')::double precision AS tx_count_30d,
    (velocity_features->>'tx_amount_avg_30d')::double precision AS tx_amount_avg_30d,
    (velocity_features->>'ratio_to_30d_user_avg')::double precision AS ratio_to_30d_user_avg,
    (velocity_features->>'time_since_last_tx_sec')::double precision AS time_since_last_tx_sec,
    (velocity_features->>'merchant_tx_count_1h')::double precision AS merchant_tx_count_1h,
    (velocity_features->>'device_tx_count_1h')::double precision AS device_tx_count_1h
FROM scoring_audit_logs
WHERE idempotent_replay = FALSE
  AND redis_fallback = FALSE
ORDER BY created_at DESC
LIMIT %s
"""

INSERT_DRIFT_REPORT_SQL = """
INSERT INTO drift_reports (
    run_id,
    window_start,
    window_end,
    sample_size,
    feature_name,
    psi_score,
    ks_statistic,
    ks_pvalue,
    severity,
    alert_triggered,
    model_version,
    details
) VALUES (
    %(run_id)s,
    %(window_start)s,
    %(window_end)s,
    %(sample_size)s,
    %(feature_name)s,
    %(psi_score)s,
    %(ks_statistic)s,
    %(ks_pvalue)s,
    %(severity)s,
    %(alert_triggered)s,
    %(model_version)s,
    %(details)s
)
"""


class DriftRepository(Protocol):
    """Storage abstraction for fetching recent inference windows and persisting drift reports."""

    def fetch_recent_inferences(
        self, limit: int
    ) -> tuple[pd.DataFrame, datetime | None, datetime | None]: ...

    def persist_report(
        self,
        report: DriftEvaluationReport,
        window_start: datetime | None,
        window_end: datetime | None,
    ) -> int: ...


class PostgresDriftRepository:
    """PostgreSQL 16 repository reading `scoring_audit_logs` and writing `drift_reports`."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def fetch_recent_inferences(
        self,
        limit: int = 5_000,
    ) -> tuple[pd.DataFrame, datetime | None, datetime | None]:
        with psycopg.connect(
            self._dsn,
            connect_timeout=5,
            options="-c statement_timeout=5000",
            keepalives=1,
            keepalives_idle=2,
            keepalives_interval=1,
            keepalives_count=2,
        ) as conn, conn.cursor() as cur:
            cur.execute(FETCH_PRODUCTION_WINDOW_SQL, (int(limit),))
            rows = cur.fetchall()
            columns = [desc.name for desc in cur.description] if cur.description else []

        if not rows:
            return pd.DataFrame(columns=columns), None, None

        df = pd.DataFrame(rows, columns=columns)
        window_start = pd.to_datetime(df["created_at"]).min().to_pydatetime()
        window_end = pd.to_datetime(df["created_at"]).max().to_pydatetime()
        return df, window_start, window_end

    def persist_report(
        self,
        report: DriftEvaluationReport,
        window_start: datetime | None,
        window_end: datetime | None,
    ) -> int:
        if not report.features:
            return 0
        params_list = [
            {
                "run_id": report.run_id,
                "window_start": window_start,
                "window_end": window_end,
                "sample_size": report.sample_size,
                "feature_name": feat.feature_name,
                "psi_score": feat.psi_score,
                "ks_statistic": feat.ks_statistic,
                "ks_pvalue": feat.ks_pvalue,
                "severity": feat.severity,
                "alert_triggered": feat.alert_triggered,
                "model_version": report.model_version,
                "details": Jsonb(
                    {
                        "evidently_psi": feat.evidently_psi,
                        "evidently_drifted": feat.evidently_drifted,
                        "dataset_drift_detected": report.dataset_drift_detected,
                        "drifted_feature_share": report.drifted_feature_share,
                        "reference_size": report.reference_size,
                    }
                ),
            }
            for feat in report.features
        ]
        with psycopg.connect(
            self._dsn,
            connect_timeout=5,
            options="-c statement_timeout=5000",
            keepalives=1,
            keepalives_idle=2,
            keepalives_interval=1,
            keepalives_count=2,
        ) as conn, conn.cursor() as cur:
            cur.executemany(INSERT_DRIFT_REPORT_SQL, params_list)
            conn.commit()
        return len(params_list)


def init_drift_metrics() -> None:
    """Pre-initialize drift Prometheus gauges so Grafana/Prometheus never see empty series at startup."""
    DRIFT_SAMPLE_SIZE_GAUGE.set(0.0)
    DRIFT_LAST_RUN_TIMESTAMP_GAUGE.set(0.0)
    for feature in DEFAULT_MONITORED_FEATURES:
        DRIFT_PSI_GAUGE.labels(feature=feature).set(0.0)
        DRIFT_KS_PVALUE_GAUGE.labels(feature=feature).set(1.0)
        DRIFT_ALERT_ACTIVE_GAUGE.labels(feature=feature).set(0.0)


def publish_drift_metrics(report: DriftEvaluationReport) -> None:
    """Update Prometheus gauges for Prometheus scrape & Grafana alerting."""
    DRIFT_SAMPLE_SIZE_GAUGE.set(float(report.sample_size))
    DRIFT_LAST_RUN_TIMESTAMP_GAUGE.set(time.time())
    evaluated_names: set[str] = set()
    for feat in report.features:
        evaluated_names.add(feat.feature_name)
        DRIFT_PSI_GAUGE.labels(feature=feat.feature_name).set(float(feat.psi_score))
        DRIFT_KS_PVALUE_GAUGE.labels(feature=feat.feature_name).set(float(feat.ks_pvalue))
        DRIFT_ALERT_ACTIVE_GAUGE.labels(feature=feat.feature_name).set(
            1.0 if feat.alert_triggered else 0.0
        )
    # Reset gauges for any monitored feature omitted from this evaluation cycle
    for feature in DEFAULT_MONITORED_FEATURES:
        if feature not in evaluated_names:
            DRIFT_PSI_GAUGE.labels(feature=feature).set(0.0)
            DRIFT_KS_PVALUE_GAUGE.labels(feature=feature).set(1.0)
            DRIFT_ALERT_ACTIVE_GAUGE.labels(feature=feature).set(0.0)


def run_drift_check_once(
    settings: Settings,
    repository: DriftRepository | None = None,
    reference_df: pd.DataFrame | None = None,
    min_samples: int = 30,
) -> DriftEvaluationReport | None:
    """Execute one drift evaluation cycle against the reference baseline Parquet."""
    baseline_path = Path(settings.artifacts_dir) / "reference_baseline.parquet"
    if reference_df is None:
        if not baseline_path.exists():
            logger.warning("Reference baseline not found at %s; skipping drift run.", baseline_path)
            return None
        ref_df = pd.read_parquet(baseline_path)
    else:
        ref_df = reference_df

    repo = repository or PostgresDriftRepository(settings.postgres_dsn)
    current_df, window_start, window_end = repo.fetch_recent_inferences(settings.drift_window_size)

    if "model_version" in current_df.columns and not current_df["model_version"].isna().all():
        model_version = str(current_df["model_version"].dropna().iloc[0])
        current_df = current_df[current_df["model_version"] == model_version].reset_index(drop=True)
    else:
        model_version = settings.model_version

    if len(current_df) < min_samples:
        logger.info(
            "Insufficient production samples (%d < %d) for model_version=%s; skipping drift evaluation.",
            len(current_df),
            min_samples,
            model_version,
        )
        return None

    report = evaluate_drift(
        reference_df=ref_df,
        current_df=current_df,
        monitored_features=DEFAULT_MONITORED_FEATURES,
        psi_warning_threshold=settings.drift_psi_warning_threshold,
        psi_critical_threshold=settings.drift_psi_critical_threshold,
        model_version=model_version,
    )
    publish_drift_metrics(report)
    repo.persist_report(report, window_start=window_start, window_end=window_end)

    if report.critical_alert_features:
        logger.warning(
            "CRITICAL DRIFT ALERT (PSI > %.2f) | features=%s | sample_size=%d",
            settings.drift_psi_critical_threshold,
            report.critical_alert_features,
            report.sample_size,
        )
    else:
        logger.info(
            "Drift check complete | sample_size=%d | critical=0 | warnings=%d",
            report.sample_size,
            len(report.warning_features),
        )
    return report


def run_worker_loop(
    settings: Settings,
    once: bool = False,
    min_samples: int = 30,
) -> None:
    """Start Prometheus HTTP server (:8001) and run scheduled drift evaluation loop."""
    init_drift_metrics()
    if not once:
        start_http_server(settings.drift_worker_port)
        logger.info(
            "Drift worker Prometheus exporter listening on :%d/metrics (interval=%ds)",
            settings.drift_worker_port,
            settings.drift_check_interval_sec,
        )

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.info("Received signal %d; shutting down drift worker.", signum)
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    while not stop_requested:
        try:
            report = run_drift_check_once(settings=settings, min_samples=min_samples)
            if once and report is not None:
                print(json.dumps(report.to_dict(), indent=2))
        except Exception:
            logger.exception("Drift evaluation cycle failed.")
            if once:
                raise

        if once:
            break

        # Sleep in short increments so SIGTERM exits promptly
        deadline = time.monotonic() + max(5, settings.drift_check_interval_sec)
        while not stop_requested and time.monotonic() < deadline:
            time.sleep(min(2.0, max(0.1, deadline - time.monotonic())))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evidently AI PSI/KS drift monitoring worker.")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single drift evaluation cycle and exit.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=30,
        help="Minimum production rows required to evaluate drift (default: 30).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    settings = get_settings()
    run_worker_loop(settings=settings, once=args.once, min_samples=args.min_samples)


if __name__ == "__main__":
    main()
