"""Automated verification suite for Milestone 5 (Evidently AI Drift + PSI/KS + Prometheus)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.config import Settings
from src.drift.evaluator import (
    DEFAULT_MONITORED_FEATURES,
    classify_psi_severity,
    compute_quantile_psi,
    evaluate_drift,
)
from src.drift.worker import (
    DRIFT_ALERT_ACTIVE_GAUGE,
    DRIFT_KS_PVALUE_GAUGE,
    DRIFT_PSI_GAUGE,
    DRIFT_SAMPLE_SIZE_GAUGE,
    DriftEvaluationReport,
    run_drift_check_once,
)
from src.models.train import train_pipeline


class InMemoryDriftRepository:
    """In-memory repository double for verifying worker orchestration and report persistence."""

    def __init__(self, current_df: pd.DataFrame) -> None:
        self._current_df = current_df
        self.persisted_reports: list[DriftEvaluationReport] = []

    def fetch_recent_inferences(
        self,
        limit: int = 5_000,
    ) -> tuple[pd.DataFrame, datetime | None, datetime | None]:
        sub = self._current_df.head(limit).copy()
        now = datetime.now(UTC)
        return sub, now, now

    def persist_report(
        self,
        report: DriftEvaluationReport,
        window_start: datetime | None,
        window_end: datetime | None,
    ) -> int:
        self.persisted_reports.append(report)
        return len(report.features)


@pytest.fixture(scope="module")
def reference_baseline_df(tmp_path_factory: pytest.TempPathFactory) -> pd.DataFrame:
    """Load persisted ./artifacts/reference_baseline.parquet or generate one in tmp."""
    repo_baseline = Path("artifacts") / "reference_baseline.parquet"
    if repo_baseline.exists():
        return pd.read_parquet(repo_baseline)

    out_dir = tmp_path_factory.mktemp("drift_artifacts")
    train_pipeline(dataset="synthetic", rows=20_000, output_dir=out_dir, seed=42)
    return pd.read_parquet(out_dir / "reference_baseline.parquet")


def test_stable_distribution_has_low_psi_and_no_alerts(
    reference_baseline_df: pd.DataFrame,
) -> None:
    """Sampling identically distributed rows from baseline must produce PSI < 0.10 and OK status."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(reference_baseline_df), size=2_000, replace=False)
    stable_current = reference_baseline_df.iloc[idx].reset_index(drop=True)

    report = evaluate_drift(
        reference_df=reference_baseline_df,
        current_df=stable_current,
        monitored_features=DEFAULT_MONITORED_FEATURES,
        model_version="test-v1",
    )

    assert report.sample_size == 2_000
    assert report.critical_alert_features == []
    for feat in report.features:
        assert feat.psi_score < 0.10, f"Unexpected PSI={feat.psi_score} for {feat.feature_name}"
        assert feat.severity == "OK"
        assert feat.alert_triggered is False


def test_covariate_shift_triggers_psi_above_025_and_ks_alert(
    reference_baseline_df: pd.DataFrame,
) -> None:
    """4x amount inflation + velocity surge + score shift must trigger CRITICAL PSI > 0.25 alerts."""
    rng = np.random.default_rng(99)
    idx = rng.choice(len(reference_baseline_df), size=2_000, replace=False)
    shifted = reference_baseline_df.iloc[idx].copy().reset_index(drop=True)

    # Inject severe covariate shift matching Milestone 5 / Section 7.2 demo
    shifted["amount"] = shifted["amount"] * 4.0 + 75.0
    shifted["ratio_to_30d_user_avg"] = shifted["ratio_to_30d_user_avg"] * 3.8
    shifted["tx_count_10m"] = shifted["tx_count_10m"] + rng.integers(2, 6, size=len(shifted))
    shifted["risk_score"] = np.clip(shifted["risk_score"] + 0.18, 0.0, 1.0)

    report = evaluate_drift(
        reference_df=reference_baseline_df,
        current_df=shifted,
        monitored_features=DEFAULT_MONITORED_FEATURES,
        model_version="test-v1",
    )

    by_name = {f.feature_name: f for f in report.features}
    assert report.dataset_drift_detected is True

    for shifted_col in ("amount", "ratio_to_30d_user_avg", "tx_count_10m", "risk_score"):
        res = by_name[shifted_col]
        assert res.psi_score > 0.25, f"Expected PSI > 0.25 for {shifted_col}, got {res.psi_score}"
        assert res.ks_pvalue < 0.01, f"Expected KS p < 0.01 for {shifted_col}, got {res.ks_pvalue}"
        assert res.severity == "CRITICAL"
        assert res.alert_triggered is True
        assert shifted_col in report.critical_alert_features


def test_zero_inflated_feature_psi_handles_collapsed_quantiles() -> None:
    """Zero-inflated baseline (98% zeros) surging to burst counts must still yield PSI > 0.25."""
    ref = np.zeros(2_000, dtype=np.float64)
    ref[:40] = 1.0
    cur = np.full(1_000, 4.0, dtype=np.float64)

    psi = compute_quantile_psi(ref, cur)
    severity, alert = classify_psi_severity(psi)
    assert np.isfinite(psi)
    assert psi > 0.25
    assert severity == "CRITICAL"
    assert alert is True


def test_drift_worker_updates_prometheus_gauges_and_persists_report(
    reference_baseline_df: pd.DataFrame,
) -> None:
    """Worker cycle must persist drift snapshot and expose updated Prometheus gauges."""
    rng = np.random.default_rng(123)
    idx = rng.choice(len(reference_baseline_df), size=500, replace=False)
    shifted = reference_baseline_df.iloc[idx].copy().reset_index(drop=True)
    shifted["amount"] = shifted["amount"] * 5.0
    shifted["model_version"] = "xgboost-iforest-sigmoid-v1.0.0"

    repo = InMemoryDriftRepository(shifted)
    settings = Settings(drift_window_size=500)
    report = run_drift_check_once(
        settings=settings,
        repository=repo,
        reference_df=reference_baseline_df,
        min_samples=30,
    )

    assert report is not None
    assert len(repo.persisted_reports) == 1
    assert "amount" in report.critical_alert_features

    # Confirm Prometheus gauges reflect live drift scores & alert flags
    amount_psi_gauge = DRIFT_PSI_GAUGE.labels(feature="amount")._value.get()
    amount_ks_gauge = DRIFT_KS_PVALUE_GAUGE.labels(feature="amount")._value.get()
    amount_alert_gauge = DRIFT_ALERT_ACTIVE_GAUGE.labels(feature="amount")._value.get()
    sample_size_gauge = DRIFT_SAMPLE_SIZE_GAUGE._value.get()

    assert amount_psi_gauge > 0.25
    assert amount_ks_gauge < 0.01
    assert amount_alert_gauge == 1.0
    assert sample_size_gauge == 500.0

    # Verify insufficient sample guard skips cleanly
    tiny_repo = InMemoryDriftRepository(shifted.head(5))
    skipped = run_drift_check_once(
        settings=settings,
        repository=tiny_repo,
        reference_df=reference_baseline_df,
        min_samples=30,
    )
    assert skipped is None
    assert tiny_repo.persisted_reports == []


def test_drift_evaluator_handles_all_null_column_without_dropping_healthy_features(
    reference_baseline_df: pd.DataFrame,
) -> None:
    """An all-NULL column in production must not drop rows for other healthy monitored features."""
    cur = reference_baseline_df.sample(n=300, random_state=7).copy().reset_index(drop=True)
    cur["anomaly_score"] = np.nan

    report = evaluate_drift(
        reference_df=reference_baseline_df,
        current_df=cur,
        monitored_features=DEFAULT_MONITORED_FEATURES,
        model_version="test-v1",
    )
    evaluated_names = {f.feature_name for f in report.features}
    assert "anomaly_score" not in evaluated_names
    assert "amount" in evaluated_names
    assert report.sample_size == 300


def test_drift_evaluator_drifted_feature_share_consistent_with_critical_alerts(
    reference_baseline_df: pd.DataFrame,
) -> None:
    """drifted_feature_share must never be 0.0 when critical_alert_features is non-empty."""
    cur = reference_baseline_df.sample(n=400, random_state=11).copy().reset_index(drop=True)
    cur["tx_count_10m"] = 6.0

    report = evaluate_drift(
        reference_df=reference_baseline_df,
        current_df=cur,
        monitored_features=DEFAULT_MONITORED_FEATURES,
        model_version="test-v1",
    )
    assert "tx_count_10m" in report.critical_alert_features
    assert report.dataset_drift_detected is True
    expected_min_share = len(report.critical_alert_features) / len(report.features)
    assert report.drifted_feature_share >= expected_min_share - 1e-6


def test_drift_worker_init_gauges_resets_omitted_and_scopes_model_version(
    reference_baseline_df: pd.DataFrame,
) -> None:
    """init_drift_metrics seeds gauges; omitted features reset; window scopes to latest model_version."""
    from src.drift.worker import FETCH_PRODUCTION_WINDOW_SQL, init_drift_metrics

    assert "redis_fallback = FALSE" in FETCH_PRODUCTION_WINDOW_SQL

    init_drift_metrics()
    for feat in DEFAULT_MONITORED_FEATURES:
        assert DRIFT_PSI_GAUGE.labels(feature=feat)._value.get() == 0.0
        assert DRIFT_ALERT_ACTIVE_GAUGE.labels(feature=feat)._value.get() == 0.0

    # Set a stale alert flag on anomaly_score, then run with anomaly_score all-NaN + mixed versions
    DRIFT_ALERT_ACTIVE_GAUGE.labels(feature="anomaly_score").set(1.0)
    cur = reference_baseline_df.sample(n=120, random_state=5).copy().reset_index(drop=True)
    cur["anomaly_score"] = np.nan
    cur["model_version"] = ["v2"] * 80 + ["v1"] * 40

    repo = InMemoryDriftRepository(cur)
    report = run_drift_check_once(
        settings=Settings(drift_window_size=200),
        repository=repo,
        reference_df=reference_baseline_df,
        min_samples=30,
    )
    assert report is not None
    assert report.model_version == "v2"
    assert report.sample_size == 80
    assert DRIFT_ALERT_ACTIVE_GAUGE.labels(feature="anomaly_score")._value.get() == 0.0
