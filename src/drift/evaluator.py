"""Statistical drift evaluation combining Evidently AI, 10-bin quantile PSI, and KS tests."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)

DriftSeverity = Literal["OK", "WARNING", "CRITICAL"]

DEFAULT_MONITORED_FEATURES: tuple[str, ...] = (
    "amount",
    "ratio_to_30d_user_avg",
    "tx_count_10m",
    "tx_count_1h",
    "tx_amount_sum_1h",
    "tx_amount_avg_30d",
    "time_since_last_tx_sec",
    "anomaly_score",
    "risk_score",
)


@dataclass(frozen=True, slots=True)
class FeatureDriftResult:
    """Per-feature PSI, KS test, Evidently detection, and alert status."""

    feature_name: str
    psi_score: float
    ks_statistic: float
    ks_pvalue: float
    evidently_psi: float | None
    evidently_drifted: bool
    severity: DriftSeverity
    alert_triggered: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DriftEvaluationReport:
    """Aggregate snapshot for a single drift evaluation run."""

    run_id: str
    evaluated_at_utc: str
    model_version: str
    sample_size: int
    reference_size: int
    dataset_drift_detected: bool
    drifted_feature_share: float
    critical_alert_features: list[str]
    warning_features: list[str]
    features: list[FeatureDriftResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "evaluated_at_utc": self.evaluated_at_utc,
            "model_version": self.model_version,
            "sample_size": self.sample_size,
            "reference_size": self.reference_size,
            "dataset_drift_detected": self.dataset_drift_detected,
            "drifted_feature_share": self.drifted_feature_share,
            "critical_alert_features": list(self.critical_alert_features),
            "warning_features": list(self.warning_features),
            "features": [f.to_dict() for f in self.features],
        }


def compute_quantile_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) across reference quantile bins.

    Formula:
        PSI = sum_i (P_actual,i - P_expected,i) * ln(P_actual,i / P_expected,i)

    Safely handles zero-inflated/discrete velocity counts (such as `tx_count_10m`)
    by deduplicating interior quantile edges and adding a positive cut above constant
    reference distributions so sudden spikes are accurately detected.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    interior = np.unique(np.quantile(ref, quantiles))

    # Guard against collapsed edges when a zero-inflated feature is >90% identical in baseline
    ref_min = float(np.min(ref))
    ref_max = float(np.max(ref))
    if len(interior) == 0 or (len(interior) == 1 and interior[0] == ref_min and ref_min == ref_max):
        edges = np.array([-np.inf, ref_max + 1e-9, np.inf], dtype=np.float64)
    else:
        # Ensure values strictly equal to the minimum/maximum have distinct tail sensitivity
        cut_points = np.unique(np.concatenate([interior, np.array([ref_max + 1e-9])]))
        edges = np.concatenate(([-np.inf], cut_points, [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)

    # Re-normalize after epsilon floor so both distributions sum to 1.0
    ref_pct = ref_pct / np.sum(ref_pct)
    cur_pct = cur_pct / np.sum(cur_pct)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


def classify_psi_severity(
    psi_score: float,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> tuple[DriftSeverity, bool]:
    """Classify PSI score into OK / WARNING / CRITICAL and alert flag."""
    if psi_score > critical_threshold:
        return "CRITICAL", True
    if psi_score >= warning_threshold:
        return "WARNING", False
    return "OK", False


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    monitored_features: tuple[str, ...] | list[str] = DEFAULT_MONITORED_FEATURES,
    psi_warning_threshold: float = 0.10,
    psi_critical_threshold: float = 0.25,
    model_version: str = "unknown",
    n_bins: int = 10,
) -> DriftEvaluationReport:
    """Evaluate covariate & prediction drift using Evidently AI, 10-bin PSI, and KS tests."""
    common_features = [
        col
        for col in monitored_features
        if col in reference_df.columns and col in current_df.columns
    ]
    if not common_features:
        raise ValueError("No overlapping monitored features between reference and current data.")
    if current_df.empty or reference_df.empty:
        raise ValueError("Reference and current DataFrames must both be non-empty.")

    ref_numeric = reference_df[common_features].apply(pd.to_numeric, errors="coerce")
    cur_numeric = current_df[common_features].apply(pd.to_numeric, errors="coerce")

    valid_features = [
        col
        for col in common_features
        if ref_numeric[col].notna().any() and cur_numeric[col].notna().any()
    ]
    if not valid_features:
        raise ValueError("Reference or current DataFrame has zero finite values across monitored features.")

    # Run Evidently AI DataDriftPreset with PSI statistical test at critical threshold
    evidently_by_col: dict[str, dict[str, Any]] = {}
    dataset_drift = False
    drifted_share = 0.0

    try:
        ev_report = Report(
            metrics=[
                DataDriftPreset(
                    num_stattest="psi",
                    num_stattest_threshold=psi_critical_threshold,
                )
            ]
        )
        ev_report.run(reference_data=ref_numeric[valid_features], current_data=cur_numeric[valid_features])
        ev_dict = ev_report.as_dict()
        for metric_entry in ev_dict.get("metrics", []):
            result = metric_entry.get("result", {})
            if "dataset_drift" in result:
                dataset_drift = bool(result["dataset_drift"])
                drifted_share = float(result.get("share_of_drifted_columns", 0.0))
            if "drift_by_columns" in result:
                evidently_by_col = dict(result["drift_by_columns"])
    except Exception:
        # Keep deterministic PSI/KS calculations resilient if Evidently encounters degenerate input
        logger.warning("Evidently DataDriftPreset failed; falling back to quantile PSI/KS.", exc_info=True)
        evidently_by_col = {}

    feature_results: list[FeatureDriftResult] = []
    critical_features: list[str] = []
    warning_features: list[str] = []

    for col in valid_features:
        ref_raw = ref_numeric[col].to_numpy(dtype=np.float64)
        cur_raw = cur_numeric[col].to_numpy(dtype=np.float64)
        ref_vals = ref_raw[np.isfinite(ref_raw)]
        cur_vals = cur_raw[np.isfinite(cur_raw)]
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        psi_val = compute_quantile_psi(ref_vals, cur_vals, n_bins=n_bins)
        ks_res = ks_2samp(ref_vals, cur_vals)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        ev_col = evidently_by_col.get(col, {})
        ev_psi_raw = ev_col.get("drift_score")
        ev_psi = round(float(ev_psi_raw), 6) if ev_psi_raw is not None else None
        ev_drifted = bool(ev_col.get("drift_detected", psi_val > psi_critical_threshold))

        # Use the stricter of custom quantile PSI and Evidently PSI if both computed,
        # while reporting both transparently so edge shifts are never missed.
        effective_psi = max(psi_val, ev_psi) if ev_psi is not None and np.isfinite(ev_psi) else psi_val
        severity, alert_triggered = classify_psi_severity(
            effective_psi,
            warning_threshold=psi_warning_threshold,
            critical_threshold=psi_critical_threshold,
        )
        if severity == "CRITICAL":
            critical_features.append(col)
        elif severity == "WARNING":
            warning_features.append(col)

        feature_results.append(
            FeatureDriftResult(
                feature_name=col,
                psi_score=round(effective_psi, 6),
                ks_statistic=round(ks_stat, 6),
                ks_pvalue=round(ks_pval, 8),
                evidently_psi=ev_psi,
                evidently_drifted=ev_drifted,
                severity=severity,
                alert_triggered=alert_triggered,
            )
        )

    critical_share = len(critical_features) / max(len(feature_results), 1)
    if not evidently_by_col:
        drifted_share = critical_share
        dataset_drift = len(critical_features) > 0
    else:
        drifted_share = max(drifted_share, critical_share)
        if len(critical_features) > 0:
            dataset_drift = True

    return DriftEvaluationReport(
        run_id=str(uuid4()),
        evaluated_at_utc=datetime.now(UTC).isoformat(),
        model_version=model_version,
        sample_size=int(len(cur_numeric)),
        reference_size=int(len(ref_numeric)),
        dataset_drift_detected=dataset_drift,
        drifted_feature_share=round(drifted_share, 6),
        critical_alert_features=critical_features,
        warning_features=warning_features,
        features=feature_results,
    )
