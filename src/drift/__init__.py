"""Evidently AI statistical drift monitoring worker (PSI & KS tests)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.drift.evaluator import (
    DEFAULT_MONITORED_FEATURES,
    DriftEvaluationReport,
    DriftSeverity,
    FeatureDriftResult,
    classify_psi_severity,
    compute_quantile_psi,
    evaluate_drift,
)

if TYPE_CHECKING:
    from src.drift.worker import (
        DRIFT_ALERT_ACTIVE_GAUGE,
        DRIFT_KS_PVALUE_GAUGE,
        DRIFT_LAST_RUN_TIMESTAMP_GAUGE,
        DRIFT_PSI_GAUGE,
        DRIFT_SAMPLE_SIZE_GAUGE,
        DriftRepository,
        PostgresDriftRepository,
        init_drift_metrics,
        publish_drift_metrics,
        run_drift_check_once,
    )

_WORKER_EXPORTS = frozenset(
    {
        "DRIFT_ALERT_ACTIVE_GAUGE",
        "DRIFT_KS_PVALUE_GAUGE",
        "DRIFT_LAST_RUN_TIMESTAMP_GAUGE",
        "DRIFT_PSI_GAUGE",
        "DRIFT_SAMPLE_SIZE_GAUGE",
        "DriftRepository",
        "PostgresDriftRepository",
        "init_drift_metrics",
        "publish_drift_metrics",
        "run_drift_check_once",
    }
)

__all__ = [
    "DEFAULT_MONITORED_FEATURES",
    "DRIFT_ALERT_ACTIVE_GAUGE",
    "DRIFT_KS_PVALUE_GAUGE",
    "DRIFT_LAST_RUN_TIMESTAMP_GAUGE",
    "DRIFT_PSI_GAUGE",
    "DRIFT_SAMPLE_SIZE_GAUGE",
    "DriftEvaluationReport",
    "DriftRepository",
    "DriftSeverity",
    "FeatureDriftResult",
    "PostgresDriftRepository",
    "classify_psi_severity",
    "compute_quantile_psi",
    "evaluate_drift",
    "init_drift_metrics",
    "publish_drift_metrics",
    "run_drift_check_once",
]


def __getattr__(name: str) -> Any:
    """Lazily expose worker symbols so `python -m src.drift.worker` never double-imports gauges."""
    if name in _WORKER_EXPORTS:
        from src.drift import worker

        return getattr(worker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
