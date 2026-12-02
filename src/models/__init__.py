"""Chronological training, Isolation Forest anomaly meta-feature, and probability calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.models.calibration import CalibratedFraudModel, CalibrationMethod, fit_prefit_calibrator
from src.models.features_pipeline import ANOMALY_FEATURE_NAME, FraudFeaturePipeline
from src.models.metrics import (
    DecisionLabel,
    ThresholdConfig,
    compute_classification_metrics,
    compute_ece,
    compute_recall_at_fpr,
    evaluate_threshold_routing,
    optimize_decision_thresholds,
    route_decision,
    route_decisions_batch,
)

if TYPE_CHECKING:
    from src.models.train import chronological_split, train_pipeline

__all__ = [
    "ANOMALY_FEATURE_NAME",
    "CalibratedFraudModel",
    "CalibrationMethod",
    "DecisionLabel",
    "FraudFeaturePipeline",
    "ThresholdConfig",
    "chronological_split",
    "compute_classification_metrics",
    "compute_ece",
    "compute_recall_at_fpr",
    "evaluate_threshold_routing",
    "fit_prefit_calibrator",
    "optimize_decision_thresholds",
    "route_decision",
    "route_decisions_batch",
    "train_pipeline",
]


def __getattr__(name: str) -> Any:
    """Lazily expose training entrypoints so serving/metrics modules stay lightweight."""
    if name in {"chronological_split", "train_pipeline"}:
        from src.models import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
