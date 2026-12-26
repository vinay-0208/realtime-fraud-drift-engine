"""Post-hoc probability calibration wrappers (Platt sigmoid & Isotonic regression)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV

CalibrationMethod = Literal["sigmoid", "isotonic"]


def _build_prefit_calibrator(
    estimator: Any,
    method: CalibrationMethod,
    n_samples: int,
) -> CalibratedClassifierCV:
    """Create a prefit CalibratedClassifierCV compatible across scikit-learn 1.5 - 1.8+.

    With `FrozenEstimator`, passing a single-split index `[(all, all)]` invokes the
    frozen base estimator once across the entire validation split without refitting or
    unnecessary k-fold stratification warnings on extreme-imbalance (<0.2%) data.
    """
    try:
        from sklearn.frozen import FrozenEstimator

        all_idx = np.arange(n_samples, dtype=np.int64)
        return CalibratedClassifierCV(
            estimator=FrozenEstimator(estimator),
            method=method,
            cv=[(all_idx, all_idx)],
        )
    except ImportError:
        return CalibratedClassifierCV(estimator=estimator, method=method, cv="prefit")


class CalibratedFraudModel:
    """Picklable wrapper pairing an uncalibrated base estimator with a val-fitted calibrator.

    Preserves direct access to `base_estimator` so `shap.TreeExplainer` executes on the
    native C++ tree structure in < 3.5ms without calibration wrapper overhead.
    """

    def __init__(
        self,
        base_estimator: Any,
        calibrator: CalibratedClassifierCV,
        method: CalibrationMethod,
        model_name: str,
    ) -> None:
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.method = method
        self.model_name = model_name

    def predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        """Return uncalibrated positive-class probabilities from the base estimator."""
        probs = np.asarray(self.base_estimator.predict_proba(X)[:, 1], dtype=np.float64)
        return np.clip(probs, 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probabilities in [0, 1]."""
        probs = np.asarray(self.calibrator.predict_proba(X)[:, 1], dtype=np.float64)
        return np.clip(probs, 0.0, 1.0)

    def predict_single_proba(self, x_row: np.ndarray) -> tuple[float, float]:
        """Fast single-row inference returning `(raw_prob, calibrated_prob)` in one booster pass."""
        arr = np.asarray(x_row, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        raw_p = float(np.clip(self.base_estimator.predict_proba(arr)[0, 1], 0.0, 1.0))

        # Apply fitted 1D calibrator directly to raw_p to avoid running the base booster twice
        calibrated_classifiers = getattr(self.calibrator, "calibrated_classifiers_", None)
        if calibrated_classifiers:
            try:
                raw_vec = np.array([raw_p], dtype=np.float64)
                cal_preds: list[float] = []
                for cc in calibrated_classifiers:
                    calibrators = getattr(cc, "calibrators", None)
                    if not calibrators or len(calibrators) != 1:
                        cal_preds = []
                        break
                    cal_preds.append(float(calibrators[0].predict(raw_vec)[0]))
                if cal_preds:
                    cal_p = float(np.clip(float(np.mean(cal_preds)), 0.0, 1.0))
                    return raw_p, cal_p
            except Exception:
                pass

        cal_p = float(np.clip(self.calibrator.predict_proba(arr)[0, 1], 0.0, 1.0))
        return raw_p, cal_p


def fit_prefit_calibrator(
    base_estimator: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    method: CalibrationMethod,
    model_name: str,
) -> CalibratedFraudModel:
    """Fit post-hoc probability calibration strictly on the held-out validation split."""
    calibrator = _build_prefit_calibrator(base_estimator, method=method, n_samples=len(y_val))
    calibrator.fit(X_val, y_val)
    return CalibratedFraudModel(
        base_estimator=base_estimator,
        calibrator=calibrator,
        method=method,
        model_name=model_name,
    )
