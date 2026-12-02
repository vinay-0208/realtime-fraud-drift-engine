"""Leakage-free feature preprocessing & IsolationForest unsupervised anomaly meta-feature."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from src.data.schema import DEFAULT_LATENT_COLUMNS, HIGH_RISK_MERCHANT_CATEGORIES
from src.features.spec import VELOCITY_FEATURE_NAMES, FeatureSpec

ANOMALY_FEATURE_NAME: str = "anomaly_score"


class FraudFeaturePipeline:
    """Train-fitted preprocessing pipeline + unsupervised IsolationForest meta-feature.

    All statistics (category frequency encodings, column medians, RobustScaler,
    IsolationForest, and anomaly score z-standardization mean/std) are fitted strictly
    on the chronological training split and reused identically in batch evaluation and
    sub-50ms online single-row scoring.
    """

    def __init__(
        self,
        feature_spec: FeatureSpec,
        latent_columns: tuple[str, ...] = DEFAULT_LATENT_COLUMNS,
        n_estimators: int = 200,
        random_state: int = 42,
    ) -> None:
        self.feature_spec = feature_spec
        self.latent_columns = tuple(latent_columns)
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)

        self.base_feature_names: list[str] = [
            *VELOCITY_FEATURE_NAMES,
            "amount",
            "log_amount",
            "is_high_risk_merchant",
            "merchant_category_freq",
            "device_type_freq",
            *self.latent_columns,
        ]
        self.feature_names: list[str] = [*self.base_feature_names, ANOMALY_FEATURE_NAME]

        self.merchant_cat_freq_: dict[str, float] = {}
        self.device_type_freq_: dict[str, float] = {}
        self.medians_: np.ndarray | None = None
        self.anomaly_scaler: RobustScaler | None = None
        self.isolation_forest: IsolationForest | None = None
        self.anomaly_mean_: float = 0.0
        self.anomaly_std_: float = 1.0
        self._is_fitted: bool = False

    def _build_base_matrix(
        self,
        df: pd.DataFrame,
        velocity_df: pd.DataFrame,
    ) -> np.ndarray:
        """Assemble base numeric feature matrix (N x F_base) in canonical column order."""
        n = len(df)
        cols: list[np.ndarray] = []

        for vcol in VELOCITY_FEATURE_NAMES:
            cols.append(velocity_df[vcol].to_numpy(dtype=np.float64))

        amounts = df["amount"].to_numpy(dtype=np.float64)
        cols.append(amounts)
        cols.append(np.log1p(np.maximum(amounts, 0.0)))

        merchant_cats = df["merchant_category"].astype(str)
        is_high_risk = merchant_cats.isin(HIGH_RISK_MERCHANT_CATEGORIES).to_numpy(dtype=np.float64)
        cols.append(is_high_risk)

        m_freq = merchant_cats.map(self.merchant_cat_freq_).fillna(0.0).to_numpy(dtype=np.float64)
        cols.append(m_freq)

        dev_types = df["device_type"].astype(str)
        d_freq = dev_types.map(self.device_type_freq_).fillna(0.0).to_numpy(dtype=np.float64)
        cols.append(d_freq)

        for lcol in self.latent_columns:
            if lcol in df.columns:
                cols.append(pd.to_numeric(df[lcol], errors="coerce").to_numpy(dtype=np.float64))
            else:
                cols.append(np.zeros(n, dtype=np.float64))

        return np.column_stack(cols)

    def _impute(self, X: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None
        out = X.copy()
        nan_mask = ~np.isfinite(out)
        if np.any(nan_mask):
            col_indices = np.where(nan_mask)[1]
            out[nan_mask] = self.medians_[col_indices]
        return out

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        train_velocity_df: pd.DataFrame,
    ) -> np.ndarray:
        """Fit frequency encoders, medians, RobustScaler, and IsolationForest on Train only."""
        self.merchant_cat_freq_ = (
            train_df["merchant_category"].astype(str).value_counts(normalize=True).to_dict()
        )
        self.device_type_freq_ = (
            train_df["device_type"].astype(str).value_counts(normalize=True).to_dict()
        )

        X_base = self._build_base_matrix(train_df, train_velocity_df)
        self.medians_ = np.nanmedian(X_base, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        X_clean = self._impute(X_base)

        self.anomaly_scaler = RobustScaler()
        X_scaled = self.anomaly_scaler.fit_transform(X_clean)

        self.isolation_forest = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=256,
            contamination="auto",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.isolation_forest.fit(X_scaled)

        # Invert decision_function so higher values indicate stronger anomalies
        raw_anomaly = -self.isolation_forest.decision_function(X_scaled)
        self.anomaly_mean_ = float(np.mean(raw_anomaly))
        std_val = float(np.std(raw_anomaly))
        self.anomaly_std_ = std_val if std_val > 1e-9 else 1.0

        # Switch to single-threaded after batch fit to eliminate joblib overhead in <50ms serving
        self.isolation_forest.n_jobs = 1
        self._is_fitted = True

        anomaly_z = ((raw_anomaly - self.anomaly_mean_) / self.anomaly_std_).reshape(-1, 1)
        return np.hstack([X_clean, anomaly_z]).astype(np.float32)

    def transform(
        self,
        df: pd.DataFrame,
        velocity_df: pd.DataFrame,
    ) -> np.ndarray:
        """Transform validation/test/batch DataFrame using strictly Train-fitted parameters."""
        if not self._is_fitted or self.anomaly_scaler is None or self.isolation_forest is None:
            raise RuntimeError("FraudFeaturePipeline must be fitted before calling transform().")

        X_base = self._build_base_matrix(df, velocity_df)
        X_clean = self._impute(X_base)
        X_scaled = self.anomaly_scaler.transform(X_clean)
        raw_anomaly = -self.isolation_forest.decision_function(X_scaled)
        anomaly_z = ((raw_anomaly - self.anomaly_mean_) / self.anomaly_std_).reshape(-1, 1)
        return np.hstack([X_clean, anomaly_z]).astype(np.float32)

    def transform_single(
        self,
        amount: float,
        merchant_category: str,
        device_type: str,
        velocity_features: Mapping[str, float],
        raw_features: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Sub-millisecond single-row feature assembly + IsolationForest anomaly scoring.

        Returns `(feature_vector_float32_1xF, anomaly_score)`.
        """
        if (
            not self._is_fitted
            or self.medians_ is None
            or self.anomaly_scaler is None
            or self.isolation_forest is None
        ):
            raise RuntimeError("FraudFeaturePipeline must be fitted before transform_single().")

        raw = raw_features or {}
        amt = max(float(amount), 0.0)
        n_base = len(self.base_feature_names)
        vec = np.empty((1, n_base), dtype=np.float64)

        pos = 0
        for vcol in VELOCITY_FEATURE_NAMES:
            vec[0, pos] = float(velocity_features.get(vcol, 0.0))
            pos += 1

        vec[0, pos] = amt
        pos += 1
        vec[0, pos] = float(np.log1p(amt))
        pos += 1
        vec[0, pos] = 1.0 if merchant_category in HIGH_RISK_MERCHANT_CATEGORIES else 0.0
        pos += 1
        vec[0, pos] = float(self.merchant_cat_freq_.get(merchant_category, 0.0))
        pos += 1
        vec[0, pos] = float(self.device_type_freq_.get(device_type, 0.0))
        pos += 1

        for lcol in self.latent_columns:
            val = raw.get(lcol)
            vec[0, pos] = float(val) if val is not None else float(self.medians_[pos])
            pos += 1

        # Guard against non-finite inputs
        bad = ~np.isfinite(vec[0])
        if np.any(bad):
            vec[0, bad] = self.medians_[bad]

        scaled = self.anomaly_scaler.transform(vec)
        raw_anom = float(-self.isolation_forest.decision_function(scaled)[0])
        anom_z = (raw_anom - self.anomaly_mean_) / self.anomaly_std_

        full = np.empty((1, n_base + 1), dtype=np.float32)
        full[0, :n_base] = vec[0]
        full[0, n_base] = anom_z
        return full, float(anom_z)
