"""Automated verification suite for Milestone 3 chronological training & calibration."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from src.data.synthetic import generate_synthetic_transactions
from src.features.offline import compute_offline_features
from src.features.spec import FeatureSpec
from src.models.features_pipeline import ANOMALY_FEATURE_NAME, FraudFeaturePipeline
from src.models.train import chronological_split, train_pipeline


def test_chronological_split_strict_non_overlap() -> None:
    """Verify 70/15/15 split strictly enforces max(train) < min(val) and max(val) < min(test)."""
    df = generate_synthetic_transactions(n_transactions=4_000, n_entities=120, seed=42)
    # Shuffle input intentionally to prove chronological_split restores strict time order
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    train_df, val_df, test_df = chronological_split(shuffled, train_frac=0.70, val_frac=0.15)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert float(train_df["event_timestamp"].max()) < float(val_df["event_timestamp"].min())
    assert float(val_df["event_timestamp"].max()) < float(test_df["event_timestamp"].min())
    assert train_df["event_timestamp"].is_monotonic_increasing
    assert val_df["event_timestamp"].is_monotonic_increasing
    assert test_df["event_timestamp"].is_monotonic_increasing


def test_zero_leakage_isolation_forest_and_preprocessor() -> None:
    """Prove FraudFeaturePipeline fits strictly on Train and stays invariant to future val/test data."""
    df = generate_synthetic_transactions(n_transactions=3_000, n_entities=100, seed=42)
    train_df, val_df, _ = chronological_split(df, train_frac=0.70, val_frac=0.15)
    spec = FeatureSpec(prior_amount=float(train_df["amount"].median()))

    train_vel = compute_offline_features(train_df, spec=spec)
    val_vel = compute_offline_features(val_df, spec=spec)

    pipe = FraudFeaturePipeline(feature_spec=spec, n_estimators=100, random_state=42)
    X_train = pipe.fit_transform(train_df, train_vel)
    X_val_clean = pipe.transform(val_df, val_vel)

    # Corrupting a copy of val_df with extreme outliers must NOT alter train-fitted scaler/IForest
    val_corrupted = val_df.copy()
    val_corrupted["amount"] = val_corrupted["amount"] * 100.0
    _ = pipe.transform(val_corrupted, val_vel)
    X_val_after = pipe.transform(val_df, val_vel)

    np.testing.assert_allclose(X_val_clean, X_val_after, atol=1e-7)
    assert pipe.feature_names[-1] == ANOMALY_FEATURE_NAME
    assert X_train.shape[1] == len(pipe.feature_names)
    # Train anomaly_score is z-standardized (~mean 0, std 1)
    assert abs(float(np.mean(X_train[:, -1]))) < 1e-4
    assert abs(float(np.std(X_train[:, -1])) - 1.0) < 1e-3

    # Single-row transform must match batch transform exactly
    row0 = val_df.iloc[0]
    vel0 = val_vel.iloc[0].to_dict()
    raw_latents = {c: float(row0[c]) for c in pipe.latent_columns}
    x_single, anom_single = pipe.transform_single(
        amount=float(row0["amount"]),
        merchant_category=str(row0["merchant_category"]),
        device_type=str(row0["device_type"]),
        velocity_features=vel0,
        raw_features=raw_latents,
    )
    np.testing.assert_allclose(x_single[0], X_val_clean[0], atol=1e-5)
    assert abs(anom_single - float(X_val_clean[0, -1])) < 1e-5


def test_end_to_end_training_artifacts_and_fast_treeshap(tmp_path: Path) -> None:
    """Verify full training run, calibrated probabilities, thresholds, PR-AUC > 0.75, and TreeSHAP < 10ms."""
    report = train_pipeline(
        dataset="synthetic",
        rows=25_000,
        output_dir=tmp_path,
        seed=42,
    )

    # 1. All required artifacts exist on disk
    bundle_path = tmp_path / "model_bundle.joblib"
    thresh_path = tmp_path / "thresholds.json"
    baseline_path = tmp_path / "reference_baseline.parquet"
    json_report_path = tmp_path / "evaluation_report.json"
    md_report_path = tmp_path / "evaluation_report.md"

    for p in (bundle_path, thresh_path, baseline_path, json_report_path, md_report_path):
        assert p.exists(), f"Expected artifact missing: {p}"

    # 2. Strict threshold ordering 0 < tau_challenge < tau_block < 1
    thresholds = json.loads(thresh_path.read_text(encoding="utf-8"))
    tau_c = float(thresholds["tau_challenge"])
    tau_b = float(thresholds["tau_block"])
    assert 0.0 < tau_c < tau_b < 1.0, f"Invalid threshold ordering: {tau_c}, {tau_b}"

    # 3. Holdout Test PR-AUC > 0.75 on synthetic benchmark
    assert report["test_metrics"]["pr_auc"] > 0.75, (
        f"Expected Test PR-AUC > 0.75, got {report['test_metrics']['pr_auc']}"
    )

    # 4. Reference baseline Parquet schema & calibrated probability bounds
    baseline_df = pd.read_parquet(baseline_path)
    assert ANOMALY_FEATURE_NAME in baseline_df.columns
    assert "risk_score" in baseline_df.columns
    assert baseline_df["risk_score"].between(0.0, 1.0).all()

    # 5. Reload bundle round-trip + TreeSHAP single-row execution < 10ms
    bundle = joblib.load(bundle_path)
    feature_names: list[str] = bundle["feature_names"]
    calibrated_model = bundle["calibrated_model"]
    base_booster = bundle["base_booster"]

    sample_row = baseline_df[feature_names].iloc[[0]].to_numpy(dtype=np.float32)
    raw_p, cal_p = calibrated_model.predict_single_proba(sample_row)
    assert 0.0 <= raw_p <= 1.0
    assert 0.0 <= cal_p <= 1.0

    explainer = shap.TreeExplainer(base_booster)
    # Warm-up call
    _ = explainer.shap_values(sample_row)

    # Measure median single-row TreeSHAP latency across 15 runs
    latencies_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        shap_vals = explainer.shap_values(sample_row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_shap_ms = float(np.median(latencies_ms))
    assert median_shap_ms < 10.0, f"TreeSHAP single-row latency too slow: {median_shap_ms:.2f}ms"
    assert shap_vals is not None
