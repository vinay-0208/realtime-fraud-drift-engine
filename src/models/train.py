"""Chronological fraud model training, IsolationForest meta-feature, calibration, and benchmarking.

Usage:
    python -m src.models.train --dataset synthetic --rows 60000 --output-dir artifacts --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.data.loader import DatasetSource, load_dataset
from src.data.schema import DEFAULT_LATENT_COLUMNS
from src.features.offline import compute_offline_features
from src.features.spec import DEFAULT_PRIOR_WEIGHT, RATIO_FLOOR_EPSILON, FeatureSpec
from src.models.calibration import CalibratedFraudModel, CalibrationMethod, fit_prefit_calibrator
from src.models.features_pipeline import ANOMALY_FEATURE_NAME, FraudFeaturePipeline
from src.models.metrics import (
    ThresholdConfig,
    compute_classification_metrics,
    evaluate_threshold_routing,
    optimize_decision_thresholds,
    route_decisions_batch,
)

logger = logging.getLogger(__name__)


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split transactions strictly chronologically into Train / Validation / Test.

    Ensures zero timestamp overlap at split boundaries:
        max(train.event_timestamp) < min(val.event_timestamp)
        max(val.event_timestamp) < min(test.event_timestamp)
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0.")

    ordered = df.sort_values(
        by=["event_timestamp", "transaction_id"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(ordered)
    if n < 30:
        raise ValueError(f"Dataset too small ({n} rows) for 70/15/15 chronological split.")

    ts = ordered["event_timestamp"].to_numpy(dtype=np.float64)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    # Advance boundary past exact timestamp ties so strict inequality (<) always holds
    while train_end < n - 2 and ts[train_end - 1] >= ts[train_end]:
        train_end += 1
    val_end = max(val_end, train_end + 1)
    while val_end < n - 1 and ts[val_end - 1] >= ts[val_end]:
        val_end += 1

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Chronological split produced an empty partition.")

    if float(train_df["event_timestamp"].max()) >= float(val_df["event_timestamp"].min()):
        raise RuntimeError("Chronological leakage detected between Train and Validation splits.")
    if float(val_df["event_timestamp"].max()) >= float(test_df["event_timestamp"].min()):
        raise RuntimeError("Chronological leakage detected between Validation and Test splits.")
    return train_df, val_df, test_df


def _detect_latent_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """Detect ordered V1..Vk numeric covariates present in the dataset."""
    v_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    if v_cols:
        return tuple(sorted(v_cols, key=lambda c: int(c[1:])))
    return DEFAULT_LATENT_COLUMNS


def _extract_feature_importances(
    booster: Any,
    feature_names: list[str],
    top_k: int = 15,
) -> list[dict[str, float | str]]:
    """Extract normalized global feature importances from a fitted tree model."""
    raw_imp = getattr(booster, "feature_importances_", None)
    if raw_imp is None:
        return []
    imp = np.asarray(raw_imp, dtype=np.float64)
    total = float(np.sum(imp))
    norm = imp / total if total > 0.0 else imp
    order = np.argsort(-norm)[:top_k]
    return [
        {
            "feature": feature_names[int(i)],
            "importance": round(float(norm[int(i)]), 6),
            "raw_importance": round(float(imp[int(i)]), 4),
        }
        for i in order
    ]


def _render_markdown_report(report: dict[str, Any]) -> str:
    """Format the full Milestone 3 benchmark and evaluation report as Markdown."""
    winner = report["winner"]
    splits = report["splits"]
    thresh = report["thresholds"]
    test_metrics = report["test_metrics"]
    test_routing = report["test_routing"]

    lines: list[str] = [
        "# Fraud Model Evaluation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Dataset:** `{report['dataset']}` (`{report['total_rows']:,}` rows, fraud rate `{report['overall_fraud_rate']:.4%}`)",
        f"- **Winning Model:** `{winner['name']}` (`{winner['calibration_method']}` calibration, version `{winner['model_version']}`)",
        f"- **Locked Thresholds:** `tau_challenge = {thresh['tau_challenge']:.6f}`, `tau_block = {thresh['tau_block']:.6f}`",
        "",
        "## Chronological Partition Summary (Zero Overlap Verified)",
        "",
        "| Split | Rows | Frauds | Fraud Rate | Start Timestamp | End Timestamp |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "val", "test"):
        sp = splits[name]
        lines.append(
            f"| {name.capitalize()} | {sp['rows']:,} | {sp['frauds']:,} | {sp['fraud_rate']:.4%} | "
            f"{sp['min_timestamp']:.2f} | {sp['max_timestamp']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Validation Benchmark Comparison (Pre- vs. Post-Calibration)",
            "",
            "| Candidate | Stage | PR-AUC | ROC-AUC | Recall @ 1% FPR | Brier Score | ECE |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["validation_benchmark"]:
        lines.append(
            f"| `{row['candidate']}` | {row['stage']} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['recall_at_1pct_fpr']:.4f} | {row['brier_score']:.6f} | {row['ece']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Untouched Holdout Test Performance (Locked Model & Thresholds)",
            "",
            "| Metric | Validation (Winner) | Holdout Test (Winner) |",
            "|---|---:|---:|",
            f"| PR-AUC | {winner['val_metrics']['pr_auc']:.4f} | {test_metrics['pr_auc']:.4f} |",
            f"| ROC-AUC | {winner['val_metrics']['roc_auc']:.4f} | {test_metrics['roc_auc']:.4f} |",
            f"| Recall @ 1% FPR | {winner['val_metrics']['recall_at_1pct_fpr']:.4f} | {test_metrics['recall_at_1pct_fpr']:.4f} |",
            f"| Brier Score | {winner['val_metrics']['brier_score']:.6f} | {test_metrics['brier_score']:.6f} |",
            f"| ECE | {winner['val_metrics']['ece']:.6f} | {test_metrics['ece']:.6f} |",
            "",
            "### Holdout Test Decision Routing & Confusion Breakdown",
            "",
            f"- **BLOCK (`>= {thresh['tau_block']:.6f}`):** TP = `{test_routing['tp_block']}`, FP = `{test_routing['fp_block']}` "
            f"(Block Recall = `{test_routing['block_recall']:.2%}`, Block FPR = `{test_routing['block_fpr']:.4%}`)",
            f"- **CHALLENGE_2FA (`[{thresh['tau_challenge']:.6f}, {thresh['tau_block']:.6f})`):** "
            f"TP = `{test_routing['tp_challenge']}`, FP = `{test_routing['fp_challenge']}` "
            f"(Combined Flagged Recall = `{test_routing['flagged_recall']:.2%}`, Flagged FPR = `{test_routing['flagged_fpr']:.4%}`)",
            f"- **APPROVE (`< {thresh['tau_challenge']:.6f}`):** TN = `{test_routing['tn_approve']}`, FN = `{test_routing['fn_approve']}`",
            f"- **Expected Financial Loss (Test):** `${test_routing['expected_financial_loss']:,.2f}`",
            "",
            "## Top Global Feature Importances",
            "",
            "| Rank | Feature | Normalized Importance |",
            "|---:|---|---:|",
        ]
    )
    for rank, item in enumerate(report["top_feature_importances"][:10], start=1):
        lines.append(f"| {rank} | `{item['feature']}` | {item['importance']:.4f} |")

    lines.append("")
    return "\n".join(lines)


def train_pipeline(
    dataset: DatasetSource = "synthetic",
    rows: int = 60_000,
    output_dir: str | Path = "artifacts",
    seed: int = 42,
    data_path: str | Path | None = None,
    identity_path: str | Path | None = None,
    fraud_loss: float = 250.0,
    false_block_cost: float = 15.0,
    challenge_cost: float = 2.0,
    max_block_fpr: float = 0.01,
    max_challenge_fpr: float = 0.05,
) -> dict[str, Any]:
    """Execute end-to-end leakage-free chronological training, calibration, and persistence."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingest chronologically ordered dataset
    logger.info("Loading dataset=%s rows=%d seed=%d", dataset, rows, seed)
    df = load_dataset(
        source=dataset,
        data_path=data_path,
        identity_path=identity_path,
        n_transactions=rows,
        seed=seed,
    )

    # 2. Strict chronological 70/15/15 split BEFORE fitting any statistics or priors
    train_df, val_df, test_df = chronological_split(df, train_frac=0.70, val_frac=0.15)
    n_train = len(train_df)
    n_val = len(val_df)

    # Prior spend estimated strictly on Train split
    train_prior_amount = float(train_df["amount"].median())
    feature_spec = FeatureSpec(
        prior_amount=train_prior_amount,
        prior_weight=DEFAULT_PRIOR_WEIGHT,
        ratio_floor_epsilon=RATIO_FLOOR_EPSILON,
    )

    # 3. Compute strictly causal [t - delta_t, t) offline velocity features
    full_ordered = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_vel = compute_offline_features(full_ordered, spec=feature_spec)

    train_vel = full_vel.iloc[:n_train].reset_index(drop=True)
    val_vel = full_vel.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_vel = full_vel.iloc[n_train + n_val :].reset_index(drop=True)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    y_train = train_df["is_fraud"].to_numpy(dtype=np.int64)
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int64)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int64)

    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2 or len(np.unique(y_test)) < 2:
        raise RuntimeError(
            "Each chronological split (train/val/test) must contain both positive and negative classes."
        )

    # 4. Fit RobustScaler + IsolationForest strictly on Train and append `anomaly_score`
    latent_cols = _detect_latent_columns(full_ordered)
    feat_pipeline = FraudFeaturePipeline(
        feature_spec=feature_spec,
        latent_columns=latent_cols,
        n_estimators=200,
        random_state=seed,
    )
    X_train = feat_pipeline.fit_transform(train_df, train_vel)
    X_val = feat_pipeline.transform(val_df, val_vel)
    X_test = feat_pipeline.transform(test_df, test_vel)

    n_neg_train = int(np.sum(y_train == 0))
    n_pos_train = max(1, int(np.sum(y_train == 1)))
    scale_pos_weight = float(n_neg_train / n_pos_train)

    # 5. Train candidate classifiers on (X_train + anomaly_score)
    benchmark_rows: list[dict[str, Any]] = []

    # Candidate 1: Class-weighted Logistic Regression (baseline)
    logreg = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.1,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    logreg.fit(X_train, y_train)
    logreg_val_prob = logreg.predict_proba(X_val)[:, 1]
    benchmark_rows.append(
        {
            "candidate": "logistic_regression",
            "stage": "raw",
            **compute_classification_metrics(y_val, logreg_val_prob, max_fpr=max_block_fpr),
        }
    )

    # Candidate 2: LightGBM
    lgbm = LGBMClassifier(
        n_estimators=400,
        num_leaves=31,
        min_child_samples=50,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        is_unbalance=True,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_train, y_train)
    lgbm_val_raw = lgbm.predict_proba(X_val)[:, 1]
    benchmark_rows.append(
        {
            "candidate": "lightgbm",
            "stage": "raw",
            **compute_classification_metrics(y_val, lgbm_val_raw, max_fpr=max_block_fpr),
        }
    )

    # Candidate 3: XGBoost
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_val_raw = xgb.predict_proba(X_val)[:, 1]
    benchmark_rows.append(
        {
            "candidate": "xgboost",
            "stage": "raw",
            **compute_classification_metrics(y_val, xgb_val_raw, max_fpr=max_block_fpr),
        }
    )

    # 6. Calibrate tree models strictly on held-out Validation split (Sigmoid vs. Isotonic)
    calibrated_candidates: list[tuple[CalibratedFraudModel, dict[str, float], np.ndarray]] = []
    for name, est in (("lightgbm", lgbm), ("xgboost", xgb)):
        # Single-thread inference after training for low single-row serving latency
        if hasattr(est, "set_params"):
            est.set_params(n_jobs=1)

        for method in ("sigmoid", "isotonic"):
            cal_method: CalibrationMethod = method
            cal_model = fit_prefit_calibrator(
                base_estimator=est,
                X_val=X_val,
                y_val=y_val,
                method=cal_method,
                model_name=name,
            )
            p_val_cal = cal_model.predict_proba(X_val)
            m_val = compute_classification_metrics(y_val, p_val_cal, max_fpr=max_block_fpr)
            benchmark_rows.append(
                {
                    "candidate": f"{name}_{cal_method}",
                    "stage": f"calibrated ({cal_method})",
                    **m_val,
                }
            )
            calibrated_candidates.append((cal_model, m_val, p_val_cal))

    # 7. Select winning calibrated tree model: highest Val PR-AUC, tie-breaker lowest Val Brier
    winner_model, winner_val_metrics, winner_val_probs = max(
        calibrated_candidates,
        key=lambda item: (item[1]["pr_auc"], -item[1]["brier_score"]),
    )
    model_version = f"{winner_model.model_name}-iforest-{winner_model.method}-v1.0.0"

    # 8. Optimize APPROVE / CHALLENGE_2FA / BLOCK thresholds strictly on Validation split
    thresholds: ThresholdConfig = optimize_decision_thresholds(
        y_val=y_val,
        p_val=winner_val_probs,
        fraud_loss=fraud_loss,
        false_block_cost=false_block_cost,
        challenge_cost=challenge_cost,
        max_block_fpr=max_block_fpr,
        max_challenge_fpr=max_challenge_fpr,
        model_version=model_version,
    )
    val_routing = evaluate_threshold_routing(y_val, winner_val_probs, thresholds)

    # 9. Single untouched evaluation on Holdout Test split
    winner_test_probs = winner_model.predict_proba(X_test)
    test_metrics = compute_classification_metrics(y_test, winner_test_probs, max_fpr=max_block_fpr)
    test_routing = evaluate_threshold_routing(y_test, winner_test_probs, thresholds)

    # 10. Persist model bundle, thresholds, reference baseline Parquet, and evaluation reports
    generated_at = datetime.now(UTC).isoformat()
    top_importances = _extract_feature_importances(
        winner_model.base_estimator, feat_pipeline.feature_names
    )

    model_bundle: dict[str, Any] = {
        "model_version": model_version,
        "winner_name": winner_model.model_name,
        "calibration_method": winner_model.method,
        "feature_names": list(feat_pipeline.feature_names),
        "base_feature_names": list(feat_pipeline.base_feature_names),
        "feature_spec": feature_spec.to_dict(),
        "preprocessor": feat_pipeline,
        "anomaly_scaler": feat_pipeline.anomaly_scaler,
        "isolation_forest": feat_pipeline.isolation_forest,
        "base_booster": winner_model.base_estimator,
        "calibrator": winner_model.calibrator,
        "calibrated_model": winner_model,
        "metadata": {
            "generated_at_utc": generated_at,
            "dataset": dataset,
            "total_rows": int(len(full_ordered)),
            "seed": int(seed),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "val_pr_auc": winner_val_metrics["pr_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
        },
    }
    joblib.dump(model_bundle, out_dir / "model_bundle.joblib", compress=3)

    with (out_dir / "thresholds.json").open("w", encoding="utf-8") as fp:
        json.dump(thresholds.to_dict(), fp, indent=2)

    # Reference baseline Parquet for Evidently AI drift monitoring (Validation distribution)
    ref_df = pd.DataFrame(X_val, columns=feat_pipeline.feature_names)
    ref_df["event_timestamp"] = val_df["event_timestamp"].to_numpy(dtype=np.float64)
    ref_df["risk_score"] = winner_val_probs.astype(np.float64)
    ref_df["decision"] = route_decisions_batch(
        winner_val_probs, thresholds.tau_challenge, thresholds.tau_block
    )
    assert ANOMALY_FEATURE_NAME in ref_df.columns
    ref_df.to_parquet(out_dir / "reference_baseline.parquet", index=False)

    report: dict[str, Any] = {
        "generated_at_utc": generated_at,
        "dataset": dataset,
        "seed": int(seed),
        "total_rows": int(len(full_ordered)),
        "overall_fraud_rate": round(float(full_ordered["is_fraud"].mean()), 6),
        "feature_spec": feature_spec.to_dict(),
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "frauds": int(y_train.sum()),
                "fraud_rate": round(float(y_train.mean()), 6),
                "min_timestamp": float(train_df["event_timestamp"].min()),
                "max_timestamp": float(train_df["event_timestamp"].max()),
            },
            "val": {
                "rows": int(len(val_df)),
                "frauds": int(y_val.sum()),
                "fraud_rate": round(float(y_val.mean()), 6),
                "min_timestamp": float(val_df["event_timestamp"].min()),
                "max_timestamp": float(val_df["event_timestamp"].max()),
            },
            "test": {
                "rows": int(len(test_df)),
                "frauds": int(y_test.sum()),
                "fraud_rate": round(float(y_test.mean()), 6),
                "min_timestamp": float(test_df["event_timestamp"].min()),
                "max_timestamp": float(test_df["event_timestamp"].max()),
            },
        },
        "validation_benchmark": benchmark_rows,
        "winner": {
            "name": winner_model.model_name,
            "calibration_method": winner_model.method,
            "model_version": model_version,
            "val_metrics": winner_val_metrics,
            "val_routing": val_routing,
        },
        "thresholds": thresholds.to_dict(),
        "test_metrics": test_metrics,
        "test_routing": test_routing,
        "top_feature_importances": top_importances,
    }

    with (out_dir / "evaluation_report.json").open("w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    md_text = _render_markdown_report(report)
    (out_dir / "evaluation_report.md").write_text(md_text, encoding="utf-8")

    logger.info(
        "Training complete | winner=%s (%s) | Test PR-AUC=%.4f | Recall@1%%FPR=%.4f | Brier=%.6f | ECE=%.6f",
        winner_model.model_name,
        winner_model.method,
        test_metrics["pr_auc"],
        test_metrics["recall_at_1pct_fpr"],
        test_metrics["brier_score"],
        test_metrics["ece"],
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chronological fraud detection training, calibration, and benchmarking pipeline."
    )
    parser.add_argument(
        "--dataset",
        choices=("synthetic", "ulb", "ieee_cis"),
        default="synthetic",
        help="Dataset source to ingest (default: synthetic).",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to CSV file when --dataset is 'ulb' or 'ieee_cis'.",
    )
    parser.add_argument(
        "--identity-path",
        type=str,
        default=None,
        help="Optional path to IEEE-CIS identity CSV.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=60_000,
        help="Number of synthetic transactions to generate (default: 60000).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory for persisted model bundle, thresholds, baseline, and reports.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument("--fraud-loss", type=float, default=250.0)
    parser.add_argument("--false-block-cost", type=float, default=15.0)
    parser.add_argument("--challenge-cost", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    report = train_pipeline(
        dataset=args.dataset,
        rows=args.rows,
        output_dir=args.output_dir,
        seed=args.seed,
        data_path=args.data_path,
        identity_path=args.identity_path,
        fraud_loss=args.fraud_loss,
        false_block_cost=args.false_block_cost,
        challenge_cost=args.challenge_cost,
    )
    print(json.dumps(
        {
            "model_version": report["winner"]["model_version"],
            "val_metrics": report["winner"]["val_metrics"],
            "test_metrics": report["test_metrics"],
            "thresholds": {
                "tau_challenge": report["thresholds"]["tau_challenge"],
                "tau_block": report["thresholds"]["tau_block"],
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
