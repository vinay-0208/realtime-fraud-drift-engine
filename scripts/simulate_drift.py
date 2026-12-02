"""Covariate shift simulator proving automated PSI > 0.25 & KS p < 0.01 drift alerting.

Injects 4x transaction amount inflation, burst 10-minute velocity surges, and elevated
risk profiles either against a live FastAPI stack (`--url`) or directly through the
loaded FraudScoringService (`--standalone`) and evaluates drift via Evidently AI.

Usage:
    # Standalone verification inside fraud-engine:py311:
    python scripts/simulate_drift.py --standalone --count 1000

    # Live docker compose stack:
    python scripts/simulate_drift.py --url http://host.docker.internal:8000/score --count 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from src.config import Settings
from src.data.synthetic import DEFAULT_START_TIMESTAMP
from src.drift.evaluator import DEFAULT_MONITORED_FEATURES, DriftEvaluationReport, evaluate_drift


def generate_drifted_transactions(
    count: int = 1_000,
    n_entities: int = 60,
    amount_multiplier: float = 4.0,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate covariate-shifted transaction payloads with 4x spend inflation & velocity bursts."""
    rng = np.random.default_rng(seed)
    base_ts = DEFAULT_START_TIMESTAMP + 4_000_000.0
    events: list[dict[str, Any]] = []

    # Concentrate events across fewer entities in a tight 45-minute window to trigger velocity surge
    for i in range(count):
        ent_idx = int(rng.integers(0, n_entities))
        # Shifted log-normal spend (~4x baseline median + heavy tail)
        base_amt = float(np.exp(rng.normal(3.85, 0.55)))
        shifted_amt = round(float(np.clip(base_amt * amount_multiplier + 80.0, 60.0, 9500.0)), 2)
        cat = str(
            rng.choice(
                ["electronics_online", "luxury_retail", "crypto_exchange", "wire_transfer", "travel"],
                p=[0.35, 0.25, 0.20, 0.10, 0.10],
            )
        )
        events.append(
            {
                "transaction_id": f"drift_sim_{i:06d}",
                "entity_id": f"card_drift_{ent_idx:04d}",
                "timestamp": base_ts + i * 2.5,  # 2.5s spacing -> ~4-6 txns/entity per 10m
                "amount": shifted_amt,
                "currency": "USD",
                "merchant_id": f"merch_drift_{ent_idx % 12:03d}",
                "merchant_category": cat,
                "device_id": f"dev_drift_{ent_idx % 20:03d}",
                "device_type": "web_desktop",
                "features": {
                    "V1": round(float(rng.normal(1.8, 1.2)), 4),
                    "V2": round(float(rng.normal(-1.4, 1.1)), 4),
                    "V3": round(float(rng.normal(-1.2, 1.0)), 4),
                    "V4": round(float(rng.normal(1.1, 1.0)), 4),
                    "V5": round(float(rng.normal(0.9, 1.0)), 4),
                },
            }
        )
    return events


def _run_standalone(
    events: list[dict[str, Any]],
    artifacts_dir: Path,
) -> tuple[DriftEvaluationReport, dict[str, int]]:
    """Score shifted stream through live FraudScoringService + fakeredis and evaluate drift."""
    import fakeredis
    from src.api.schemas import ScoreRequest
    from src.api.service import FraudScoringService
    from src.features.online import RedisFeatureStore

    settings = Settings(artifacts_dir=artifacts_dir)
    service = FraudScoringService.from_artifacts(
        settings=settings,
        feature_store=RedisFeatureStore(client=fakeredis.FakeRedis()),
        artifacts_dir=artifacts_dir,
    )

    scored_rows: list[dict[str, Any]] = []
    decision_counts: dict[str, int] = {"APPROVE": 0, "CHALLENGE_2FA": 0, "BLOCK": 0}

    for ev in events:
        req = ScoreRequest(**ev)
        resp, audit = service.score_transaction(req)
        decision_counts[resp.decision] = decision_counts.get(resp.decision, 0) + 1
        vel = audit["velocity_features"]
        scored_rows.append(
            {
                "amount": float(ev["amount"]),
                "anomaly_score": float(audit["iforest_anomaly_score"]),
                "risk_score": float(resp.risk_score),
                **{k: float(v) for k, v in vel.items()},
            }
        )

    baseline_path = artifacts_dir / "reference_baseline.parquet"
    ref_df = pd.read_parquet(baseline_path)
    cur_df = pd.DataFrame(scored_rows)

    report = evaluate_drift(
        reference_df=ref_df,
        current_df=cur_df,
        monitored_features=DEFAULT_MONITORED_FEATURES,
        psi_warning_threshold=settings.drift_psi_warning_threshold,
        psi_critical_threshold=settings.drift_psi_critical_threshold,
        model_version=service.model_version,
    )
    return report, decision_counts


def _run_live_http(
    events: list[dict[str, Any]],
    url: str,
) -> dict[str, int]:
    """Stream shifted transactions to a live FastAPI `POST /score` endpoint."""
    target_url = url.rstrip("/")
    if not target_url.endswith("/score"):
        target_url = f"{target_url}/score"
    decision_counts: dict[str, int] = {"APPROVE": 0, "CHALLENGE_2FA": 0, "BLOCK": 0}
    with httpx.Client(timeout=5.0) as client:
        for ev in events:
            resp = client.post(target_url, json=ev)
            resp.raise_for_status()
            dec = str(resp.json()["decision"])
            decision_counts[dec] = decision_counts.get(dec, 0) + 1
    return decision_counts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inject covariate drift and verify PSI > 0.25 alerts.")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Run end-to-end scoring + Evidently AI drift evaluation locally without external Postgres/Redis.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Live FastAPI POST /score URL (if omitted, defaults to --standalone mode).",
    )
    parser.add_argument("--count", type=int, default=1_000, help="Number of shifted transactions.")
    parser.add_argument("--amount-multiplier", type=float, default=4.0)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/drift_simulation_results.json",
        help="Path to persist verifiable drift simulation output JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    events = generate_drifted_transactions(
        count=args.count,
        amount_multiplier=args.amount_multiplier,
    )

    use_standalone = args.standalone or not args.url
    if use_standalone:
        report, decisions = _run_standalone(events, Path(args.artifacts_dir))
        payload = {
            "mode": "standalone",
            "injected_transactions": len(events),
            "amount_multiplier": args.amount_multiplier,
            "decisions": decisions,
            "drift_report": report.to_dict(),
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print("=== DRIFT SIMULATION SUMMARY (Evidently AI + PSI/KS) ===")
        print(f"Injected: {len(events)} shifted txns | Decisions: {decisions}")
        print(f"Dataset Drift Detected: {report.dataset_drift_detected} | Critical Alerts: {report.critical_alert_features}")
        print(f"{'Feature':<26} {'PSI':>10} {'KS p-val':>12} {'Severity':>10} {'Alert':>7}")
        print("-" * 70)
        for feat in report.features:
            print(
                f"{feat.feature_name:<26} {feat.psi_score:>10.4f} {feat.ks_pvalue:>12.6f} "
                f"{feat.severity:>10} {str(feat.alert_triggered):>7}"
            )

        if not report.critical_alert_features:
            print("ERROR: Expected at least one CRITICAL PSI > 0.25 drift alert!", file=sys.stderr)
            sys.exit(1)
    else:
        decisions = _run_live_http(events, args.url)
        print(
            json.dumps(
                {
                    "mode": f"live_http:{args.url}",
                    "injected_transactions": len(events),
                    "decisions": decisions,
                    "next_step": "Run `python -m src.drift.worker --once` or view Grafana PSI dashboard.",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
