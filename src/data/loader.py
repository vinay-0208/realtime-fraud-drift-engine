"""Unified dataset loader for ULB Credit Card Fraud, IEEE-CIS, and Synthetic streams."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.data.schema import DEFAULT_LATENT_COLUMNS, validate_normalized_transactions
from src.data.synthetic import DEFAULT_START_TIMESTAMP, generate_synthetic_transactions

DatasetSource = Literal["synthetic", "ulb", "ieee_cis"]


def load_ulb_creditcard(
    csv_path: str | Path,
    n_synthetic_entities: int = 2_000,
    seed: int = 42,
    reference_epoch: float = DEFAULT_START_TIMESTAMP,
) -> pd.DataFrame:
    """Normalize Kaggle/ULB Credit Card Fraud CSV (`Time`, `Amount`, `Class`, `V1`..`V28`).

    ULB has no native card/account ID; we assign deterministic synthetic partition keys
    conditioned on coarse latent buckets so point-in-time velocity windows remain realistic.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"ULB dataset file not found: {path}")

    raw = pd.read_csv(path)
    required = {"Time", "Amount", "Class"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"ULB dataset missing required columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)
    n_rows = len(raw)

    # Deterministic card/account partition key per transaction
    entity_buckets = rng.integers(0, n_synthetic_entities, size=n_rows)
    merchant_buckets = rng.integers(0, 200, size=n_rows)
    device_buckets = entity_buckets.copy()

    df = pd.DataFrame(
        {
            "transaction_id": [f"ulb_{i:07d}" for i in range(n_rows)],
            "entity_id": [f"ulb_card_{b:05d}" for b in entity_buckets],
            "event_timestamp": reference_epoch + raw["Time"].astype("float64"),
            "amount": raw["Amount"].astype("float64").clip(lower=0.0),
            "currency": "EUR",
            "merchant_id": [f"ulb_merch_{m:04d}" for m in merchant_buckets],
            "merchant_category": "card_payment",
            "device_id": [f"ulb_dev_{d:05d}" for d in device_buckets],
            "device_type": "card_present",
            "is_fraud": raw["Class"].astype("int8"),
        }
    )

    for i in range(1, 29):
        col = f"V{i}"
        if col in raw.columns:
            df[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0.0).astype("float64")

    return validate_normalized_transactions(df)


def load_ieee_cis(
    transaction_csv_path: str | Path,
    identity_csv_path: str | Path | None = None,
    reference_epoch: float = DEFAULT_START_TIMESTAMP,
) -> pd.DataFrame:
    """Normalize IEEE-CIS Fraud Detection CSVs into the canonical time-ordered schema.

    Constructs the composite entity key `card1 + addr1 + P_emaildomain` as specified in
    Section 3.1 of the implementation blueprint.
    """
    tx_path = Path(transaction_csv_path)
    if not tx_path.exists():
        raise FileNotFoundError(f"IEEE-CIS transaction file not found: {tx_path}")

    raw = pd.read_csv(tx_path)
    required = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"IEEE-CIS dataset missing required columns: {sorted(missing)}")

    if identity_csv_path is not None:
        id_path = Path(identity_csv_path)
        if not id_path.exists():
            raise FileNotFoundError(f"IEEE-CIS identity file not found: {id_path}")
        ident = pd.read_csv(id_path)
        raw = raw.merge(ident, on="TransactionID", how="left")

    card1 = raw.get("card1", pd.Series("na", index=raw.index)).fillna("na").astype(str)
    addr1 = raw.get("addr1", pd.Series("na", index=raw.index)).fillna("na").astype(str)
    email = raw.get("P_emaildomain", pd.Series("na", index=raw.index)).fillna("na").astype(str)
    entity_key = "card_" + card1 + "_addr_" + addr1 + "_" + email

    product_cd = (
        raw.get("ProductCD", pd.Series("general", index=raw.index)).fillna("general").astype(str)
    )
    device_type = (
        raw.get("DeviceType", pd.Series("unknown", index=raw.index)).fillna("unknown").astype(str)
    )
    device_info = (
        raw.get("DeviceInfo", pd.Series("unknown_device", index=raw.index))
        .fillna("unknown_device")
        .astype(str)
    )

    df = pd.DataFrame(
        {
            "transaction_id": "ieee_" + raw["TransactionID"].astype(str),
            "entity_id": entity_key,
            "event_timestamp": reference_epoch + raw["TransactionDT"].astype("float64"),
            "amount": raw["TransactionAmt"].astype("float64").clip(lower=0.0),
            "currency": "USD",
            "merchant_id": "prod_" + product_cd + "_" + addr1,
            "merchant_category": product_cd,
            "device_id": device_info,
            "device_type": device_type,
            "is_fraud": raw["isFraud"].astype("int8"),
        }
    )

    # Map top numeric covariates into V1..V14 if present so downstream model pipeline stays unified
    ieee_numeric_candidates = [
        "C1",
        "C2",
        "C5",
        "C6",
        "C13",
        "C14",
        "D1",
        "D2",
        "D4",
        "D10",
        "D15",
        "dist1",
        "card2",
        "card5",
    ]
    for target_col, src_col in zip(DEFAULT_LATENT_COLUMNS, ieee_numeric_candidates, strict=False):
        if src_col in raw.columns:
            df[target_col] = pd.to_numeric(raw[src_col], errors="coerce").fillna(0.0).astype("float64")
        else:
            df[target_col] = 0.0

    return validate_normalized_transactions(df)


def load_dataset(
    source: DatasetSource = "synthetic",
    data_path: str | Path | None = None,
    identity_path: str | Path | None = None,
    n_transactions: int = 60_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Dispatch dataset ingestion across synthetic, ULB, or IEEE-CIS sources."""
    if source == "synthetic":
        return generate_synthetic_transactions(n_transactions=n_transactions, seed=seed)
    if source == "ulb":
        if data_path is None:
            raise ValueError("data_path is required when source='ulb'.")
        return load_ulb_creditcard(data_path, seed=seed)
    if source == "ieee_cis":
        if data_path is None:
            raise ValueError("data_path is required when source='ieee_cis'.")
        return load_ieee_cis(data_path, identity_csv_path=identity_path)
    raise ValueError(f"Unsupported dataset source: {source}")
