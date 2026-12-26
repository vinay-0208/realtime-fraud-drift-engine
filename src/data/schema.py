"""Canonical transaction schema and validation helpers for offline & online ingestion."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_CORE_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "entity_id",
    "event_timestamp",
    "amount",
    "currency",
    "merchant_id",
    "merchant_category",
    "device_id",
    "device_type",
    "is_fraud",
)

DEFAULT_LATENT_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 15))

MERCHANT_CATEGORIES: tuple[str, ...] = (
    "groceries",
    "dining",
    "travel",
    "utilities",
    "retail_apparel",
    "electronics_online",
    "digital_goods",
    "luxury_retail",
    "crypto_exchange",
    "wire_transfer",
)

HIGH_RISK_MERCHANT_CATEGORIES: frozenset[str] = frozenset(
    {"electronics_online", "luxury_retail", "crypto_exchange", "wire_transfer"}
)

DEVICE_TYPES: tuple[str, ...] = (
    "mobile_ios",
    "mobile_android",
    "web_desktop",
    "pos_terminal",
    "tablet",
)


def validate_normalized_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Validate canonical transaction schema and enforce strict chronological order.

    Returns a copy sorted stably by (event_timestamp, transaction_id) with canonical dtypes.
    """
    missing = [col for col in REQUIRED_CORE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required canonical transaction columns: {missing}")

    if df.empty:
        return df.copy()

    out = df.copy()
    out["transaction_id"] = out["transaction_id"].astype(str)
    out["entity_id"] = out["entity_id"].astype(str)
    out["event_timestamp"] = pd.to_numeric(out["event_timestamp"], errors="raise").astype(
        "float64"
    )
    if not np.isfinite(out["event_timestamp"].to_numpy()).all():
        raise ValueError("Transaction event_timestamp values must be finite.")

    out["amount"] = pd.to_numeric(out["amount"], errors="raise").astype("float64")
    if not np.isfinite(out["amount"].to_numpy()).all():
        raise ValueError("Transaction amounts must be finite.")
    if (out["amount"] < 0).any():
        raise ValueError("Transaction amounts must be non-negative.")

    out["currency"] = out["currency"].fillna("USD").astype(str)
    out["merchant_id"] = out["merchant_id"].fillna("unknown_merchant").astype(str)
    out["merchant_category"] = out["merchant_category"].fillna("general").astype(str)
    out["device_id"] = out["device_id"].fillna("unknown_device").astype(str)
    out["device_type"] = out["device_type"].fillna("unknown").astype(str)
    out["is_fraud"] = pd.to_numeric(out["is_fraud"], errors="raise")
    if not out["is_fraud"].isin([0, 1]).all():
        raise ValueError("Transaction is_fraud labels must be binary (0 or 1).")
    out["is_fraud"] = out["is_fraud"].astype("int8")

    # Enforce strict chronological ordering with deterministic tie-breaking
    out = out.sort_values(
        by=["event_timestamp", "transaction_id"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return out
