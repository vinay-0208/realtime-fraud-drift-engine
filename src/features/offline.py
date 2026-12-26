"""Strictly causal offline point-in-time behavioral feature engine.

Computes exact `[t - delta_t, t)` velocity aggregations using vectorized binary search
(`np.searchsorted`) over chronologically sorted per-entity, per-merchant, and per-device
event arrays. Strictly excludes the current event, same-timestamp ties, and all future
events, guaranteeing exact numerical parity with `src/features/online.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.spec import (
    COLD_START_RATIO,
    COLD_START_TIME_SINCE_LAST_TX_SEC,
    VELOCITY_FEATURE_NAMES,
    WINDOW_1H_SEC,
    WINDOW_10M_SEC,
    WINDOW_24H_SEC,
    WINDOW_30D_SEC,
    FeatureSpec,
)


def _compute_group_count_1h(
    timestamps: np.ndarray,
    group_keys: np.ndarray,
) -> np.ndarray:
    """Compute strictly causal `[t - 3600s, t)` counts per auxiliary key (merchant/device)."""
    n = len(timestamps)
    counts = np.zeros(n, dtype=np.float64)
    if n == 0:
        return counts

    # Sort stably by (group_key, timestamp) using indices so we avoid dataframe overhead
    order = np.lexsort((timestamps, group_keys))
    sorted_keys = group_keys[order]
    sorted_ts = timestamps[order]

    # Identify group boundaries
    change_points = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points, [n]))

    for start, end in zip(starts, ends, strict=True):
        ts_slice = sorted_ts[start:end]
        # side='left' excludes ts == t (strictly < t) and includes ts == t - 1h (>= t - 1h)
        right = np.searchsorted(ts_slice, ts_slice, side="left")
        left = np.searchsorted(ts_slice, ts_slice - WINDOW_1H_SEC, side="left")
        counts[order[start:end]] = (right - left).astype(np.float64)

    return counts


def compute_offline_velocity_features(
    df: pd.DataFrame,
    spec: FeatureSpec | None = None,
    deduplicate_tx_id: bool = True,
) -> pd.DataFrame:
    """Compute strictly causal point-in-time velocity features for a transaction DataFrame.

    Parameters
    ----------
    df:
        Input DataFrame containing at least `transaction_id`, `entity_id`,
        `event_timestamp`, `amount`, `merchant_id`, and `device_id`. May be unsorted;
        the output aligns 1:1 with `df.index`.
    spec:
        FeatureSpec governing Bayesian prior smoothing and ratio floor epsilon.
    deduplicate_tx_id:
        When True (default), duplicate `transaction_id` rows inherit the first
        occurrence's velocity vector without inflating history for subsequent events,
        matching the online 60s idempotency guardrail.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns `VELOCITY_FEATURE_NAMES` aligned to `df.index`.
    """
    required = {
        "transaction_id",
        "entity_id",
        "event_timestamp",
        "amount",
        "merchant_id",
        "device_id",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for offline features: {sorted(missing)}")

    if df.empty:
        return pd.DataFrame(columns=list(VELOCITY_FEATURE_NAMES), index=df.index, dtype="float64")

    active_spec = spec or FeatureSpec()
    prior_amt = float(active_spec.prior_amount)
    prior_w = float(active_spec.prior_weight)
    ratio_eps = float(active_spec.ratio_floor_epsilon)

    # Work on a chronologically sorted view while tracking original index positions.
    work = df[
        ["transaction_id", "entity_id", "event_timestamp", "amount", "merchant_id", "device_id"]
    ].copy()
    work["_orig_pos"] = np.arange(len(work), dtype=np.int64)
    work["event_timestamp"] = work["event_timestamp"].astype("float64")
    work["amount"] = work["amount"].astype("float64")
    if not np.isfinite(work["event_timestamp"].to_numpy()).all():
        raise ValueError("Offline velocity computation requires finite event_timestamp values.")
    if not np.isfinite(work["amount"].to_numpy()).all():
        raise ValueError("Offline velocity computation requires finite amount values.")

    work = work.sort_values(
        by=["event_timestamp", "_orig_pos"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    # Handle duplicate transaction_id rows without double-counting into velocity windows.
    dup_mask = (
        work["transaction_id"].duplicated(keep="first").to_numpy()
        if deduplicate_tx_id
        else np.zeros(len(work), dtype=bool)
    )
    unique_work = work.loc[~dup_mask].reset_index(drop=True)

    n_u = len(unique_work)
    ts_all = unique_work["event_timestamp"].to_numpy(dtype=np.float64)
    amt_all = unique_work["amount"].to_numpy(dtype=np.float64)
    ent_all = unique_work["entity_id"].astype(str).to_numpy()
    merch_all = unique_work["merchant_id"].astype(str).to_numpy()
    dev_all = unique_work["device_id"].astype(str).to_numpy()

    tx_count_10m = np.zeros(n_u, dtype=np.float64)
    tx_count_1h = np.zeros(n_u, dtype=np.float64)
    tx_amount_sum_1h = np.zeros(n_u, dtype=np.float64)
    tx_amount_avg_24h = np.full(n_u, prior_amt, dtype=np.float64)
    tx_count_30d = np.zeros(n_u, dtype=np.float64)
    tx_amount_avg_30d = np.full(n_u, prior_amt, dtype=np.float64)
    ratio_to_30d_user_avg = np.full(n_u, COLD_START_RATIO, dtype=np.float64)
    time_since_last_tx_sec = np.full(n_u, COLD_START_TIME_SINCE_LAST_TX_SEC, dtype=np.float64)
    is_cold_start = np.ones(n_u, dtype=np.float64)

    # Group by entity_id with chronological order preserved inside each group
    order = np.lexsort((ts_all, ent_all))
    sorted_ent = ent_all[order]
    sorted_ts = ts_all[order]
    sorted_amt = amt_all[order]

    change_points = np.flatnonzero(sorted_ent[1:] != sorted_ent[:-1]) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points, [n_u]))

    for start, end in zip(starts, ends, strict=True):
        idx = order[start:end]
        ts_g = sorted_ts[start:end]
        amt_g = sorted_amt[start:end]
        prefix_amt = np.concatenate(([0.0], np.cumsum(amt_g, dtype=np.float64)))

        # Strictly causal right index: all j < right satisfy ts_g[j] < ts_g[i]
        right = np.searchsorted(ts_g, ts_g, side="left")
        left_10m = np.searchsorted(ts_g, ts_g - WINDOW_10M_SEC, side="left")
        left_1h = np.searchsorted(ts_g, ts_g - WINDOW_1H_SEC, side="left")
        left_24h = np.searchsorted(ts_g, ts_g - WINDOW_24H_SEC, side="left")
        left_30d = np.searchsorted(ts_g, ts_g - WINDOW_30D_SEC, side="left")

        c_10m = right - left_10m
        c_1h = right - left_1h
        s_1h = prefix_amt[right] - prefix_amt[left_1h]

        c_24h = right - left_24h
        s_24h = prefix_amt[right] - prefix_amt[left_24h]

        c_30d = right - left_30d
        s_30d = prefix_amt[right] - prefix_amt[left_30d]

        # Bayesian-smoothed means with exact cold-start prior fallback
        has_24h = c_24h > 0
        avg_24h = np.full(len(ts_g), prior_amt, dtype=np.float64)
        if np.any(has_24h):
            denom_24h = c_24h[has_24h].astype(np.float64) + prior_w
            avg_24h[has_24h] = np.where(
                denom_24h > 0.0,
                (s_24h[has_24h] + prior_w * prior_amt) / denom_24h,
                s_24h[has_24h] / c_24h[has_24h].astype(np.float64),
            )

        has_30d = c_30d > 0
        avg_30d = np.full(len(ts_g), prior_amt, dtype=np.float64)
        ratio_30d = np.full(len(ts_g), COLD_START_RATIO, dtype=np.float64)
        since_last = np.full(len(ts_g), COLD_START_TIME_SINCE_LAST_TX_SEC, dtype=np.float64)
        cold = np.ones(len(ts_g), dtype=np.float64)

        if np.any(has_30d):
            denom_30d = c_30d[has_30d].astype(np.float64) + prior_w
            avg_30d[has_30d] = np.where(
                denom_30d > 0.0,
                (s_30d[has_30d] + prior_w * prior_amt) / denom_30d,
                s_30d[has_30d] / c_30d[has_30d].astype(np.float64),
            )
            ratio_30d[has_30d] = amt_g[has_30d] / np.maximum(avg_30d[has_30d], ratio_eps)
            last_ts = ts_g[right[has_30d] - 1]
            since_last[has_30d] = np.clip(ts_g[has_30d] - last_ts, 0.0, WINDOW_30D_SEC)
            cold[has_30d] = 0.0

        tx_count_10m[idx] = c_10m.astype(np.float64)
        tx_count_1h[idx] = c_1h.astype(np.float64)
        tx_amount_sum_1h[idx] = s_1h
        tx_amount_avg_24h[idx] = avg_24h
        tx_count_30d[idx] = c_30d.astype(np.float64)
        tx_amount_avg_30d[idx] = avg_30d
        ratio_to_30d_user_avg[idx] = ratio_30d
        time_since_last_tx_sec[idx] = since_last
        is_cold_start[idx] = cold

    merchant_tx_count_1h = _compute_group_count_1h(ts_all, merch_all)
    device_tx_count_1h = _compute_group_count_1h(ts_all, dev_all)

    unique_feats = pd.DataFrame(
        {
            "transaction_id": unique_work["transaction_id"].to_numpy(),
            "tx_count_10m": tx_count_10m,
            "tx_count_1h": tx_count_1h,
            "tx_amount_sum_1h": tx_amount_sum_1h,
            "tx_amount_avg_24h": tx_amount_avg_24h,
            "tx_count_30d": tx_count_30d,
            "tx_amount_avg_30d": tx_amount_avg_30d,
            "ratio_to_30d_user_avg": ratio_to_30d_user_avg,
            "time_since_last_tx_sec": time_since_last_tx_sec,
            "is_cold_start": is_cold_start,
            "merchant_tx_count_1h": merchant_tx_count_1h,
            "device_tx_count_1h": device_tx_count_1h,
        }
    )

    if dup_mask.any():
        merged = work[["transaction_id", "_orig_pos"]].merge(
            unique_feats,
            on="transaction_id",
            how="left",
            sort=False,
        )
    else:
        merged = unique_feats.copy()
        merged["_orig_pos"] = unique_work["_orig_pos"].to_numpy()

    merged = merged.sort_values("_orig_pos", kind="mergesort")
    out = merged[list(VELOCITY_FEATURE_NAMES)].copy()
    out.index = df.index
    return out


def attach_offline_velocity_features(
    df: pd.DataFrame,
    spec: FeatureSpec | None = None,
    deduplicate_tx_id: bool = True,
) -> pd.DataFrame:
    """Return a copy of `df` with all canonical offline velocity features attached."""
    feats = compute_offline_velocity_features(
        df=df,
        spec=spec,
        deduplicate_tx_id=deduplicate_tx_id,
    )
    out = df.copy()
    for col in VELOCITY_FEATURE_NAMES:
        out[col] = feats[col].to_numpy()
    return out


# Canonical alias expected by training pipeline callers
compute_offline_features = compute_offline_velocity_features

