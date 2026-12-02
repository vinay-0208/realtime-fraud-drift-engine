"""Deterministic, realistic time-ordered synthetic fraud transaction generator.

Produces < 0.2% fraud rate with realistic per-entity spend baselines, burst velocity
attacks, amount-spike account takeovers, shared-device rings, and zero-day multivariate
anomalies so the entire training, calibration, serving, and drift stack runs end-to-end
out of the box without manual dataset downloads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import (
    DEFAULT_LATENT_COLUMNS,
    DEVICE_TYPES,
    MERCHANT_CATEGORIES,
    validate_normalized_transactions,
)

# Reference epoch: 2025-01-01T00:00:00Z
DEFAULT_START_TIMESTAMP: float = 1_735_689_600.0


def generate_synthetic_transactions(
    n_transactions: int = 60_000,
    n_entities: int = 2_000,
    n_merchants: int = 250,
    span_days: float = 45.0,
    target_fraud_rate: float = 0.00175,
    seed: int = 42,
    start_timestamp: float = DEFAULT_START_TIMESTAMP,
) -> pd.DataFrame:
    """Generate a deterministic, chronologically ordered transaction dataset.

    Parameters
    ----------
    n_transactions:
        Total number of transactions (legitimate + fraudulent).
    n_entities:
        Number of distinct card/account entities with individual behavioral baselines.
    n_merchants:
        Number of merchants across normal and high-risk categories.
    span_days:
        Total timeline duration in days (default 45d allows 30d windows to warm up).
    target_fraud_rate:
        Target positive fraud proportion (default 0.00175 < 0.2% per specification).
    seed:
        Deterministic RNG seed.
    start_timestamp:
        Unix epoch seconds for the start of the timeline.
    """
    if n_transactions < 100:
        raise ValueError("n_transactions must be at least 100.")
    if not (0.0 < target_fraud_rate < 0.5):
        raise ValueError("target_fraud_rate must be in (0, 0.5).")

    rng = np.random.default_rng(seed)
    span_seconds = span_days * 86_400.0
    n_latent = len(DEFAULT_LATENT_COLUMNS)

    # 1. Entity behavioral profiles
    entity_ids = np.array([f"card_{i:05d}" for i in range(n_entities)])
    entity_log_mean = rng.normal(loc=3.75, scale=0.65, size=n_entities)  # ~$42 median, wide spread
    entity_log_std = rng.uniform(0.22, 0.45, size=n_entities)
    entity_primary_device = np.array([f"dev_{i:05d}" for i in range(n_entities)])
    entity_device_type = rng.choice(DEVICE_TYPES, size=n_entities, p=[0.35, 0.30, 0.20, 0.10, 0.05])
    # Activity weights (Zipf-like heterogeneity across active vs occasional users)
    entity_activity = rng.lognormal(mean=0.0, sigma=0.65, size=n_entities)
    entity_probs = entity_activity / entity_activity.sum()

    # 2. Merchant catalog
    merchant_ids = np.array([f"merch_{i:04d}" for i in range(n_merchants)])
    normal_cat_probs = np.array([0.22, 0.20, 0.12, 0.12, 0.14, 0.08, 0.06, 0.03, 0.02, 0.01])
    merchant_cats = rng.choice(MERCHANT_CATEGORIES, size=n_merchants, p=normal_cat_probs)
    high_risk_mask = np.isin(
        merchant_cats, ["electronics_online", "luxury_retail", "crypto_exchange", "wire_transfer"]
    )
    high_risk_merchant_idx = np.flatnonzero(high_risk_mask)
    if len(high_risk_merchant_idx) == 0:
        high_risk_merchant_idx = np.arange(min(10, n_merchants))

    # 3. Reserve fraud budget across realistic attack archetypes
    n_fraud_target = max(8, int(round(n_transactions * target_fraud_rate)))
    n_legit = n_transactions - n_fraud_target

    # --- Legitimate transactions ---
    legit_entity_idx = rng.choice(n_entities, size=n_legit, p=entity_probs)
    # Diurnal-ish arrival times spread smoothly across timeline
    legit_offsets = rng.uniform(0.0, span_seconds, size=n_legit)
    legit_ts = start_timestamp + legit_offsets

    # Mild temporal spend inflation (~4% over 45 days) to reflect realistic drift
    time_progress = legit_offsets / max(span_seconds, 1.0)
    legit_log_amt = (
        entity_log_mean[legit_entity_idx]
        + 0.04 * time_progress
        + rng.normal(0.0, entity_log_std[legit_entity_idx])
    )
    legit_amounts = np.round(np.clip(np.exp(legit_log_amt), 1.50, 4500.0), 2)

    legit_merchant_idx = rng.integers(0, n_merchants, size=n_legit)
    legit_devices = entity_primary_device[legit_entity_idx].copy()
    # 4% legitimate users occasionally use a secondary device
    alt_dev_mask = rng.random(n_legit) < 0.04
    legit_devices[alt_dev_mask] = np.array(
        [f"dev_alt_{idx:05d}" for idx in legit_entity_idx[alt_dev_mask]]
    )
    legit_device_types = entity_device_type[legit_entity_idx]

    # Correlated normal PCA-like latent covariates V1..V14
    legit_latent = rng.normal(loc=0.0, scale=1.0, size=(n_legit, n_latent))
    # Weak correlation between amount z-score and V1, V2
    amt_z = (legit_log_amt - entity_log_mean[legit_entity_idx]) / np.maximum(
        entity_log_std[legit_entity_idx], 0.1
    )
    legit_latent[:, 0] += 0.25 * amt_z
    legit_latent[:, 1] -= 0.15 * amt_z

    legit_df = pd.DataFrame(
        {
            "transaction_id": [f"txn_legit_{i:07d}" for i in range(n_legit)],
            "entity_id": entity_ids[legit_entity_idx],
            "event_timestamp": legit_ts,
            "amount": legit_amounts,
            "currency": "USD",
            "merchant_id": merchant_ids[legit_merchant_idx],
            "merchant_category": merchant_cats[legit_merchant_idx],
            "device_id": legit_devices,
            "device_type": legit_device_types,
            "is_fraud": np.zeros(n_legit, dtype=np.int8),
        }
    )
    for col_idx, col_name in enumerate(DEFAULT_LATENT_COLUMNS):
        legit_df[col_name] = np.round(legit_latent[:, col_idx], 5)

    # --- Fraudulent transactions (4 realistic adversarial archetypes) ---
    fraud_rows: list[dict[str, object]] = []
    fraud_counter = 0

    # Distribute fraud episodes across the entire timeline (ensuring Train, Calib, Test all have fraud)
    # Use stratified time segments so chronological 70/15/15 splits have balanced fraud prevalence.
    n_burst_events = int(round(n_fraud_target * 0.35))
    n_ato_events = int(round(n_fraud_target * 0.35))
    n_ring_events = int(round(n_fraud_target * 0.15))
    n_zeroday_events = max(1, n_fraud_target - n_burst_events - n_ato_events - n_ring_events)

    def _sample_episode_time(idx: int, total: int) -> float:
        # Stratified across [3%..99%] of timeline so early history exists and all 3 splits get attacks
        low = 0.03 + 0.96 * (idx / max(total, 1))
        high = 0.03 + 0.96 * ((idx + 1) / max(total, 1))
        frac = rng.uniform(low, min(high, 0.995))
        return start_timestamp + frac * span_seconds

    # Archetype A: Burst velocity card-testing (clusters of 3-4 rapid txns within 6 minutes)
    remaining_burst = n_burst_events
    burst_episode = 0
    total_burst_episodes = max(1, (n_burst_events + 2) // 3)
    while remaining_burst > 0:
        cluster_size = min(remaining_burst, int(rng.integers(3, 5)))
        e_idx = int(rng.integers(0, n_entities))
        base_t = _sample_episode_time(burst_episode, total_burst_episodes)
        m_idx = int(rng.choice(high_risk_merchant_idx))
        fraud_dev = f"dev_fraud_burst_{burst_episode:04d}"
        base_user_amt = float(np.exp(entity_log_mean[e_idx]))

        for step in range(cluster_size):
            t_ev = base_t + step * float(rng.uniform(25.0, 95.0))
            # Escalating spend after initial probe
            multiplier = 0.6 if step == 0 else float(rng.uniform(3.5, 9.0))
            amt = round(float(np.clip(base_user_amt * multiplier, 25.0, 6500.0)), 2)
            latent = rng.normal(0.0, 1.0, size=n_latent)
            latent[0] += rng.uniform(2.0, 3.8)
            latent[2] -= rng.uniform(1.8, 3.4)
            latent[3] += rng.uniform(1.2, 2.8)
            row: dict[str, object] = {
                "transaction_id": f"txn_fraud_{fraud_counter:07d}",
                "entity_id": str(entity_ids[e_idx]),
                "event_timestamp": t_ev,
                "amount": amt,
                "currency": "USD",
                "merchant_id": str(merchant_ids[m_idx]),
                "merchant_category": str(merchant_cats[m_idx]),
                "device_id": fraud_dev,
                "device_type": "web_desktop",
                "is_fraud": 1,
            }
            for col_idx, col_name in enumerate(DEFAULT_LATENT_COLUMNS):
                row[col_name] = round(float(latent[col_idx]), 5)
            fraud_rows.append(row)
            fraud_counter += 1

        remaining_burst -= cluster_size
        burst_episode += 1

    # Archetype B: Amount-spike Account Takeover (6x-18x user 30d average, high-risk merchant)
    for i in range(n_ato_events):
        e_idx = int(rng.integers(0, n_entities))
        t_ev = _sample_episode_time(i, max(n_ato_events, 1))
        m_idx = int(rng.choice(high_risk_merchant_idx))
        base_user_amt = float(np.exp(entity_log_mean[e_idx]))
        amt = round(float(np.clip(base_user_amt * rng.uniform(6.5, 18.0), 180.0, 9500.0)), 2)
        latent = rng.normal(0.0, 1.0, size=n_latent)
        latent[0] += rng.uniform(2.5, 4.5)
        latent[1] -= rng.uniform(2.0, 3.8)
        latent[4] += rng.uniform(1.5, 3.2)
        row = {
            "transaction_id": f"txn_fraud_{fraud_counter:07d}",
            "entity_id": str(entity_ids[e_idx]),
            "event_timestamp": t_ev,
            "amount": amt,
            "currency": "USD",
            "merchant_id": str(merchant_ids[m_idx]),
            "merchant_category": str(merchant_cats[m_idx]),
            "device_id": f"dev_ato_{i:04d}",
            "device_type": str(rng.choice(["web_desktop", "mobile_android"])),
            "is_fraud": 1,
        }
        for col_idx, col_name in enumerate(DEFAULT_LATENT_COLUMNS):
            row[col_name] = round(float(latent[col_idx]), 5)
        fraud_rows.append(row)
        fraud_counter += 1

    # Archetype C: Shared-device fraud ring (multiple victims hit from same compromised device < 30m)
    remaining_ring = n_ring_events
    ring_episode = 0
    total_rings = max(1, (n_ring_events + 3) // 4)
    while remaining_ring > 0:
        ring_size = min(remaining_ring, int(rng.integers(3, 6)))
        base_t = _sample_episode_time(ring_episode, total_rings)
        ring_dev = f"dev_ring_{ring_episode:04d}"
        m_idx = int(rng.choice(high_risk_merchant_idx))
        victim_entities = rng.choice(n_entities, size=ring_size, replace=False)

        for step, e_idx in enumerate(victim_entities):
            t_ev = base_t + step * float(rng.uniform(60.0, 240.0))
            base_user_amt = float(np.exp(entity_log_mean[int(e_idx)]))
            amt = round(float(np.clip(base_user_amt * rng.uniform(4.0, 11.0), 120.0, 7000.0)), 2)
            latent = rng.normal(0.0, 1.0, size=n_latent)
            latent[2] -= rng.uniform(2.2, 4.0)
            latent[5] += rng.uniform(2.0, 3.5)
            row = {
                "transaction_id": f"txn_fraud_{fraud_counter:07d}",
                "entity_id": str(entity_ids[int(e_idx)]),
                "event_timestamp": t_ev,
                "amount": amt,
                "currency": "USD",
                "merchant_id": str(merchant_ids[m_idx]),
                "merchant_category": str(merchant_cats[m_idx]),
                "device_id": ring_dev,
                "device_type": "mobile_android",
                "is_fraud": 1,
            }
            for col_idx, col_name in enumerate(DEFAULT_LATENT_COLUMNS):
                row[col_name] = round(float(latent[col_idx]), 5)
            fraud_rows.append(row)
            fraud_counter += 1

        remaining_ring -= ring_size
        ring_episode += 1

    # Archetype D: Zero-day multivariate anomaly fraud (moderate spend, extreme latent geometry)
    for i in range(n_zeroday_events):
        e_idx = int(rng.integers(0, n_entities))
        t_ev = _sample_episode_time(i, max(n_zeroday_events, 1))
        m_idx = int(rng.integers(0, n_merchants))
        base_user_amt = float(np.exp(entity_log_mean[e_idx]))
        amt = round(float(np.clip(base_user_amt * rng.uniform(2.5, 6.0), 40.0, 3500.0)), 2)
        # Strong out-of-distribution multivariate shift caught by IsolationForest
        latent = rng.normal(0.0, 1.0, size=n_latent)
        sign_flip = rng.choice([-1.0, 1.0], size=6)
        latent[6:12] += sign_flip * rng.uniform(3.2, 5.2, size=6)
        row = {
            "transaction_id": f"txn_fraud_{fraud_counter:07d}",
            "entity_id": str(entity_ids[e_idx]),
            "event_timestamp": t_ev,
            "amount": amt,
            "currency": "USD",
            "merchant_id": str(merchant_ids[m_idx]),
            "merchant_category": str(merchant_cats[m_idx]),
            "device_id": str(entity_primary_device[e_idx]),
            "device_type": str(entity_device_type[e_idx]),
            "is_fraud": 1,
        }
        for col_idx, col_name in enumerate(DEFAULT_LATENT_COLUMNS):
            row[col_name] = round(float(latent[col_idx]), 5)
        fraud_rows.append(row)
        fraud_counter += 1

    fraud_df = pd.DataFrame(fraud_rows)
    fraud_df["is_fraud"] = fraud_df["is_fraud"].astype(np.int8)

    combined = pd.concat([legit_df, fraud_df], ignore_index=True)
    return validate_normalized_transactions(combined)
