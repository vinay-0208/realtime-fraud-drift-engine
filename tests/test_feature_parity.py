"""Automated offline-vs-online feature store parity & dataset pipeline tests.

Proves exact numerical equivalence (< 1e-6) between `src/features/offline.py` and
`src/features/online.py` across multi-entity streams, cold-start users, exact
half-open `[t - delta_t, t)` boundaries, same-timestamp ties, out-of-order arrivals,
duplicate `transaction_id` retries, and Redis failure fallbacks.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import fakeredis
import numpy as np
import pandas as pd
import pytest
import redis
from src.data import (
    DEFAULT_START_TIMESTAMP,
    generate_synthetic_transactions,
    load_dataset,
    load_ieee_cis,
    load_ulb_creditcard,
)
from src.features import (
    VELOCITY_FEATURE_NAMES,
    WINDOW_1H_SEC,
    WINDOW_10M_SEC,
    WINDOW_24H_SEC,
    WINDOW_30D_SEC,
    FeatureSpec,
    RedisFeatureStore,
    cold_start_velocity_features,
    compute_offline_velocity_features,
)

PARITY_TOLERANCE: float = 1e-6


def _replay_online(
    df: pd.DataFrame,
    store: RedisFeatureStore,
) -> pd.DataFrame:
    """Replay transactions sequentially into RedisFeatureStore and return DataFrame."""
    rows: list[dict[str, float]] = []
    for row in df.itertuples(index=False):
        res = store.fetch_and_update_velocity(
            transaction_id=str(row.transaction_id),
            entity_id=str(row.entity_id),
            event_timestamp=float(row.event_timestamp),
            amount=float(row.amount),
            merchant_id=str(row.merchant_id),
            device_id=str(row.device_id),
        )
        assert not res.redis_fallback
        rows.append(res.features)
    return pd.DataFrame(rows, columns=list(VELOCITY_FEATURE_NAMES), index=df.index)


def test_offline_online_full_stream_parity() -> None:
    """Verify < 1e-6 parity across a 1,500-event multi-entity stream spanning 40 days."""
    df = generate_synthetic_transactions(
        n_transactions=1_500,
        n_entities=40,
        n_merchants=15,
        span_days=40.0,
        target_fraud_rate=0.005,
        seed=42,
    )
    spec = FeatureSpec(prior_amount=62.5, prior_weight=1.0, ratio_floor_epsilon=1.0)

    offline_df = compute_offline_velocity_features(df, spec=spec)
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=spec)
    online_df = _replay_online(df, store)

    assert list(offline_df.columns) == list(VELOCITY_FEATURE_NAMES)
    assert list(online_df.columns) == list(VELOCITY_FEATURE_NAMES)

    for col in VELOCITY_FEATURE_NAMES:
        max_diff = float(np.max(np.abs(offline_df[col].to_numpy() - online_df[col].to_numpy())))
        assert max_diff < PARITY_TOLERANCE, f"Skew detected in {col}: max_diff={max_diff}"

    # Confirm non-trivial history and window rolloffs actually occurred during the test
    assert (offline_df["is_cold_start"] == 1.0).sum() == df["entity_id"].nunique()
    assert (offline_df["tx_count_30d"] > 0).sum() > 1_000
    assert (offline_df["tx_count_1h"] > 0).sum() > 0
    assert (offline_df["merchant_tx_count_1h"] > 0).sum() > 0


def test_cold_start_and_ratio_floor_guardrails() -> None:
    """Verify brand-new users and near-zero prior spend never trigger div-by-zero."""
    base_t = DEFAULT_START_TIMESTAMP
    df = pd.DataFrame(
        [
            {
                "transaction_id": "cs_1",
                "entity_id": "new_user_1",
                "event_timestamp": base_t,
                "amount": 0.0,
                "merchant_id": "m1",
                "device_id": "d1",
            },
            {
                "transaction_id": "cs_2",
                "entity_id": "new_user_1",
                "event_timestamp": base_t + 120.0,
                "amount": 25.0,
                "merchant_id": "m1",
                "device_id": "d1",
            },
            {
                "transaction_id": "cs_3",
                "entity_id": "new_user_2",
                "event_timestamp": base_t + 200.0,
                "amount": 500.0,
                "merchant_id": "m2",
                "device_id": "d2",
            },
        ]
    )
    # Set tiny prior_amount=0.10 to explicitly exercise the ratio_floor_epsilon=1.0 guardrail
    spec = FeatureSpec(prior_amount=0.10, prior_weight=1.0, ratio_floor_epsilon=1.0)
    offline_df = compute_offline_velocity_features(df, spec=spec)
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=spec)
    online_df = _replay_online(df, store)

    # First transaction for new_user_1: cold start
    assert offline_df.loc[0, "is_cold_start"] == 1.0
    assert offline_df.loc[0, "ratio_to_30d_user_avg"] == 1.0
    assert offline_df.loc[0, "time_since_last_tx_sec"] == WINDOW_30D_SEC
    assert offline_df.loc[0, "tx_amount_avg_30d"] == pytest.approx(0.10)

    # Second transaction: prior mean = (0.0 + 1*0.10)/(1+1) = 0.05 < epsilon(1.0)
    # Ratio must use floor epsilon=1.0 -> 25.0 / 1.0 = 25.0 (NOT 25.0 / 0.05 = 500.0)
    assert offline_df.loc[1, "is_cold_start"] == 0.0
    assert offline_df.loc[1, "tx_amount_avg_30d"] == pytest.approx(0.05)
    assert offline_df.loc[1, "ratio_to_30d_user_avg"] == pytest.approx(25.0)
    assert offline_df.loc[1, "time_since_last_tx_sec"] == pytest.approx(120.0)

    np.testing.assert_allclose(
        offline_df.to_numpy(), online_df.to_numpy(), atol=PARITY_TOLERANCE, rtol=0.0
    )


def test_exact_window_boundary_inclusivity() -> None:
    """Verify exact half-open `[t - delta_t, t)` inclusivity across 10m, 1h, 24h, and 30d."""
    t_target = DEFAULT_START_TIMESTAMP + 5_000_000.0
    events = [
        # Strictly outside 30d -> excluded from all windows
        ("b_out_30d", t_target - WINDOW_30D_SEC - 0.001, 1000.0),
        # Exactly at t - 30d -> included in 30d only
        ("b_in_30d", t_target - WINDOW_30D_SEC, 100.0),
        # Strictly outside 24h -> included in 30d only
        ("b_out_24h", t_target - WINDOW_24H_SEC - 0.001, 200.0),
        # Exactly at t - 24h -> included in 24h & 30d
        ("b_in_24h", t_target - WINDOW_24H_SEC, 40.0),
        # Strictly outside 1h -> included in 24h & 30d
        ("b_out_1h", t_target - WINDOW_1H_SEC - 0.001, 60.0),
        # Exactly at t - 1h -> included in 1h, 24h, 30d
        ("b_in_1h", t_target - WINDOW_1H_SEC, 20.0),
        # Strictly outside 10m -> included in 1h, 24h, 30d
        ("b_out_10m", t_target - WINDOW_10M_SEC - 0.001, 30.0),
        # Exactly at t - 10m -> included in 10m, 1h, 24h, 30d
        ("b_in_10m", t_target - WINDOW_10M_SEC, 10.0),
        # Target transaction at t_target
        ("b_target", t_target, 99.0),
    ]
    df = pd.DataFrame(
        [
            {
                "transaction_id": tx_id,
                "entity_id": "ent_boundary",
                "event_timestamp": ts,
                "amount": amt,
                "merchant_id": "merch_boundary",
                "device_id": "dev_boundary",
            }
            for tx_id, ts, amt in events
        ]
    )
    spec = FeatureSpec(prior_amount=50.0, prior_weight=1.0)
    offline_df = compute_offline_velocity_features(df, spec=spec)
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=spec)
    online_df = _replay_online(df, store)

    target_off = offline_df.iloc[-1]
    assert target_off["tx_count_10m"] == 1.0
    assert target_off["tx_count_1h"] == 3.0
    assert target_off["tx_amount_sum_1h"] == pytest.approx(60.0)
    assert target_off["tx_count_30d"] == 7.0
    assert target_off["merchant_tx_count_1h"] == 3.0
    assert target_off["device_tx_count_1h"] == 3.0
    assert target_off["time_since_last_tx_sec"] == pytest.approx(WINDOW_10M_SEC)

    np.testing.assert_allclose(
        offline_df.to_numpy(), online_df.to_numpy(), atol=PARITY_TOLERANCE, rtol=0.0
    )


def test_same_timestamp_ties_strictly_excluded() -> None:
    """Simultaneous events at the same timestamp must not leak into each other."""
    t0 = DEFAULT_START_TIMESTAMP
    t1 = t0 + 100.0
    df = pd.DataFrame(
        [
            {
                "transaction_id": "tie_0",
                "entity_id": "ent_tie",
                "event_timestamp": t0,
                "amount": 50.0,
                "merchant_id": "m_tie",
                "device_id": "d_tie",
            },
            {
                "transaction_id": "tie_1a",
                "entity_id": "ent_tie",
                "event_timestamp": t1,
                "amount": 75.0,
                "merchant_id": "m_tie",
                "device_id": "d_tie",
            },
            {
                "transaction_id": "tie_1b",
                "entity_id": "ent_tie",
                "event_timestamp": t1,
                "amount": 125.0,
                "merchant_id": "m_tie",
                "device_id": "d_tie",
            },
            {
                "transaction_id": "tie_2",
                "entity_id": "ent_tie",
                "event_timestamp": t1 + 10.0,
                "amount": 20.0,
                "merchant_id": "m_tie",
                "device_id": "d_tie",
            },
        ]
    )
    spec = FeatureSpec(prior_amount=50.0, prior_weight=1.0)
    offline_df = compute_offline_velocity_features(df, spec=spec)
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=spec)
    online_df = _replay_online(df, store)

    # Both simultaneous events at t1 must only see tie_0 (count=1, sum=50.0)
    assert offline_df.loc[1, "tx_count_10m"] == 1.0
    assert offline_df.loc[2, "tx_count_10m"] == 1.0
    assert offline_df.loc[2, "tx_amount_sum_1h"] == pytest.approx(50.0)
    # Next event at t1+10 sees all 3 prior events (tie_0, tie_1a, tie_1b)
    assert offline_df.loc[3, "tx_count_10m"] == 3.0
    assert offline_df.loc[3, "tx_amount_sum_1h"] == pytest.approx(250.0)

    np.testing.assert_allclose(
        offline_df.to_numpy(), online_df.to_numpy(), atol=PARITY_TOLERANCE, rtol=0.0
    )


def test_out_of_order_timestamps_offline_and_online() -> None:
    """Verify unsorted offline frames and late-arriving online events remain strictly causal."""
    t0 = DEFAULT_START_TIMESTAMP
    chronological = pd.DataFrame(
        [
            {
                "transaction_id": "ooo_1",
                "entity_id": "ent_ooo",
                "event_timestamp": t0,
                "amount": 40.0,
                "merchant_id": "m_ooo",
                "device_id": "d_ooo",
            },
            {
                "transaction_id": "ooo_2_late",
                "entity_id": "ent_ooo",
                "event_timestamp": t0 + 100.0,
                "amount": 60.0,
                "merchant_id": "m_ooo",
                "device_id": "d_ooo",
            },
            {
                "transaction_id": "ooo_3_early_arrived",
                "entity_id": "ent_ooo",
                "event_timestamp": t0 + 250.0,
                "amount": 80.0,
                "merchant_id": "m_ooo",
                "device_id": "d_ooo",
            },
            {
                "transaction_id": "ooo_4_after",
                "entity_id": "ent_ooo",
                "event_timestamp": t0 + 400.0,
                "amount": 100.0,
                "merchant_id": "m_ooo",
                "device_id": "d_ooo",
            },
        ]
    )
    spec = FeatureSpec(prior_amount=50.0, prior_weight=1.0)

    # 1. Offline must produce identical features regardless of input row permutation
    shuffled = chronological.iloc[[2, 0, 3, 1]].copy()
    off_sorted = compute_offline_velocity_features(chronological, spec=spec)
    off_shuffled = compute_offline_velocity_features(shuffled, spec=spec)
    np.testing.assert_allclose(
        off_shuffled.loc[chronological.index].to_numpy(),
        off_sorted.to_numpy(),
        atol=PARITY_TOLERANCE,
        rtol=0.0,
    )

    # 2. Online late arrival: ooo_1 (t0) -> ooo_3 (t0+250) -> ooo_2_late (t0+100) -> ooo_4 (t0+400)
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=spec)
    store.fetch_and_update_velocity("ooo_1", "ent_ooo", t0, 40.0, "m_ooo", "d_ooo")
    store.fetch_and_update_velocity("ooo_3_early_arrived", "ent_ooo", t0 + 250.0, 80.0, "m_ooo", "d_ooo")

    # Late event at t0+100 MUST strictly exclude future t0+250 already stored in Redis!
    late_res = store.fetch_and_update_velocity("ooo_2_late", "ent_ooo", t0 + 100.0, 60.0, "m_ooo", "d_ooo")
    for col in VELOCITY_FEATURE_NAMES:
        assert late_res.features[col] == pytest.approx(off_sorted.loc[1, col], abs=PARITY_TOLERANCE)

    # Subsequent event at t0+400 MUST see all 3 prior events (t0, t0+100, t0+250)
    after_res = store.fetch_and_update_velocity("ooo_4_after", "ent_ooo", t0 + 400.0, 100.0, "m_ooo", "d_ooo")
    for col in VELOCITY_FEATURE_NAMES:
        assert after_res.features[col] == pytest.approx(off_sorted.loc[3, col], abs=PARITY_TOLERANCE)


def test_duplicate_transaction_id_idempotency() -> None:
    """Duplicate transaction retries must not inflate velocity counts or sums."""
    t0 = DEFAULT_START_TIMESTAMP
    df_with_dup = pd.DataFrame(
        [
            {
                "transaction_id": "dup_1",
                "entity_id": "ent_dup",
                "event_timestamp": t0,
                "amount": 100.0,
                "merchant_id": "m_dup",
                "device_id": "d_dup",
            },
            {
                "transaction_id": "dup_1",
                "entity_id": "ent_dup",
                "event_timestamp": t0,
                "amount": 100.0,
                "merchant_id": "m_dup",
                "device_id": "d_dup",
            },
            {
                "transaction_id": "dup_2",
                "entity_id": "ent_dup",
                "event_timestamp": t0 + 60.0,
                "amount": 200.0,
                "merchant_id": "m_dup",
                "device_id": "d_dup",
            },
        ]
    )
    spec = FeatureSpec(prior_amount=50.0, prior_weight=1.0)
    offline_df = compute_offline_velocity_features(df_with_dup, spec=spec, deduplicate_tx_id=True)
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=spec)
    online_df = _replay_online(df_with_dup, store)

    # dup_2 must see count=1 and sum=100.0 (NOT count=2, sum=200.0)
    assert offline_df.loc[2, "tx_count_10m"] == 1.0
    assert offline_df.loc[2, "tx_amount_sum_1h"] == pytest.approx(100.0)
    assert online_df.loc[2, "tx_count_10m"] == 1.0
    assert online_df.loc[2, "tx_amount_sum_1h"] == pytest.approx(100.0)

    # Idempotency cache round-trip
    assert store.get_idempotent_response("dup_1") is None
    assert store.set_idempotent_response("dup_1", b'{"decision":"APPROVE"}')
    assert store.get_idempotent_response("dup_1") == b'{"decision":"APPROVE"}'


def test_redis_timeout_and_connection_error_fallback() -> None:
    """Redis failures must degrade gracefully to cold-start priors without raising."""
    spec = FeatureSpec(prior_amount=75.0, prior_weight=1.0)
    expected = cold_start_velocity_features(spec)

    timeout_client = MagicMock()
    timeout_pipe = MagicMock()
    timeout_pipe.execute.side_effect = redis.TimeoutError("simulated 8ms timeout")
    timeout_client.pipeline.return_value = timeout_pipe

    store_timeout = RedisFeatureStore(client=timeout_client, spec=spec)
    res_timeout = store_timeout.fetch_and_update_velocity(
        "tx_t", "ent_t", DEFAULT_START_TIMESTAMP, 120.0
    )
    assert res_timeout.redis_fallback is True
    assert res_timeout.fallback_reason == "timeout"
    assert res_timeout.features == expected

    conn_client = MagicMock()
    conn_pipe = MagicMock()
    conn_pipe.execute.side_effect = redis.ConnectionError("redis down")
    conn_client.pipeline.return_value = conn_pipe

    store_conn = RedisFeatureStore(client=conn_client, spec=spec)
    res_conn = store_conn.fetch_and_update_velocity(
        "tx_c", "ent_c", DEFAULT_START_TIMESTAMP, 120.0
    )
    assert res_conn.redis_fallback is True
    assert res_conn.fallback_reason == "connection_error"
    assert res_conn.features == expected


def test_synthetic_generator_and_benchmark_loaders(tmp_path: Path) -> None:
    """Verify synthetic generator (<0.2% fraud, deterministic, sorted) and ULB/IEEE-CIS loaders."""
    df_a = load_dataset("synthetic", n_transactions=10_000, seed=42)
    df_b = load_dataset("synthetic", n_transactions=10_000, seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)

    fraud_rate = float(df_a["is_fraud"].mean())
    assert 0.001 <= fraud_rate < 0.002, f"Expected <0.2% fraud rate, got {fraud_rate:.5f}"
    assert df_a["event_timestamp"].is_monotonic_increasing

    # ULB CSV loader smoke test
    ulb_csv = tmp_path / "ulb.csv"
    pd.DataFrame(
        {
            "Time": [10.0, 5.0, 20.0],
            "Amount": [12.5, 45.0, 120.0],
            "Class": [0, 1, 0],
            "V1": [-1.2, 2.3, 0.1],
            "V2": [0.4, -0.8, 0.2],
        }
    ).to_csv(ulb_csv, index=False)
    ulb_df = load_ulb_creditcard(ulb_csv)
    assert len(ulb_df) == 3
    assert ulb_df["event_timestamp"].is_monotonic_increasing

    # IEEE-CIS CSV loader smoke test
    ieee_tx = tmp_path / "train_transaction.csv"
    ieee_id = tmp_path / "train_identity.csv"
    pd.DataFrame(
        {
            "TransactionID": [101, 102],
            "TransactionDT": [500, 100],
            "TransactionAmt": [99.5, 14.25],
            "isFraud": [1, 0],
            "card1": [4419, 1234],
            "addr1": [90210, 10001],
            "P_emaildomain": ["gmail.com", "yahoo.com"],
            "ProductCD": ["W", "C"],
        }
    ).to_csv(ieee_tx, index=False)
    pd.DataFrame(
        {
            "TransactionID": [101],
            "DeviceType": ["mobile"],
            "DeviceInfo": ["iOS Device"],
        }
    ).to_csv(ieee_id, index=False)
    ieee_df = load_ieee_cis(ieee_tx, identity_csv_path=ieee_id)
    assert len(ieee_df) == 2
    assert ieee_df["event_timestamp"].is_monotonic_increasing
    assert ieee_df.loc[1, "entity_id"] == "card_4419_addr_90210_gmail.com"


def test_future_clock_skew_does_not_wipe_30d_history() -> None:
    """A far-future timestamp must not prune valid recent 30d history from Redis."""
    import time

    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=FeatureSpec(prior_amount=50.0))
    now = time.time()
    store.fetch_and_update_velocity("hist_1", "ent_skew", now - 120.0, 80.0, "m_skew", "d_skew")

    # Malformed payload 60 days in the future
    _ = store.fetch_and_update_velocity(
        "future_skew", "ent_skew", now + (60.0 * 86_400.0), 150.0, "m_skew", "d_skew"
    )

    # Subsequent normal event at `now` must still observe hist_1 in its 30d & 1h windows
    normal_res = store.fetch_and_update_velocity("normal_2", "ent_skew", now, 90.0, "m_skew", "d_skew")
    assert normal_res.features["tx_count_30d"] >= 1.0
    assert normal_res.features["tx_count_1h"] >= 1.0
    assert normal_res.features["is_cold_start"] == 0.0


def test_duplicate_tx_id_retry_with_later_timestamp_does_not_self_inflate() -> None:
    """Concurrent or post-TTL retries with t2 > t1 must not count themselves or mutate original score."""
    t0 = DEFAULT_START_TIMESTAMP + 10_000.0
    store = RedisFeatureStore(client=fakeredis.FakeRedis(), spec=FeatureSpec(prior_amount=50.0))

    first = store.fetch_and_update_velocity("retry_tx", "ent_r", t0, 100.0, "m_r", "d_r")
    assert first.features["is_cold_start"] == 1.0
    assert first.features["tx_count_10m"] == 0.0
    assert first.features["merchant_tx_count_1h"] == 0.0
    assert first.features["device_tx_count_1h"] == 0.0

    # Retry arrives 65s later (after 60s idem TTL) with t2 > t1
    retry = store.fetch_and_update_velocity("retry_tx", "ent_r", t0 + 65.0, 100.0, "m_r", "d_r")
    assert retry.features["is_cold_start"] == 1.0
    assert retry.features["tx_count_10m"] == 0.0
    assert retry.features["tx_count_30d"] == 0.0
    assert retry.features["merchant_tx_count_1h"] == 0.0
    assert retry.features["device_tx_count_1h"] == 0.0

    # Subsequent distinct event sees original t0 (delta=120s, NOT 55s) and count=1
    follow_up = store.fetch_and_update_velocity("next_tx", "ent_r", t0 + 120.0, 50.0, "m_r", "d_r")
    assert follow_up.features["tx_count_10m"] == 1.0
    assert follow_up.features["merchant_tx_count_1h"] == 1.0
    assert follow_up.features["device_tx_count_1h"] == 1.0
    assert follow_up.features["time_since_last_tx_sec"] == pytest.approx(120.0)


def test_corrupt_zset_member_and_non_finite_offline_guardrails() -> None:
    """Corrupt Redis members degrade gracefully; NaN/Inf inputs are rejected offline."""
    fake_redis = fakeredis.FakeRedis()
    t0 = DEFAULT_START_TIMESTAMP + 20_000.0
    fake_redis.zadd("vel:ent_corrupt", {"malformed_member_without_colon": t0 - 10.0})

    spec = FeatureSpec(prior_amount=60.0)
    store = RedisFeatureStore(client=fake_redis, spec=spec)
    res = store.fetch_and_update_velocity("tx_ok", "ent_corrupt", t0, 40.0, "m_c", "d_c")
    assert res.redis_fallback is True
    assert res.fallback_reason == "corrupt_member"
    assert res.features == cold_start_velocity_features(spec)

    bad_df = pd.DataFrame(
        [
            {
                "transaction_id": "nan_1",
                "entity_id": "ent_nan",
                "event_timestamp": t0,
                "amount": float("nan"),
                "merchant_id": "m1",
                "device_id": "d1",
            }
        ]
    )
    with pytest.raises(ValueError, match="finite"):
        compute_offline_velocity_features(bad_df, spec=spec)
