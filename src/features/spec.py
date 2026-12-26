"""Single-source-of-truth mathematical contract for offline and online velocity features.

Both `src/features/offline.py` and `src/features/online.py` share every constant,
boundary inclusivity rule, Bayesian prior smoothing formula, cold-start sentinel,
and Redis member codec defined in this module to guarantee zero training-serving skew.

Causal Window Contract
----------------------
Every rolling aggregation at target timestamp `t` is computed over the half-open
interval `[t - delta_t, t)`:
  - Closed on the left:  `ts >= t - delta_t`
  - Strictly open right: `ts < t` (excludes the current transaction, same-timestamp
    ties, and any future events).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

# Lookback windows in seconds
WINDOW_10M_SEC: float = 600.0
WINDOW_1H_SEC: float = 3_600.0
WINDOW_24H_SEC: float = 86_400.0
WINDOW_30D_SEC: float = 2_592_000.0

# Redis TTLs in seconds
ENTITY_ZSET_TTL_SEC: int = 2_678_400  # 31 days
AUX_ZSET_TTL_SEC: int = 7_200  # 2 hours (merchant/device 1h windows + buffer)
IDEMPOTENCY_TTL_SEC: int = 60

# Numerical stability & cold-start defaults
RATIO_FLOOR_EPSILON: float = 1.0
COLD_START_RATIO: float = 1.0
COLD_START_TIME_SINCE_LAST_TX_SEC: float = WINDOW_30D_SEC
DEFAULT_PRIOR_AMOUNT: float = 50.0
DEFAULT_PRIOR_WEIGHT: float = 1.0

VELOCITY_FEATURE_NAMES: tuple[str, ...] = (
    "tx_count_10m",
    "tx_count_1h",
    "tx_amount_sum_1h",
    "tx_amount_avg_24h",
    "tx_count_30d",
    "tx_amount_avg_30d",
    "ratio_to_30d_user_avg",
    "time_since_last_tx_sec",
    "is_cold_start",
    "merchant_tx_count_1h",
    "device_tx_count_1h",
)


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Immutable configuration governing point-in-time feature math."""

    prior_amount: float = DEFAULT_PRIOR_AMOUNT
    prior_weight: float = DEFAULT_PRIOR_WEIGHT
    ratio_floor_epsilon: float = RATIO_FLOOR_EPSILON

    def to_dict(self) -> dict[str, float]:
        return {
            "prior_amount": float(self.prior_amount),
            "prior_weight": float(self.prior_weight),
            "ratio_floor_epsilon": float(self.ratio_floor_epsilon),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> FeatureSpec:
        return cls(
            prior_amount=float(payload.get("prior_amount", DEFAULT_PRIOR_AMOUNT)),
            prior_weight=float(payload.get("prior_weight", DEFAULT_PRIOR_WEIGHT)),
            ratio_floor_epsilon=float(payload.get("ratio_floor_epsilon", RATIO_FLOOR_EPSILON)),
        )


def entity_zset_key(entity_id: str) -> str:
    return f"vel:{entity_id}"


def merchant_zset_key(merchant_id: str) -> str:
    return f"vel:m:{merchant_id}"


def device_zset_key(device_id: str) -> str:
    return f"vel:d:{device_id}"


def idempotency_cache_key(transaction_id: str) -> str:
    return f"idem:{transaction_id}"


def encode_entity_member(transaction_id: str, amount: float) -> str:
    """Encode ZSET member `{transaction_id}:{amount:.8f}`.

    Including `transaction_id` guarantees member uniqueness across identical timestamps
    and amounts, while 8-decimal formatting prevents cumulative rounding drift > 1e-6.
    """
    return f"{transaction_id}:{float(amount):.8f}"


def decode_entity_member(member: str | bytes) -> tuple[str, float]:
    """Parse `(transaction_id, amount)` from a Redis ZSET member string or bytes."""
    text = member.decode("utf-8") if isinstance(member, bytes) else str(member)
    tx_id, amount_str = text.rsplit(":", 1)
    amount = float(amount_str)
    if not tx_id:
        raise ValueError(f"Empty transaction_id in Redis ZSET member: {text!r}")
    return tx_id, amount


def decode_entity_member_amount(member: str | bytes) -> float:
    """Parse transaction amount from a Redis ZSET member string or bytes."""
    return decode_entity_member(member)[1]


def compute_bayesian_mean(
    total_sum: float,
    count: int,
    prior_amount: float = DEFAULT_PRIOR_AMOUNT,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> float:
    """Bayesian-smoothed rolling mean with safe cold-start fallback when count == 0."""
    if count <= 0:
        return float(prior_amount)
    denom = float(count) + float(prior_weight)
    if denom <= 0.0:
        return float(total_sum) / float(count)
    return (float(total_sum) + float(prior_weight) * float(prior_amount)) / denom


def compute_ratio_to_30d_avg(
    amount: float,
    tx_count_30d: int,
    tx_amount_avg_30d: float,
    ratio_floor_epsilon: float = RATIO_FLOOR_EPSILON,
) -> float:
    """Compute amount / max(tx_amount_avg_30d, epsilon), returning 1.0 on cold-start."""
    if tx_count_30d <= 0:
        return COLD_START_RATIO
    return float(amount) / max(float(tx_amount_avg_30d), float(ratio_floor_epsilon))


def compute_time_since_last_tx(
    event_timestamp: float,
    last_prior_timestamp: float | None,
) -> float:
    """Elapsed seconds since most recent prior event in 30d window, capped at 30d."""
    if last_prior_timestamp is None:
        return COLD_START_TIME_SINCE_LAST_TX_SEC
    delta = float(event_timestamp) - float(last_prior_timestamp)
    if delta < 0.0:
        return 0.0
    if delta > WINDOW_30D_SEC:
        return WINDOW_30D_SEC
    return delta


def cold_start_velocity_features(spec: FeatureSpec | None = None) -> dict[str, float]:
    """Canonical velocity vector for brand-new entities or Redis fallback degradation."""
    active_spec = spec or FeatureSpec()
    prior = float(active_spec.prior_amount)
    return {
        "tx_count_10m": 0.0,
        "tx_count_1h": 0.0,
        "tx_amount_sum_1h": 0.0,
        "tx_amount_avg_24h": prior,
        "tx_count_30d": 0.0,
        "tx_amount_avg_30d": prior,
        "ratio_to_30d_user_avg": COLD_START_RATIO,
        "time_since_last_tx_sec": COLD_START_TIME_SINCE_LAST_TX_SEC,
        "is_cold_start": 1.0,
        "merchant_tx_count_1h": 0.0,
        "device_tx_count_1h": 0.0,
    }


def compute_velocity_from_history(
    event_timestamp: float,
    amount: float,
    prior_entity_events: Iterable[tuple[float, float]],
    merchant_tx_count_1h: int = 0,
    device_tx_count_1h: int = 0,
    spec: FeatureSpec | None = None,
) -> dict[str, float]:
    """Compute exact point-in-time velocity features from prior `(ts, amount)` events.

    Strictly filters to causal `[t - delta_t, t)` windows regardless of input ordering.
    """
    active_spec = spec or FeatureSpec()
    t = float(event_timestamp)
    t_10m = t - WINDOW_10M_SEC
    t_1h = t - WINDOW_1H_SEC
    t_24h = t - WINDOW_24H_SEC
    t_30d = t - WINDOW_30D_SEC

    count_10m = 0
    count_1h = 0
    sum_1h = 0.0
    count_24h = 0
    sum_24h = 0.0
    count_30d = 0
    sum_30d = 0.0
    last_ts: float | None = None

    for prev_ts_raw, prev_amt_raw in prior_entity_events:
        prev_ts = float(prev_ts_raw)
        if prev_ts < t_30d or prev_ts >= t:
            continue

        prev_amt = float(prev_amt_raw)
        count_30d += 1
        sum_30d += prev_amt
        if last_ts is None or prev_ts > last_ts:
            last_ts = prev_ts

        if prev_ts >= t_24h:
            count_24h += 1
            sum_24h += prev_amt
            if prev_ts >= t_1h:
                count_1h += 1
                sum_1h += prev_amt
                if prev_ts >= t_10m:
                    count_10m += 1

    avg_24h = compute_bayesian_mean(
        sum_24h, count_24h, active_spec.prior_amount, active_spec.prior_weight
    )
    avg_30d = compute_bayesian_mean(
        sum_30d, count_30d, active_spec.prior_amount, active_spec.prior_weight
    )
    ratio_30d = compute_ratio_to_30d_avg(
        amount=amount,
        tx_count_30d=count_30d,
        tx_amount_avg_30d=avg_30d,
        ratio_floor_epsilon=active_spec.ratio_floor_epsilon,
    )
    time_since_last = compute_time_since_last_tx(t, last_ts)
    is_cold = 1.0 if count_30d == 0 else 0.0

    return {
        "tx_count_10m": float(count_10m),
        "tx_count_1h": float(count_1h),
        "tx_amount_sum_1h": float(sum_1h),
        "tx_amount_avg_24h": float(avg_24h),
        "tx_count_30d": float(count_30d),
        "tx_amount_avg_30d": float(avg_30d),
        "ratio_to_30d_user_avg": float(ratio_30d),
        "time_since_last_tx_sec": float(time_since_last),
        "is_cold_start": is_cold,
        "merchant_tx_count_1h": float(merchant_tx_count_1h),
        "device_tx_count_1h": float(device_tx_count_1h),
    }
