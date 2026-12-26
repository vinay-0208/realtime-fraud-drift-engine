"""Unified offline and online point-in-time behavioral feature store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.features.offline import (
    attach_offline_velocity_features,
    compute_offline_features,
    compute_offline_velocity_features,
)
from src.features.spec import (
    AUX_ZSET_TTL_SEC,
    COLD_START_RATIO,
    COLD_START_TIME_SINCE_LAST_TX_SEC,
    DEFAULT_PRIOR_AMOUNT,
    DEFAULT_PRIOR_WEIGHT,
    ENTITY_ZSET_TTL_SEC,
    IDEMPOTENCY_TTL_SEC,
    RATIO_FLOOR_EPSILON,
    VELOCITY_FEATURE_NAMES,
    WINDOW_1H_SEC,
    WINDOW_10M_SEC,
    WINDOW_24H_SEC,
    WINDOW_30D_SEC,
    FeatureSpec,
    cold_start_velocity_features,
    compute_bayesian_mean,
    compute_ratio_to_30d_avg,
    compute_time_since_last_tx,
    compute_velocity_from_history,
    decode_entity_member,
    decode_entity_member_amount,
    device_zset_key,
    encode_entity_member,
    entity_zset_key,
    idempotency_cache_key,
    merchant_zset_key,
)

if TYPE_CHECKING:
    from src.features.online import OnlineVelocityResult, RedisFeatureStore

__all__ = [
    "AUX_ZSET_TTL_SEC",
    "COLD_START_RATIO",
    "COLD_START_TIME_SINCE_LAST_TX_SEC",
    "DEFAULT_PRIOR_AMOUNT",
    "DEFAULT_PRIOR_WEIGHT",
    "ENTITY_ZSET_TTL_SEC",
    "FeatureSpec",
    "IDEMPOTENCY_TTL_SEC",
    "OnlineVelocityResult",
    "RATIO_FLOOR_EPSILON",
    "RedisFeatureStore",
    "VELOCITY_FEATURE_NAMES",
    "WINDOW_10M_SEC",
    "WINDOW_1H_SEC",
    "WINDOW_24H_SEC",
    "WINDOW_30D_SEC",
    "attach_offline_velocity_features",
    "cold_start_velocity_features",
    "compute_bayesian_mean",
    "compute_offline_features",
    "compute_offline_velocity_features",
    "compute_ratio_to_30d_avg",
    "compute_time_since_last_tx",
    "compute_velocity_from_history",
    "decode_entity_member",
    "decode_entity_member_amount",
    "device_zset_key",
    "encode_entity_member",
    "entity_zset_key",
    "idempotency_cache_key",
    "merchant_zset_key",
]


def __getattr__(name: str) -> Any:
    """Lazily expose Redis-backed online store so offline pipelines avoid a hard redis import."""
    if name in {"OnlineVelocityResult", "RedisFeatureStore"}:
        from src.features import online

        return getattr(online, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
