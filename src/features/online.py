"""Online atomic Redis ZSET sliding-window feature store.

Executes a single pipelined MULTI/EXEC round-trip per transaction to prune expired
members, fetch exact `[t - delta_t, t)` causal history for entity/merchant/device
keys, insert the current event, and refresh TTLs. Enforces strict timeout guardrails
so Redis latency spikes degrade gracefully to cold-start priors without failing
payment scoring requests.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import redis

from src.config import Settings
from src.features.spec import (
    AUX_ZSET_TTL_SEC,
    ENTITY_ZSET_TTL_SEC,
    IDEMPOTENCY_TTL_SEC,
    WINDOW_1H_SEC,
    WINDOW_30D_SEC,
    FeatureSpec,
    cold_start_velocity_features,
    compute_velocity_from_history,
    decode_entity_member,
    device_zset_key,
    encode_entity_member,
    entity_zset_key,
    idempotency_cache_key,
    merchant_zset_key,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OnlineVelocityResult:
    """Result of an online velocity lookup + update operation."""

    features: dict[str, float]
    redis_fallback: bool = False
    fallback_reason: str | None = None
    redis_latency_ms: float = 0.0


class RedisFeatureStore:
    """Single-round-trip Redis ZSET feature store with idempotency and fallback guardrails."""

    def __init__(
        self,
        client: redis.Redis,
        spec: FeatureSpec | None = None,
        entity_ttl_sec: int = ENTITY_ZSET_TTL_SEC,
        aux_ttl_sec: int = AUX_ZSET_TTL_SEC,
        idempotency_ttl_sec: int = IDEMPOTENCY_TTL_SEC,
        ping_client: redis.Redis | None = None,
    ) -> None:
        self._client = client
        self._ping_client = ping_client if ping_client is not None else client
        self.spec = spec or FeatureSpec()
        self.entity_ttl_sec = int(entity_ttl_sec)
        self.aux_ttl_sec = int(aux_ttl_sec)
        self.idempotency_ttl_sec = int(idempotency_ttl_sec)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        spec: FeatureSpec | None = None,
    ) -> RedisFeatureStore:
        """Create pooled Redis clients: fail-fast timeouts for scoring, 1.0s timeouts for /health ping."""
        pool = redis.ConnectionPool(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password or None,
            max_connections=settings.redis_max_connections,
            socket_timeout=settings.redis_socket_timeout_sec,
            socket_connect_timeout=settings.redis_connect_timeout_sec,
            retry_on_timeout=False,
        )
        ping_pool = redis.ConnectionPool(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password or None,
            max_connections=4,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
            retry_on_timeout=False,
        )
        client = redis.Redis(connection_pool=pool)
        ping_client = redis.Redis(connection_pool=ping_pool)
        return cls(
            client=client,
            spec=spec,
            entity_ttl_sec=settings.redis_entity_ttl_sec,
            aux_ttl_sec=settings.redis_aux_ttl_sec,
            idempotency_ttl_sec=settings.redis_idempotency_ttl_sec,
            ping_client=ping_client,
        )

    @property
    def client(self) -> redis.Redis:
        return self._client

    def ping(self) -> bool:
        """Return True if Redis responds to PING within configured 1.0s timeout."""
        try:
            return bool(self._ping_client.ping())
        except (redis.RedisError, TimeoutError, OSError):
            return False

    def close(self) -> None:
        """Close underlying Redis connection pools cleanly."""
        try:
            self._client.close()
        except Exception:
            logger.debug("Ignoring Redis close error during shutdown.", exc_info=True)
        if self._ping_client is not self._client:
            try:
                self._ping_client.close()
            except Exception:
                logger.debug("Ignoring Redis ping pool close error during shutdown.", exc_info=True)

    def get_idempotent_response(
        self,
        transaction_id: str,
        raise_on_error: bool = False,
    ) -> bytes | None:
        """Fetch cached serialized decision payload for a duplicate transaction retry."""
        try:
            cached = self._client.get(idempotency_cache_key(transaction_id))
            if cached is None:
                return None
            return cached.encode("utf-8") if isinstance(cached, str) else bytes(cached)
        except redis.RedisError:
            if raise_on_error:
                raise
            return None

    def set_idempotent_response(
        self,
        transaction_id: str,
        payload_bytes: bytes | str,
        ttl_sec: int | None = None,
        raise_on_error: bool = False,
    ) -> bool:
        """Store serialized decision payload under `idem:{transaction_id}` with 60s TTL (NX)."""
        ttl = self.idempotency_ttl_sec if ttl_sec is None else int(ttl_sec)
        try:
            self._client.set(
                idempotency_cache_key(transaction_id),
                payload_bytes,
                ex=ttl,
                nx=True,
            )
            return True
        except redis.RedisError:
            if raise_on_error:
                raise
            return False

    def fetch_and_update_velocity(
        self,
        transaction_id: str,
        entity_id: str,
        event_timestamp: float,
        amount: float,
        merchant_id: str = "unknown_merchant",
        device_id: str = "unknown_device",
        record_event: bool = True,
    ) -> OnlineVelocityResult:
        """Atomically fetch `[t - delta_t, t)` causal history and insert current event.

        Uses a single MULTI/EXEC pipeline round-trip. Any Redis timeout or connection
        error degrades gracefully to `cold_start_velocity_features(self.spec)`.
        """
        t0 = time.perf_counter()
        t = float(event_timestamp)
        amt = float(amount)

        ekey = entity_zset_key(entity_id)
        mkey = merchant_zset_key(merchant_id)
        dkey = device_zset_key(device_id)

        # Clamp prune cutoff to server wall-clock so future-dated clock skew cannot wipe 30d history
        prune_ref = min(t, time.time())
        min_30d = t - WINDOW_30D_SEC
        min_1h = t - WINDOW_1H_SEC
        excl_t = f"({t!r}"
        excl_min_30d = f"({(prune_ref - WINDOW_30D_SEC)!r}"
        excl_min_1h = f"({(prune_ref - WINDOW_1H_SEC)!r}"

        try:
            pipe = self._client.pipeline(transaction=True)

            # 1. Entity 30d sorted set: prune strictly < t-30d, fetch [t-30d, t), then insert NX
            if record_event:
                pipe.zremrangebyscore(ekey, "-inf", excl_min_30d)
            pipe.zrangebyscore(ekey, min_30d, excl_t, withscores=True)
            if record_event:
                pipe.zadd(ekey, {encode_entity_member(transaction_id, amt): t}, nx=True)
                pipe.expire(ekey, self.entity_ttl_sec)

            # 2. Merchant 1h sorted set: prune < t-1h, count [t-1h, t), check self-hit, then insert NX
            if record_event:
                pipe.zremrangebyscore(mkey, "-inf", excl_min_1h)
            pipe.zcount(mkey, min_1h, excl_t)
            pipe.zscore(mkey, transaction_id)
            if record_event:
                pipe.zadd(mkey, {transaction_id: t}, nx=True)
                pipe.expire(mkey, self.aux_ttl_sec)

            # 3. Device 1h sorted set: prune < t-1h, count [t-1h, t), check self-hit, then insert NX
            if record_event:
                pipe.zremrangebyscore(dkey, "-inf", excl_min_1h)
            pipe.zcount(dkey, min_1h, excl_t)
            pipe.zscore(dkey, transaction_id)
            if record_event:
                pipe.zadd(dkey, {transaction_id: t}, nx=True)
                pipe.expire(dkey, self.aux_ttl_sec)

            results: list[Any] = pipe.execute()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if record_event:
                raw_entity_events = results[1]
                merchant_count_1h = int(results[5])
                merchant_self_score = results[6]
                device_count_1h = int(results[10])
                device_self_score = results[11]
            else:
                raw_entity_events = results[0]
                merchant_count_1h = int(results[1])
                merchant_self_score = results[2]
                device_count_1h = int(results[3])
                device_self_score = results[4]

            if merchant_self_score is not None and min_1h <= float(merchant_self_score) < t:
                merchant_count_1h = max(0, merchant_count_1h - 1)
            if device_self_score is not None and min_1h <= float(device_self_score) < t:
                device_count_1h = max(0, device_count_1h - 1)

            prior_events: list[tuple[float, float]] = []
            for member, score in raw_entity_events:
                member_tx_id, member_amt = decode_entity_member(member)
                if member_tx_id == transaction_id:
                    continue
                prior_events.append((float(score), member_amt))

            features = compute_velocity_from_history(
                event_timestamp=t,
                amount=amt,
                prior_entity_events=prior_events,
                merchant_tx_count_1h=merchant_count_1h,
                device_tx_count_1h=device_count_1h,
                spec=self.spec,
            )
            return OnlineVelocityResult(
                features=features,
                redis_fallback=False,
                fallback_reason=None,
                redis_latency_ms=elapsed_ms,
            )

        except ValueError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Corrupt Redis ZSET member for entity=%s (%.2fms): %s", entity_id, elapsed_ms, exc)
            return OnlineVelocityResult(
                features=cold_start_velocity_features(self.spec),
                redis_fallback=True,
                fallback_reason="corrupt_member",
                redis_latency_ms=elapsed_ms,
            )

        except redis.TimeoutError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Redis feature lookup timed out (%.2fms): %s", elapsed_ms, exc)
            return OnlineVelocityResult(
                features=cold_start_velocity_features(self.spec),
                redis_fallback=True,
                fallback_reason="timeout",
                redis_latency_ms=elapsed_ms,
            )
        except redis.ConnectionError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Redis connection error (%.2fms): %s", elapsed_ms, exc)
            return OnlineVelocityResult(
                features=cold_start_velocity_features(self.spec),
                redis_fallback=True,
                fallback_reason="connection_error",
                redis_latency_ms=elapsed_ms,
            )
        except redis.RedisError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Redis error during velocity fetch (%.2fms): %s", elapsed_ms, exc)
            return OnlineVelocityResult(
                features=cold_start_velocity_features(self.spec),
                redis_fallback=True,
                fallback_reason="redis_error",
                redis_latency_ms=elapsed_ms,
            )
