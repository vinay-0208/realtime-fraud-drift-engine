"""Non-blocking PostgreSQL audit persistence for POST /score compliance records."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from typing import Any, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from src.api.metrics import AUDIT_WRITE_FAILURES_TOTAL
from src.config import Settings

logger = logging.getLogger(__name__)

INSERT_AUDIT_SQL = """
INSERT INTO scoring_audit_logs (
    transaction_id,
    entity_id,
    event_timestamp,
    amount,
    currency,
    merchant_id,
    merchant_category,
    device_id,
    device_type,
    raw_features,
    velocity_features,
    iforest_anomaly_score,
    raw_score,
    risk_score,
    decision,
    latency_ms,
    model_version,
    reason_codes,
    redis_fallback,
    idempotent_replay
) VALUES (
    %(transaction_id)s,
    %(entity_id)s,
    %(event_timestamp)s,
    %(amount)s,
    %(currency)s,
    %(merchant_id)s,
    %(merchant_category)s,
    %(device_id)s,
    %(device_type)s,
    %(raw_features)s,
    %(velocity_features)s,
    %(iforest_anomaly_score)s,
    %(raw_score)s,
    %(risk_score)s,
    %(decision)s,
    %(latency_ms)s,
    %(model_version)s,
    %(reason_codes)s,
    %(redis_fallback)s,
    %(idempotent_replay)s
)
"""


class AuditLogger(Protocol):
    """Abstract interface for asynchronous scoring audit persistence."""

    def open(self) -> None: ...

    def close(self) -> None: ...

    def ping(self) -> bool: ...

    def write_audit_log(self, record: dict[str, Any]) -> None: ...


class PostgresAuditLogger:
    """Non-blocking queued PostgreSQL 16 writer decoupled from FastAPI worker threads."""

    def __init__(
        self,
        dsn: str,
        min_size: int = 2,
        max_size: int = 16,
        connect_timeout: int = 2,
        queue_maxsize: int = 4096,
        flush_timeout_sec: float = 2.0,
    ) -> None:
        self._dsn = dsn
        self._min_size = int(min_size)
        self._max_size = int(max_size)
        self._connect_timeout = int(connect_timeout)
        self._flush_timeout_sec = float(flush_timeout_sec)
        self._pool: ConnectionPool | None = None
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=int(queue_maxsize))
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._closed: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> PostgresAuditLogger:
        return cls(
            dsn=settings.postgres_dsn,
            min_size=settings.postgres_pool_min_size,
            max_size=settings.postgres_pool_max_size,
        )

    def open(self) -> None:
        """Initialize connection pool and start dedicated background writer thread."""
        if self._pool is not None:
            return
        self._closed = False
        self._stop_event.clear()
        try:
            self._pool = ConnectionPool(
                conninfo=self._dsn,
                min_size=self._min_size,
                max_size=self._max_size,
                open=False,
                timeout=2.0,
                kwargs={
                    "connect_timeout": self._connect_timeout,
                    "options": "-c statement_timeout=1500",
                    "keepalives": 1,
                    "keepalives_idle": 2,
                    "keepalives_interval": 1,
                    "keepalives_count": 2,
                },
            )
            self._pool.open(wait=False)
        except Exception:
            logger.warning("Failed to open PostgreSQL audit pool.", exc_info=True)
            self._pool = None
            return

        self._worker_thread = threading.Thread(
            target=self._writer_loop,
            name="fraud-audit-writer",
            daemon=True,
        )
        self._worker_thread.start()

    def close(self) -> None:
        """Flush queued records within bounded deadline and close connection pool cleanly."""
        self._closed = True
        self._stop_event.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=self._flush_timeout_sec)
        self._worker_thread = None

        if self._pool is None:
            return
        try:
            self._pool.close()
        except Exception:
            logger.debug("Ignoring PostgreSQL pool close error.", exc_info=True)
        finally:
            self._pool = None

    def ping(self) -> bool:
        """Return True if PostgreSQL responds to SELECT 1."""
        if self._pool is None:
            return False
        try:
            with self._pool.connection(timeout=1.5) as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
        except Exception:
            return False

    def _write_record_sync(self, record: dict[str, Any]) -> None:
        """Execute parameterized INSERT on the dedicated writer thread."""
        if self._pool is None:
            AUDIT_WRITE_FAILURES_TOTAL.labels(reason="db_error").inc()
            return
        params = {
            **record,
            "raw_features": Jsonb(record.get("raw_features") or {}),
            "velocity_features": Jsonb(record.get("velocity_features") or {}),
            "reason_codes": Jsonb(record.get("reason_codes") or []),
        }
        try:
            with self._pool.connection(timeout=2.0) as conn, conn.cursor() as cur:
                cur.execute(INSERT_AUDIT_SQL, params)
                conn.commit()
        except Exception:
            AUDIT_WRITE_FAILURES_TOTAL.labels(reason="db_error").inc()
            logger.warning(
                "Async audit write failed for transaction_id=%s",
                record.get("transaction_id"),
                exc_info=True,
            )

    def _writer_loop(self) -> None:
        """Drain queued audit records on a dedicated daemon thread."""
        deadline: float | None = None
        while True:
            if self._stop_event.is_set():
                if deadline is None:
                    deadline = time.monotonic() + self._flush_timeout_sec
                if time.monotonic() >= deadline:
                    return
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    return
            else:
                try:
                    item = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue

            if item is None:
                return
            self._write_record_sync(item)

    def write_audit_log(self, record: dict[str, Any]) -> None:
        """Enqueue a scoring audit record without blocking FastAPI worker threads."""
        if self._closed or self._pool is None:
            AUDIT_WRITE_FAILURES_TOTAL.labels(reason="db_error").inc()
            return
        try:
            self._queue.put_nowait(dict(record))
        except queue.Full:
            AUDIT_WRITE_FAILURES_TOTAL.labels(reason="queue_full").inc()
            logger.warning(
                "Audit queue full; dropping audit record for transaction_id=%s",
                record.get("transaction_id"),
            )


class InMemoryAuditLogger:
    """Thread-safe in-memory audit sink for deterministic API unit tests."""

    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def ping(self) -> bool:
        return self.healthy

    def write_audit_log(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(dict(record))
