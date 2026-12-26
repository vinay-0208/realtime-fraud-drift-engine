"""Prometheus telemetry counters and latency histograms for the FastAPI scoring service."""

from __future__ import annotations

import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)

# Tuned buckets around the <12.5ms avg and <50ms p99 inference latency SLA
LATENCY_BUCKETS: tuple[float, ...] = (
    0.001,
    0.0025,
    0.005,
    0.008,
    0.012,
    0.018,
    0.025,
    0.035,
    0.050,
    0.075,
    0.100,
    0.250,
    0.500,
)

SCORE_REQUESTS_TOTAL = Counter(
    "fraud_score_requests_total",
    "Total number of POST /score requests processed, labeled by HTTP status code.",
    labelnames=("status",),
)

SCORE_LATENCY_SECONDS = Histogram(
    "fraud_score_latency_seconds",
    "End-to-end POST /score execution latency in seconds.",
    buckets=LATENCY_BUCKETS,
)

DECISION_OUTCOMES_TOTAL = Counter(
    "fraud_decision_outcomes_total",
    "Total fraud scoring decisions emitted, labeled by decision outcome.",
    labelnames=("decision",),
)

REDIS_FALLBACK_TOTAL = Counter(
    "fraud_redis_fallback_total",
    "Total scoring requests that degraded to cold-start velocity priors due to Redis issues.",
    labelnames=("reason",),
)

AUDIT_WRITE_FAILURES_TOTAL = Counter(
    "fraud_audit_write_failures_total",
    "Total failed or dropped PostgreSQL audit writes, labeled by failure reason.",
    labelnames=("reason",),
)

_SCORE_STATUS_LABELS: tuple[str, ...] = ("200", "422", "500", "503")
_DECISION_LABELS: tuple[str, ...] = ("APPROVE", "CHALLENGE_2FA", "BLOCK")
_REDIS_FALLBACK_REASONS: tuple[str, ...] = (
    "timeout",
    "connection_error",
    "redis_error",
    "circuit_open",
    "corrupt_member",
)
_AUDIT_FAILURE_REASONS: tuple[str, ...] = ("db_error", "queue_full")


def init_metrics() -> None:
    """Pre-initialize canonical labeled Counter series so zero-rate alerts and panels never see empty vectors."""
    for code in _SCORE_STATUS_LABELS:
        SCORE_REQUESTS_TOTAL.labels(status=code)
    for decision in _DECISION_LABELS:
        DECISION_OUTCOMES_TOTAL.labels(decision=decision)
    for reason in _REDIS_FALLBACK_REASONS:
        REDIS_FALLBACK_TOTAL.labels(reason=reason)
    for reason in _AUDIT_FAILURE_REASONS:
        AUDIT_WRITE_FAILURES_TOTAL.labels(reason=reason)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Return latest Prometheus text exposition payload and media type.

    Aggregates metrics across all Uvicorn worker processes when
    `PROMETHEUS_MULTIPROC_DIR` is configured, falling back to the default
    single-process registry for standalone test runs.
    """
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if multiproc_dir:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(), CONTENT_TYPE_LATEST
