"""Prometheus telemetry counters and latency histograms for the FastAPI scoring service."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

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


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Return latest Prometheus text exposition payload and media type."""
    return generate_latest(), CONTENT_TYPE_LATEST
