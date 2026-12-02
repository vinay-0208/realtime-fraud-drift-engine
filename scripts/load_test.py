"""Async HTTP load benchmark verifying throughput (RPS) and < 50ms p99 scoring latency.

Usage:
    # Benchmark a running API container / docker compose stack:
    python scripts/load_test.py --url http://host.docker.internal:8000/score --requests 2000 --concurrency 32

    # Self-contained benchmark inside fraud-engine:py311 (spins up real ASGI/HTTP scoring app):
    python scripts/load_test.py --in-process --requests 500 --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from src.data.synthetic import DEFAULT_START_TIMESTAMP

CATEGORIES = (
    "groceries",
    "dining",
    "travel",
    "retail_apparel",
    "electronics_online",
    "digital_goods",
)
DEVICES = ("mobile_ios", "mobile_android", "web_desktop", "pos_terminal")


def _build_payloads(n_requests: int, n_entities: int, seed: int = 42) -> list[dict[str, Any]]:
    """Pre-build realistic transaction payloads to avoid client-side RNG overhead during timing."""
    rng = np.random.default_rng(seed)
    base_ts = DEFAULT_START_TIMESTAMP + 2_000_000.0
    payloads: list[dict[str, Any]] = []

    for i in range(n_requests):
        ent_idx = int(rng.integers(0, n_entities))
        cat = CATEGORIES[int(rng.integers(0, len(CATEGORIES)))]
        dev = DEVICES[int(rng.integers(0, len(DEVICES)))]
        amt = round(float(np.clip(np.exp(rng.normal(3.8, 0.7)), 2.0, 2500.0)), 2)
        payloads.append(
            {
                "transaction_id": f"load_{seed}_{i:07d}",
                "entity_id": f"card_load_{ent_idx:05d}",
                "timestamp": base_ts + i * 0.25,
                "amount": amt,
                "currency": "USD",
                "merchant_id": f"merch_{ent_idx % 200:04d}",
                "merchant_category": cat,
                "device_id": f"dev_load_{ent_idx:05d}",
                "device_type": dev,
                "features": {
                    "V1": round(float(rng.normal(0.0, 1.0)), 4),
                    "V2": round(float(rng.normal(0.0, 1.0)), 4),
                    "V3": round(float(rng.normal(0.0, 1.0)), 4),
                    "V4": round(float(rng.normal(0.0, 1.0)), 4),
                },
            }
        )
    return payloads


async def _run_benchmark(
    client: httpx.AsyncClient,
    endpoint: str,
    payloads: list[dict[str, Any]],
    concurrency: int,
    warmup: int = 20,
) -> dict[str, Any]:
    """Execute warm-up and timed concurrent load against `endpoint`."""
    for i in range(min(warmup, len(payloads))):
        warm_payload = {**payloads[i], "transaction_id": f"warmup_{i}"}
        resp = await client.post(endpoint, json=warm_payload)
        resp.raise_for_status()

    sem = asyncio.Semaphore(concurrency)
    client_latencies_ms: list[float] = []
    server_latencies_ms: list[float] = []
    decisions: Counter[str] = Counter()
    status_counts: Counter[int] = Counter()
    errors = 0

    async def _send_one(payload: dict[str, Any]) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(endpoint, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status_counts[resp.status_code] += 1
                if resp.status_code == 200:
                    data = resp.json()
                    client_latencies_ms.append(elapsed_ms)
                    server_latencies_ms.append(float(data.get("latency_ms", elapsed_ms)))
                    decisions[str(data.get("decision", "UNKNOWN"))] += 1
                else:
                    errors += 1
            except Exception:
                errors += 1

    wall_start = time.perf_counter()
    await asyncio.gather(*(_send_one(p) for p in payloads))
    wall_sec = max(time.perf_counter() - wall_start, 1e-6)

    total = len(payloads)
    c_arr = np.asarray(client_latencies_ms, dtype=np.float64) if client_latencies_ms else np.array([0.0])
    s_arr = np.asarray(server_latencies_ms, dtype=np.float64) if server_latencies_ms else np.array([0.0])

    return {
        "total_requests": total,
        "concurrency": concurrency,
        "wall_time_sec": round(wall_sec, 3),
        "achieved_rps": round(total / wall_sec, 2),
        "error_count": errors,
        "error_rate": round(errors / max(total, 1), 6),
        "status_counts": {str(k): v for k, v in status_counts.items()},
        "decisions": dict(decisions),
        "client_latency_ms": {
            "avg": round(float(np.mean(c_arr)), 3),
            "p50": round(float(np.percentile(c_arr, 50)), 3),
            "p95": round(float(np.percentile(c_arr, 95)), 3),
            "p99": round(float(np.percentile(c_arr, 99)), 3),
            "max": round(float(np.max(c_arr)), 3),
        },
        "server_latency_ms": {
            "avg": round(float(np.mean(s_arr)), 3),
            "p50": round(float(np.percentile(s_arr, 50)), 3),
            "p95": round(float(np.percentile(s_arr, 95)), 3),
            "p99": round(float(np.percentile(s_arr, 99)), 3),
            "max": round(float(np.max(s_arr)), 3),
        },
    }


async def run_load_test(args: argparse.Namespace) -> dict[str, Any]:
    payloads = _build_payloads(args.requests, args.entities, seed=args.seed)

    if args.in_process:
        import fakeredis
        from src.api.audit import InMemoryAuditLogger
        from src.api.main import create_app
        from src.config import Settings
        from src.features.online import RedisFeatureStore

        art_dir = Path(args.artifacts_dir)
        app = create_app(
            settings=Settings(artifacts_dir=art_dir),
            feature_store=RedisFeatureStore(client=fakeredis.FakeRedis()),
            audit_logger=InMemoryAuditLogger(),
            artifacts_dir=art_dir,
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                summary = await _run_benchmark(
                    client=client,
                    endpoint="/score",
                    payloads=payloads,
                    concurrency=args.concurrency,
                    warmup=args.warmup,
                )
        summary["mode"] = "in_process_asgi"
    else:
        target_url = args.url.rstrip("/")
        if not target_url.endswith("/score"):
            target_url = f"{target_url}/score"
        limits = httpx.Limits(
            max_connections=max(args.concurrency * 2, 64),
            max_keepalive_connections=max(args.concurrency, 32),
        )
        async with httpx.AsyncClient(timeout=10.0, limits=limits) as client:
            summary = await _run_benchmark(
                client=client,
                endpoint=target_url,
                payloads=payloads,
                concurrency=args.concurrency,
                warmup=args.warmup,
            )
        summary["mode"] = f"http:{target_url}"

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fraud scoring API throughput & p99 latency benchmark.")
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000/score",
        help="Target POST /score URL when benchmarking a live server.",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run self-contained ASGI benchmark with loaded artifacts and fakeredis.",
    )
    parser.add_argument("--requests", type=int, default=500, help="Timed request count.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent async workers.")
    parser.add_argument("--entities", type=int, default=10_000, help="Distinct entity pool size.")
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up requests before timing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/load_test_results.json",
        help="Path to write JSON benchmark summary.",
    )
    parser.add_argument(
        "--p99-sla-ms",
        type=float,
        default=50.0,
        help="Maximum allowed server p99 latency in milliseconds (default: 50ms).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = asyncio.run(run_load_test(args))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))

    sla_ok = (
        summary["error_count"] == 0
        and summary["server_latency_ms"]["p99"] < args.p99_sla_ms
    )
    if not sla_ok:
        print(
            f"SLA FAILED: errors={summary['error_count']}, "
            f"server_p99={summary['server_latency_ms']['p99']}ms (budget < {args.p99_sla_ms}ms)",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
