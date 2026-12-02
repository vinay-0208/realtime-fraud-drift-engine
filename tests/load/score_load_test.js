// k6 Load Test Suite — Real-Time Fraud Detection & Drift Monitoring Engine
// Replays realistic transaction traffic across 10,000 entity keys verifying
// >= 500 RPS throughput, 0.00% HTTP 5xx, and p99 latency < 50ms.
//
// Usage:
//   k6 run tests/load/score_load_test.js
//   k6 run -e API_URL=http://localhost:8000/score -e TARGET_RPS=500 tests/load/score_load_test.js

import http from "k6/http";
import { check } from "k6";

const API_URL = __ENV.API_URL || "http://localhost:8000/score";
const TARGET_RPS = Number(__ENV.TARGET_RPS || 500);
const DURATION = __ENV.DURATION || "60s";

const CATEGORIES = [
  "groceries",
  "dining",
  "travel",
  "retail_apparel",
  "electronics_online",
  "digital_goods",
];
const DEVICES = ["mobile_ios", "mobile_android", "web_desktop", "pos_terminal"];

export const options = {
  scenarios: {
    sustained_scoring: {
      executor: "constant-arrival-rate",
      rate: TARGET_RPS,
      timeUnit: "1s",
      duration: DURATION,
      preAllocatedVUs: 64,
      maxVUs: 256,
    },
  },
  thresholds: {
    http_req_failed: ["rate==0.00"],
    http_req_duration: ["p(50)<15", "p(99)<50"],
  },
};

export default function () {
  const entityIdx = Math.floor(Math.random() * 10000);
  const nowSec = Date.now() / 1000.0;
  const txId = `k6_${__VU}_${__ITER}_${Math.floor(nowSec * 1000)}`;
  const amount = Number((10 + Math.random() * 450).toFixed(2));

  const payload = JSON.stringify({
    transaction_id: txId,
    entity_id: `card_k6_${String(entityIdx).padStart(5, "0")}`,
    timestamp: nowSec,
    amount: amount,
    currency: "USD",
    merchant_id: `merch_${String(entityIdx % 250).padStart(4, "0")}`,
    merchant_category: CATEGORIES[entityIdx % CATEGORIES.length],
    device_id: `dev_k6_${String(entityIdx).padStart(5, "0")}`,
    device_type: DEVICES[entityIdx % DEVICES.length],
    features: {
      V1: Number(((Math.random() - 0.5) * 2.0).toFixed(4)),
      V2: Number(((Math.random() - 0.5) * 2.0).toFixed(4)),
      V3: Number(((Math.random() - 0.5) * 2.0).toFixed(4)),
      V4: Number(((Math.random() - 0.5) * 2.0).toFixed(4)),
    },
  });

  const res = http.post(API_URL, payload, {
    headers: { "Content-Type": "application/json" },
    timeout: "2s",
  });

  check(res, {
    "status is 200": (r) => r.status === 200,
    "decision present": (r) => {
      const body = r.json();
      return (
        body &&
        (body.decision === "APPROVE" ||
          body.decision === "CHALLENGE_2FA" ||
          body.decision === "BLOCK")
      );
    },
    "reason_codes has 3 items": (r) => {
      const body = r.json();
      return body && Array.isArray(body.reason_codes) && body.reason_codes.length === 3;
    },
  });
}
