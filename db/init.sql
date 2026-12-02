-- ============================================================================
-- Real-Time Fraud Detection & Drift Monitoring Engine — PostgreSQL 16 Schema
-- Tables: transactions, scoring_audit_logs, drift_reports
-- Compatibility View: inference_logs
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Raw & ground-truth transactions (supports delayed 30-90d chargeback labels)
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id      VARCHAR(128) PRIMARY KEY,
    entity_id           VARCHAR(128) NOT NULL,
    event_timestamp     DOUBLE PRECISION NOT NULL,
    event_time          TIMESTAMPTZ GENERATED ALWAYS AS (to_timestamp(event_timestamp)) STORED,
    amount              DOUBLE PRECISION NOT NULL CHECK (amount >= 0.0),
    currency            VARCHAR(8) NOT NULL DEFAULT 'USD',
    merchant_id         VARCHAR(128) NOT NULL DEFAULT 'unknown_merchant',
    merchant_category   VARCHAR(64) NOT NULL DEFAULT 'general',
    device_id           VARCHAR(128) NOT NULL DEFAULT 'unknown_device',
    device_type         VARCHAR(64) NOT NULL DEFAULT 'unknown',
    features            JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_fraud            SMALLINT CHECK (is_fraud IN (0, 1)),
    label_updated_at    TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_transactions_entity_ts
    ON transactions (entity_id, event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_transactions_event_ts
    ON transactions (event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_transactions_label
    ON transactions (is_fraud)
    WHERE is_fraud IS NOT NULL;

-- 2. Real-time scoring audit logs (asynchronously persisted from POST /score)
CREATE TABLE IF NOT EXISTS scoring_audit_logs (
    id                      BIGSERIAL PRIMARY KEY,
    transaction_id          VARCHAR(128) NOT NULL,
    entity_id               VARCHAR(128) NOT NULL,
    event_timestamp         DOUBLE PRECISION NOT NULL,
    amount                  DOUBLE PRECISION NOT NULL CHECK (amount >= 0.0),
    currency                VARCHAR(8) NOT NULL DEFAULT 'USD',
    merchant_id             VARCHAR(128) NOT NULL DEFAULT 'unknown_merchant',
    merchant_category       VARCHAR(64) NOT NULL DEFAULT 'general',
    device_id               VARCHAR(128) NOT NULL DEFAULT 'unknown_device',
    device_type             VARCHAR(64) NOT NULL DEFAULT 'unknown',
    raw_features            JSONB NOT NULL DEFAULT '{}'::jsonb,
    velocity_features       JSONB NOT NULL DEFAULT '{}'::jsonb,
    iforest_anomaly_score   DOUBLE PRECISION,
    raw_score               DOUBLE PRECISION,
    risk_score              DOUBLE PRECISION NOT NULL CHECK (risk_score >= 0.0 AND risk_score <= 1.0),
    decision                VARCHAR(32) NOT NULL CHECK (decision IN ('APPROVE', 'CHALLENGE_2FA', 'BLOCK')),
    latency_ms              DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0.0),
    model_version           VARCHAR(64) NOT NULL,
    reason_codes            JSONB NOT NULL DEFAULT '[]'::jsonb,
    redis_fallback          BOOLEAN NOT NULL DEFAULT FALSE,
    idempotent_replay       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_scoring_audit_created_at
    ON scoring_audit_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_scoring_audit_tx_id
    ON scoring_audit_logs (transaction_id);

CREATE INDEX IF NOT EXISTS idx_scoring_audit_entity_ts
    ON scoring_audit_logs (entity_id, event_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_scoring_audit_decision_created
    ON scoring_audit_logs (decision, created_at DESC);

-- Compatibility view matching blueprint terminology (inference_logs)
CREATE OR REPLACE VIEW inference_logs AS
SELECT
    id,
    transaction_id,
    entity_id,
    event_timestamp,
    amount,
    currency,
    merchant_category,
    device_type,
    raw_features,
    velocity_features,
    iforest_anomaly_score,
    risk_score,
    decision,
    latency_ms,
    model_version,
    reason_codes,
    redis_fallback,
    created_at
FROM scoring_audit_logs;

-- 3. Evidently AI & PSI/KS statistical drift evaluation snapshots
CREATE TABLE IF NOT EXISTS drift_reports (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              UUID NOT NULL DEFAULT gen_random_uuid(),
    evaluated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    window_start        TIMESTAMPTZ,
    window_end          TIMESTAMPTZ,
    sample_size         INTEGER NOT NULL CHECK (sample_size >= 0),
    feature_name        VARCHAR(128) NOT NULL,
    psi_score           DOUBLE PRECISION NOT NULL,
    ks_statistic        DOUBLE PRECISION,
    ks_pvalue           DOUBLE PRECISION,
    severity            VARCHAR(16) NOT NULL CHECK (severity IN ('OK', 'WARNING', 'CRITICAL')),
    alert_triggered     BOOLEAN NOT NULL DEFAULT FALSE,
    model_version       VARCHAR(64) NOT NULL,
    details             JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_drift_reports_eval_feature
    ON drift_reports (evaluated_at DESC, feature_name);

CREATE INDEX IF NOT EXISTS idx_drift_reports_alerts
    ON drift_reports (alert_triggered, evaluated_at DESC)
    WHERE alert_triggered = TRUE;
