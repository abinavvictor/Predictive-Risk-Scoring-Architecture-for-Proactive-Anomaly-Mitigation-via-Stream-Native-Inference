-- PostgreSQL & SQLite Compatible Audit & Dispute History Schema
-- Aligns with Table 1 (tx.audit.writeback -> PostgreSQL) and Sentinel Recover dispute_history

CREATE TABLE IF NOT EXISTS dispute_history (
    dispute_id          TEXT PRIMARY KEY,
    tx_id               TEXT NOT NULL UNIQUE,
    card_token_hash     TEXT NOT NULL,
    merchant_id         TEXT NOT NULL,
    mcc                 TEXT NOT NULL,
    amount_usd          DOUBLE PRECISION NOT NULL,
    event_timestamp     DOUBLE PRECISION NOT NULL,
    ground_truth_fraud  INTEGER NOT NULL DEFAULT 0,
    dispute_category    TEXT NOT NULL DEFAULT 'none',
    outcome             TEXT NOT NULL DEFAULT 'settled',
    mitigated_proactive INTEGER NOT NULL DEFAULT 0,
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS risk_audit_trajectories (
    audit_id            TEXT PRIMARY KEY,
    tx_id               TEXT NOT NULL,
    card_token_hash     TEXT NOT NULL,
    merchant_id         TEXT NOT NULL,
    partition_id        INTEGER NOT NULL,
    sync_disposition    TEXT NOT NULL,
    terminal_state      TEXT NOT NULL,
    path_taken          TEXT NOT NULL,
    p_risk              DOUBLE PRECISION,
    uncertainty         DOUBLE PRECISION,
    tier1_status        TEXT NOT NULL,
    g_budget_passed     INTEGER NOT NULL,
    g_tau_passed        INTEGER NOT NULL,
    backpressure_active INTEGER NOT NULL DEFAULT 0,
    escalated_async     INTEGER NOT NULL DEFAULT 0,
    elapsed_ms          DOUBLE PRECISION NOT NULL,
    w_commit_ms         DOUBLE PRECISION NOT NULL,
    deadline_met        INTEGER NOT NULL,
    feature_snapshot    TEXT NOT NULL,
    state_trace         TEXT NOT NULL,
    recorded_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS proactive_mitigations (
    mitigation_id       TEXT PRIMARY KEY,
    tx_id               TEXT NOT NULL,
    merchant_id         TEXT NOT NULL,
    tier1_disposition   TEXT NOT NULL,
    tier2_action        TEXT NOT NULL,
    tier2_confidence    DOUBLE PRECISION NOT NULL,
    evidence_summary    TEXT NOT NULL,
    verification_passed INTEGER NOT NULL,
    tier2_elapsed_ms    DOUBLE PRECISION NOT NULL,
    within_5s_budget    INTEGER NOT NULL,
    recorded_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rebalance_telemetry (
    event_id            TEXT PRIMARY KEY,
    condition_name      TEXT NOT NULL,
    burst_multiplier    DOUBLE PRECISION NOT NULL,
    rebalance_count     INTEGER NOT NULL,
    shed_events         INTEGER NOT NULL,
    pause_events        INTEGER NOT NULL,
    resume_events       INTEGER NOT NULL,
    recovery_time_ms    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    recorded_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_audit_tx_id ON risk_audit_trajectories (tx_id);
CREATE INDEX IF NOT EXISTS idx_audit_card_hash ON risk_audit_trajectories (card_token_hash);
CREATE INDEX IF NOT EXISTS idx_mitigations_tx_id ON proactive_mitigations (tx_id);
CREATE INDEX IF NOT EXISTS idx_dispute_card_hash ON dispute_history (card_token_hash);
