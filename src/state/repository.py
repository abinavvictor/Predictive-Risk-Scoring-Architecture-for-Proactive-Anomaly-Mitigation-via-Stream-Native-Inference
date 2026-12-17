"""Audit writeback persistence layer (tx.audit.writeback -> PostgreSQL / SQLite).

Uses SQLAlchemy Core so the exact sql/schema.sql DDL runs seamlessly on:
  - SQLite (`sqlite:///:memory:` or `sqlite:///stream_audit.db`, zero-setup default)
  - PostgreSQL 16 (`postgresql+psycopg://sentinel:...@localhost:5432/sentinel_stream`)
preserving immutable risk trajectories, Tier-2 mitigations, and Sentinel Recover dispute_history.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from src.schema import (
    AuthEvent,
    EnrichedFeatureVector,
    SyncVerdict,
    Tier2MitigationResult,
)

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"


def _normalize_db_url(db_path_or_url: str | Path) -> str:
    raw = str(db_path_or_url)
    if "://" in raw:
        return raw
    if raw == ":memory:":
        return "sqlite:///:memory:"
    return f"sqlite:///{Path(raw).as_posix()}"


class AuditRepository:
    """SQLAlchemy-backed repository for risk_audit_trajectories, proactive_mitigations, and dispute_history."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.database_url = _normalize_db_url(db_path)
        self.db_path = str(db_path)
        if self.database_url == "sqlite:///:memory:":
            self._engine: Engine = create_engine(
                self.database_url,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        elif self.database_url.startswith("sqlite:///"):
            self._engine = create_engine(
                self.database_url,
                connect_args={"check_same_thread": False},
            )
        else:
            self._engine = create_engine(self.database_url, pool_pre_ping=True)
        self._init_schema()

    def _init_schema(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        statements = [s.strip() for s in ddl.split(";") if s.strip()]
        with self._engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))

    def record_sync_verdict(
        self,
        verdict: SyncVerdict,
        features: Optional[EnrichedFeatureVector] = None,
    ) -> str:
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO risk_audit_trajectories (
                        audit_id, tx_id, card_token_hash, merchant_id, partition_id,
                        sync_disposition, terminal_state, path_taken, p_risk, uncertainty,
                        tier1_status, g_budget_passed, g_tau_passed, backpressure_active,
                        escalated_async, elapsed_ms, w_commit_ms, deadline_met,
                        feature_snapshot, state_trace
                    ) VALUES (
                        :audit_id, :tx_id, :card_token_hash, :merchant_id, :partition_id,
                        :sync_disposition, :terminal_state, :path_taken, :p_risk, :uncertainty,
                        :tier1_status, :g_budget_passed, :g_tau_passed, :backpressure_active,
                        :escalated_async, :elapsed_ms, :w_commit_ms, :deadline_met,
                        :feature_snapshot, :state_trace
                    )
                    """
                ),
                {
                    "audit_id": audit_id,
                    "tx_id": verdict.tx_id,
                    "card_token_hash": verdict.card_token_hash,
                    "merchant_id": verdict.merchant_id,
                    "partition_id": verdict.partition_id,
                    "sync_disposition": verdict.disposition.value,
                    "terminal_state": verdict.terminal_state.value,
                    "path_taken": verdict.path_taken,
                    "p_risk": verdict.p_risk,
                    "uncertainty": verdict.u,
                    "tier1_status": verdict.tier1_status.value,
                    "g_budget_passed": 1 if verdict.g_budget_passed else 0,
                    "g_tau_passed": 1 if verdict.g_tau_passed else 0,
                    "backpressure_active": 1 if verdict.backpressure_active else 0,
                    "escalated_async": 1 if verdict.escalated_async else 0,
                    "elapsed_ms": verdict.elapsed_ms,
                    "w_commit_ms": verdict.w_commit_ms,
                    "deadline_met": 1 if verdict.deadline_met else 0,
                    "feature_snapshot": features.model_dump_json() if features is not None else "{}",
                    "state_trace": json.dumps([s.value for s in verdict.state_trace]),
                },
            )
        return audit_id

    def record_tier2_mitigation(self, result: Tier2MitigationResult) -> str:
        mit_id = f"mit_{uuid.uuid4().hex[:12]}"
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO proactive_mitigations (
                        mitigation_id, tx_id, merchant_id, tier1_disposition, tier2_action,
                        tier2_confidence, evidence_summary, verification_passed,
                        tier2_elapsed_ms, within_5s_budget
                    ) VALUES (
                        :mit_id, :tx_id, :merchant_id, :tier1_disposition, :tier2_action,
                        :tier2_confidence, :evidence_summary, :verification_passed,
                        :tier2_elapsed_ms, :within_5s_budget
                    )
                    """
                ),
                {
                    "mit_id": mit_id,
                    "tx_id": result.tx_id,
                    "merchant_id": result.merchant_id,
                    "tier1_disposition": result.tier1_disposition.value,
                    "tier2_action": result.action.value,
                    "tier2_confidence": result.confidence,
                    "evidence_summary": json.dumps(result.evidence_summary),
                    "verification_passed": 1 if result.verification_passed else 0,
                    "tier2_elapsed_ms": result.elapsed_ms,
                    "within_5s_budget": 1 if result.within_budget else 0,
                },
            )
        return mit_id

    def record_dispute_outcome(
        self,
        event: AuthEvent,
        outcome: str,
        mitigated_proactive: bool = False,
    ) -> str:
        dispute_id = f"dsp_{uuid.uuid4().hex[:12]}"
        sql_stmt = (
            """
            INSERT INTO dispute_history (
                dispute_id, tx_id, card_token_hash, merchant_id, mcc,
                amount_usd, event_timestamp, ground_truth_fraud,
                dispute_category, outcome, mitigated_proactive
            ) VALUES (
                :dispute_id, :tx_id, :card_token_hash, :merchant_id, :mcc,
                :amount_usd, :event_timestamp, :ground_truth_fraud,
                :dispute_category, :outcome, :mitigated_proactive
            )
            ON CONFLICT (tx_id) DO UPDATE SET
                outcome = EXCLUDED.outcome,
                mitigated_proactive = EXCLUDED.mitigated_proactive
            """
        )
        with self._engine.begin() as conn:
            conn.execute(
                text(sql_stmt),
                {
                    "dispute_id": dispute_id,
                    "tx_id": event.tx_id,
                    "card_token_hash": event.card_token_hash,
                    "merchant_id": event.merchant_id,
                    "mcc": event.mcc,
                    "amount_usd": event.amount_usd,
                    "event_timestamp": event.event_timestamp,
                    "ground_truth_fraud": int(event.ground_truth_fraud or 0),
                    "dispute_category": event.dispute_category or "none",
                    "outcome": outcome,
                    "mitigated_proactive": 1 if mitigated_proactive else 0,
                },
            )
        return dispute_id

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        with self._engine.connect() as conn:
            for table in (
                "risk_audit_trajectories",
                "proactive_mitigations",
                "dispute_history",
            ):
                val = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
                out[table] = int(val)
        return out

    def recent_trajectories(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT * FROM risk_audit_trajectories ORDER BY recorded_at DESC LIMIT :limit"
                ),
                {"limit": limit},
            ).mappings().all()
            return [dict(r) for r in rows]

    def close(self) -> None:
        self._engine.dispose()
