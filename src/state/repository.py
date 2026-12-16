"""Audit writeback persistence layer (tx.audit.writeback -> PostgreSQL / SQLite).

Applies sql/schema.sql cleanly on SQLite (default zero-setup) or PostgreSQL so
every resolved risk trajectory and Tier-2 proactive mitigation is immutably archived
for continuous model refresh and Sentinel Recover dispute_history alignment.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Optional

from src.schema import (
    AuthEvent,
    EnrichedFeatureVector,
    SyncVerdict,
    Tier2MitigationResult,
)

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"


class AuditRepository:
    """Persistent repository for risk_audit_trajectories, proactive_mitigations, and dispute_history."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        self._conn.executescript(ddl)
        self._conn.commit()

    def record_sync_verdict(
        self,
        verdict: SyncVerdict,
        features: Optional[EnrichedFeatureVector] = None,
    ) -> str:
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            """
            INSERT INTO risk_audit_trajectories (
                audit_id, tx_id, card_token_hash, merchant_id, partition_id,
                sync_disposition, terminal_state, path_taken, p_risk, uncertainty,
                tier1_status, g_budget_passed, g_tau_passed, backpressure_active,
                escalated_async, elapsed_ms, w_commit_ms, deadline_met,
                feature_snapshot, state_trace
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_id,
                verdict.tx_id,
                verdict.card_token_hash,
                verdict.merchant_id,
                verdict.partition_id,
                verdict.disposition.value,
                verdict.terminal_state.value,
                verdict.path_taken,
                verdict.p_risk,
                verdict.u,
                verdict.tier1_status.value,
                1 if verdict.g_budget_passed else 0,
                1 if verdict.g_tau_passed else 0,
                1 if verdict.backpressure_active else 0,
                1 if verdict.escalated_async else 0,
                verdict.elapsed_ms,
                verdict.w_commit_ms,
                1 if verdict.deadline_met else 0,
                features.model_dump_json() if features is not None else "{}",
                json.dumps([s.value for s in verdict.state_trace]),
            ),
        )
        self._conn.commit()
        return audit_id

    def record_tier2_mitigation(self, result: Tier2MitigationResult) -> str:
        mit_id = f"mit_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            """
            INSERT INTO proactive_mitigations (
                mitigation_id, tx_id, merchant_id, tier1_disposition, tier2_action,
                tier2_confidence, evidence_summary, verification_passed,
                tier2_elapsed_ms, within_5s_budget
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mit_id,
                result.tx_id,
                result.merchant_id,
                result.tier1_disposition.value,
                result.action.value,
                result.confidence,
                json.dumps(result.evidence_summary),
                1 if result.verification_passed else 0,
                result.elapsed_ms,
                1 if result.within_budget else 0,
            ),
        )
        self._conn.commit()
        return mit_id

    def record_dispute_outcome(
        self,
        event: AuthEvent,
        outcome: str,
        mitigated_proactive: bool = False,
    ) -> str:
        dispute_id = f"dsp_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            """
            INSERT OR REPLACE INTO dispute_history (
                dispute_id, tx_id, card_token_hash, merchant_id, mcc,
                amount_usd, event_timestamp, ground_truth_fraud,
                dispute_category, outcome, mitigated_proactive
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dispute_id,
                event.tx_id,
                event.card_token_hash,
                event.merchant_id,
                event.mcc,
                event.amount_usd,
                event.event_timestamp,
                int(event.ground_truth_fraud or 0),
                event.dispute_category or "none",
                outcome,
                1 if mitigated_proactive else 0,
            ),
        )
        self._conn.commit()
        return dispute_id

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for table in (
            "risk_audit_trajectories",
            "proactive_mitigations",
            "dispute_history",
        ):
            row = self._conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            out[table] = int(row["n"])
        return out

    def recent_trajectories(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM risk_audit_trajectories ORDER BY rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
