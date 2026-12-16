"""Table 1: Kafka Topic Topology, Partitioning Keys, Guarantees, and Latency Budgets.

Directly implements Table 1 and Section 3.1 cryptographic hash partitioning from:
"Predictive Risk-Scoring Architecture for Proactive Anomaly Mitigation via
Stream-Native Inference" (Korati, 2026).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TopicSpec:
    """Formal Kafka topic specification matching Table 1."""

    name: str
    partition_key: str
    retention: str
    delivery_guarantee: str
    latency_budget_ms: Optional[float]
    cleanup_policy: str
    architectural_role: str


# Exact Table 1 Kafka Topic Topology + Co-Partitioned RocksDB Changelog Topic (Section 3.1)
TOPIC_AUTH_INBOUND = TopicSpec(
    name="tx.auth.inbound",
    partition_key="card_token_hash",
    retention="24h",
    delivery_guarantee="At-least-once",
    latency_budget_ms=0.0,
    cleanup_policy="delete",
    architectural_role="Raw payment authorization and clearing events ingested from payment gateway.",
)

TOPIC_FEATURES_ENRICHED = TopicSpec(
    name="tx.features.enriched",
    partition_key="card_token_hash",
    retention="6h",
    delivery_guarantee="Exactly-once",
    latency_budget_ms=12.0,
    cleanup_policy="delete",
    architectural_role="Events joined with sliding-window velocity aggregates from local RocksDB state stores.",
)

TOPIC_VERDICT_SYNC = TopicSpec(
    name="tx.verdict.sync",
    partition_key="tx_id",
    retention="7d",
    delivery_guarantee="Exactly-once",
    latency_budget_ms=85.0,
    cleanup_policy="delete",
    architectural_role="Synchronous inline disposition (ALLOW, CHALLENGE, HOLD) returned to gateway.",
)

TOPIC_ESCALATE_ASYNC = TopicSpec(
    name="tx.escalate.async",
    partition_key="merchant_id",
    retention="30d",
    delivery_guarantee="At-least-once",
    latency_budget_ms=5000.0,
    cleanup_policy="delete",
    architectural_role="Borderline events routed to multi-agent neuro-symbolic Auditor pipeline for pre-dispute mitigation.",
)

TOPIC_AUDIT_WRITEBACK = TopicSpec(
    name="tx.audit.writeback",
    partition_key="tx_id",
    retention="Compacted",
    delivery_guarantee="EOS",
    latency_budget_ms=None,
    cleanup_policy="compact",
    architectural_role="Immutable telemetry and outcome records written to PostgreSQL for downstream retraining.",
)

# Section 3.1: Co-partitioned compacted changelog backing local RocksDB state stores
TOPIC_STATE_CHANGELOG = TopicSpec(
    name="tx.state.velocity.changelog",
    partition_key="card_token_hash",
    retention="Compacted",
    delivery_guarantee="Exactly-once",
    latency_budget_ms=None,
    cleanup_policy="compact",
    architectural_role="Co-partitioned compacted changelog backing local RocksDB velocity state stores for exact-once rebalance recovery.",
)

TABLE1_TOPICS: tuple[TopicSpec, ...] = (
    TOPIC_AUTH_INBOUND,
    TOPIC_FEATURES_ENRICHED,
    TOPIC_VERDICT_SYNC,
    TOPIC_ESCALATE_ASYNC,
    TOPIC_AUDIT_WRITEBACK,
)

ALL_TOPICS: tuple[TopicSpec, ...] = TABLE1_TOPICS + (TOPIC_STATE_CHANGELOG,)


def cryptographic_partition(key: str, num_partitions: int) -> int:
    """Deterministic SHA-256 cryptographic hash partitioner (Section 3.1).

    Guarantees co-partitioning of tx.auth.inbound, tx.features.enriched, and
    tx.state.velocity.changelog by card_token_hash across worker nodes.
    """
    if num_partitions <= 0:
        raise ValueError("num_partitions must be positive.")
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % num_partitions
