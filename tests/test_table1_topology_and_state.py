"""Tests for Table 1 Kafka Topic Topology, Partition Alignment, and RocksDB Velocity State."""

from __future__ import annotations

from src.schema import AuthEvent
from src.state.rocksdb_store import PartitionedVelocityStateStore, haversine_km
from src.streaming.broker import InMemoryKafkaCluster
from src.streaming.topics import (
    TABLE1_TOPICS,
    TOPIC_AUTH_INBOUND,
    TOPIC_FEATURES_ENRICHED,
    TOPIC_STATE_CHANGELOG,
    cryptographic_partition,
)


def _make_event(
    tx_id: str,
    card: str = "card_hash_alpha",
    ts: float = 1760000000.0,
    amount: float = 100.0,
    mcc: str = "5411",
    lat: float = 40.7128,
    lon: float = -74.0060,
) -> AuthEvent:
    return AuthEvent(
        tx_id=tx_id,
        card_token_hash=card,
        merchant_id="mrc_0001",
        mcc=mcc,
        amount_usd=amount,
        event_timestamp=ts,
        latitude=lat,
        longitude=lon,
    )


def test_table1_exact_topics_keys_and_budgets() -> None:
    by_name = {t.name: t for t in TABLE1_TOPICS}
    assert set(by_name.keys()) == {
        "tx.auth.inbound",
        "tx.features.enriched",
        "tx.verdict.sync",
        "tx.escalate.async",
        "tx.audit.writeback",
    }
    assert by_name["tx.auth.inbound"].partition_key == "card_token_hash"
    assert by_name["tx.features.enriched"].partition_key == "card_token_hash"
    assert by_name["tx.features.enriched"].latency_budget_ms == 12.0
    assert by_name["tx.verdict.sync"].partition_key == "tx_id"
    assert by_name["tx.verdict.sync"].latency_budget_ms == 85.0
    assert by_name["tx.escalate.async"].partition_key == "merchant_id"
    assert by_name["tx.escalate.async"].latency_budget_ms == 5000.0
    assert by_name["tx.audit.writeback"].cleanup_policy == "compact"


def test_cryptographic_copartitioning_determinism() -> None:
    broker = InMemoryKafkaCluster(num_partitions=12)
    key = "card_sha256_token_9981"
    p_expected = cryptographic_partition(key, 12)
    m_in = broker.produce(TOPIC_AUTH_INBOUND.name, key, {"a": 1})
    m_feat = broker.produce(TOPIC_FEATURES_ENRICHED.name, key, {"a": 2})
    m_chg = broker.produce(TOPIC_STATE_CHANGELOG.name, key, {"a": 3})
    assert m_in.partition == m_feat.partition == m_chg.partition == p_expected


def test_multi_horizon_velocity_and_bounded_bucket_prefix_scan() -> None:
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    base_ts = 1760000000.0

    # Insert 60 historical events over 2 hours for the same card
    for i in range(60):
        ev = _make_event(
            tx_id=f"hist_{i}",
            ts=base_ts + i * 120.0,
            amount=50.0,
            mcc=str(5411 + (i % 6)),
        )
        f = store.extract_and_update(ev)
        # Lemma 1: prefix scan is strictly bounded by max K=24 buckets per window
        assert store.last_scan_buckets <= 24

    # Follow-up event 20 seconds after last historical event in London (impossible travel from NYC)
    probe = _make_event(
        tx_id="probe_impossible_travel",
        ts=base_ts + 59 * 120.0 + 20.0,
        amount=400.0,
        mcc="5967",
        lat=51.5074,
        lon=-0.1278,
    )
    feat = store.extract_and_update(probe)
    assert feat.tx_count_1m == 1
    assert feat.tx_count_15m >= 7
    assert feat.tx_count_1h >= 29
    assert feat.tx_count_24h == 60
    assert feat.distinct_mcc_1h == 6
    assert feat.distance_from_prev_km > 5000.0
    assert feat.geo_velocity_kmh > 10000.0
    assert haversine_km(40.7128, -74.0060, 51.5074, -0.1278) > 5500.0


def test_changelog_compaction_and_exact_once_failover_recovery() -> None:
    broker = InMemoryKafkaCluster(num_partitions=6)
    store = PartitionedVelocityStateStore(num_partitions=6, broker=broker, emit_changelog=True)
    ts = 1760000000.0

    for i in range(40):
        card = f"card_{i % 5}"
        store.extract_and_update(_make_event(f"tx_{i}", card=card, ts=ts + i * 30.0, amount=25.0 + i))

    reclaimed = broker.compact_topic(TOPIC_STATE_CHANGELOG.name)
    assert reclaimed == 35  # 40 writes across 5 unique keys -> 35 obsolete records compacted

    part = store.partition_for_card("card_0")
    before = store._partitions[part]["card_0"].to_snapshot()
    store.wipe_partition(part)
    assert "card_0" not in store._partitions[part]

    stats = store.recover_partition_from_changelog(part)
    assert stats["unique_cards_restored"] >= 1
    after = store._partitions[part]["card_0"].to_snapshot()
    assert after == before
