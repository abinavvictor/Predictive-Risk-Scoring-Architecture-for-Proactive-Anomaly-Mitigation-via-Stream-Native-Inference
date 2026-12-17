"""Partitioned Kafka-compatible event broker with consumer-group heartbeat tracking.

Provides:
1. InMemoryKafkaCluster: deterministic, zero-external-dependency implementation of
   the Table 1 Kafka topology supporting cryptographic partitioning, compacted
   changelog topics, partition pause()/resume(), and max.poll.interval.ms
   consumer-group rebalance detection (enabling reproducible Section 5 evaluation).
2. KafkaStreamBridge: thin optional wrapper for live Apache Kafka via confluent-kafka.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Optional

from src.streaming.topics import ALL_TOPICS, TopicSpec, cryptographic_partition


@dataclass(frozen=True)
class StreamMessage:
    """Single immutable message stored in a topic partition."""

    topic: str
    partition: int
    offset: int
    key: str
    value: Any
    timestamp_ms: float


@dataclass
class ConsumerGroupState:
    """Tracks consumer-group heartbeats, paused partitions, and rebalance counts."""

    group_id: str
    max_poll_interval_ms: float
    last_poll_ms: float = 0.0
    paused_partitions: set[tuple[str, int]] = field(default_factory=set)
    rebalance_count: int = 0
    rebalance_events: list[dict[str, Any]] = field(default_factory=list)


class InMemoryKafkaCluster:
    """Embedded partitioned Kafka cluster matching Table 1 semantics."""

    def __init__(self, num_partitions: int = 12) -> None:
        self.num_partitions = num_partitions
        self._lock = Lock()
        self._topics: dict[str, TopicSpec] = {spec.name: spec for spec in ALL_TOPICS}
        # topic -> partition -> list[StreamMessage]
        self._logs: dict[str, dict[int, list[StreamMessage]]] = {
            spec.name: {p: [] for p in range(num_partitions)} for spec in ALL_TOPICS
        }
        # topic -> partition -> consumer_group -> next_offset
        self._offsets: dict[str, dict[int, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )
        self._groups: dict[str, ConsumerGroupState] = {}

    def register_consumer_group(
        self, group_id: str, max_poll_interval_ms: float = 300000.0
    ) -> ConsumerGroupState:
        with self._lock:
            state = ConsumerGroupState(
                group_id=group_id,
                max_poll_interval_ms=max_poll_interval_ms,
            )
            self._groups[group_id] = state
            return state

    def produce(
        self,
        topic: str,
        key: str,
        value: Any,
        timestamp_ms: float = 0.0,
    ) -> StreamMessage:
        """Append a message to the deterministically assigned SHA-256 partition."""
        if topic not in self._topics:
            raise KeyError(f"Unknown topic '{topic}'. Register in Table 1 topology first.")
        partition = cryptographic_partition(key, self.num_partitions)
        with self._lock:
            part_log = self._logs[topic][partition]
            offset = len(part_log)
            msg = StreamMessage(
                topic=topic,
                partition=partition,
                offset=offset,
                key=key,
                value=value,
                timestamp_ms=timestamp_ms,
            )
            part_log.append(msg)
            return msg

    def pause(self, group_id: str, topic: str, partitions: set[int]) -> None:
        """Kafka Consumer.pause() API — suspends fetch while preserving heartbeats."""
        with self._lock:
            grp = self._groups.setdefault(
                group_id, ConsumerGroupState(group_id=group_id, max_poll_interval_ms=300000.0)
            )
            for p in partitions:
                grp.paused_partitions.add((topic, p))

    def resume(self, group_id: str, topic: str, partitions: set[int]) -> None:
        """Kafka Consumer.resume() API — resumes partition polling after hysteresis drain."""
        with self._lock:
            grp = self._groups.get(group_id)
            if grp is None:
                return
            for p in partitions:
                grp.paused_partitions.discard((topic, p))

    def heartbeat_poll(self, group_id: str, now_ms: float) -> bool:
        """Record a consumer poll heartbeat; detects max.poll.interval.ms stalls -> rebalance."""
        with self._lock:
            grp = self._groups.setdefault(
                group_id, ConsumerGroupState(group_id=group_id, max_poll_interval_ms=300000.0)
            )
            triggered_rebalance = False
            if grp.last_poll_ms > 0.0:
                gap_ms = now_ms - grp.last_poll_ms
                if gap_ms > grp.max_poll_interval_ms:
                    grp.rebalance_count += 1
                    grp.rebalance_events.append(
                        {
                            "poll_gap_ms": round(gap_ms, 3),
                            "max_poll_interval_ms": grp.max_poll_interval_ms,
                            "timestamp_ms": now_ms,
                        }
                    )
                    triggered_rebalance = True
            grp.last_poll_ms = now_ms
            return triggered_rebalance

    def poll(
        self,
        group_id: str,
        topic: str,
        max_records: int = 100,
        now_ms: Optional[float] = None,
    ) -> list[StreamMessage]:
        """Fetch unconsumed messages from non-paused partitions."""
        if now_ms is not None:
            self.heartbeat_poll(group_id, now_ms)
        with self._lock:
            grp = self._groups.setdefault(
                group_id, ConsumerGroupState(group_id=group_id, max_poll_interval_ms=300000.0)
            )
            batch: list[StreamMessage] = []
            for p in range(self.num_partitions):
                if (topic, p) in grp.paused_partitions:
                    continue
                part_log = self._logs[topic][p]
                cur_offset = self._offsets[topic][p][group_id]
                while cur_offset < len(part_log) and len(batch) < max_records:
                    batch.append(part_log[cur_offset])
                    cur_offset += 1
                self._offsets[topic][p][group_id] = cur_offset
                if len(batch) >= max_records:
                    break
            return batch

    def compact_topic(self, topic: str) -> int:
        """Execute log compaction retaining only the latest value per key per partition.

        Returns the number of obsolete records reclaimed.
        """
        spec = self._topics.get(topic)
        if spec is None or spec.cleanup_policy != "compact":
            raise ValueError(f"Topic '{topic}' is not configured with cleanup.policy=compact.")
        reclaimed = 0
        with self._lock:
            for p in range(self.num_partitions):
                part_log = self._logs[topic][p]
                latest_by_key: dict[str, StreamMessage] = {}
                for msg in part_log:
                    latest_by_key[msg.key] = msg
                compacted = sorted(latest_by_key.values(), key=lambda m: m.offset)
                reclaimed += len(part_log) - len(compacted)
                self._logs[topic][p] = compacted
        return reclaimed

    def read_partition_log(self, topic: str, partition: int) -> list[StreamMessage]:
        with self._lock:
            return list(self._logs[topic][partition])

    def topic_message_count(self, topic: str) -> int:
        with self._lock:
            return sum(len(part_log) for part_log in self._logs[topic].values())

    def get_group_state(self, group_id: str) -> ConsumerGroupState:
        with self._lock:
            return self._groups[group_id]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "num_partitions": self.num_partitions,
                "topics": {
                    name: {
                        "partition_key": spec.partition_key,
                        "guarantees": f"{spec.retention} / {spec.delivery_guarantee}",
                        "budget_ms": spec.latency_budget_ms,
                        "message_count": sum(len(log) for log in self._logs[name].values()),
                    }
                    for name, spec in self._topics.items()
                },
                "consumer_groups": {
                    gid: {
                        "rebalance_count": g.rebalance_count,
                        "paused_partitions": len(g.paused_partitions),
                    }
                    for gid, g in self._groups.items()
                },
            }


class ConfluentKafkaAdapter:
    """Production Apache Kafka bridge matching InMemoryKafkaCluster's pause()/resume() contract.

    Requires optional dependency `confluent-kafka` (`uv sync --extra kafka`).
    Preserves exact Table 1 SHA-256 partition assignment and Kafka Consumer.pause()/resume()
    back-pressure coordination against live Apache Kafka brokers (docker-compose.yml).
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        group_id: str = "sentinel-stream-risk-workers",
        num_partitions: int = 12,
        max_poll_interval_ms: int = 300000,
    ) -> None:
        try:
            from confluent_kafka import Consumer, Producer, TopicPartition
        except ImportError as exc:
            raise ImportError(
                "confluent-kafka is required for live Kafka mode. Install with: uv sync --extra kafka"
            ) from exc

        self._TopicPartition = TopicPartition
        self.num_partitions = num_partitions
        self.group_id = group_id
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "enable.idempotence": True,
                "acks": "all",
                "linger.ms": 1,
            }
        )
        self._consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "auto.offset.reset": "latest",
                "enable.auto.commit": False,
                "max.poll.interval.ms": max_poll_interval_ms,
            }
        )

    def produce_json(self, topic: str, key: str, payload_json: str) -> int:
        part = cryptographic_partition(key, self.num_partitions)
        self._producer.produce(
            topic=topic,
            key=key.encode("utf-8"),
            value=payload_json.encode("utf-8"),
            partition=part,
        )
        self._producer.poll(0)
        return part

    def pause(self, topic: str, partitions: set[int]) -> None:
        tps = [self._TopicPartition(topic, p) for p in partitions]
        self._consumer.pause(tps)

    def resume(self, topic: str, partitions: set[int]) -> None:
        tps = [self._TopicPartition(topic, p) for p in partitions]
        self._consumer.resume(tps)

    def close(self) -> None:
        self._producer.flush(timeout=2.0)
        self._consumer.close()
