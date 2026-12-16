"""Bootstrap Table 1 Apache Kafka Topics on a live Kafka cluster (optional deployment helper)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.streaming.topics import ALL_TOPICS

RETENTION_MS_MAP = {
    "24h": str(24 * 3600 * 1000),
    "6h": str(6 * 3600 * 1000),
    "7d": str(7 * 24 * 3600 * 1000),
    "30d": str(30 * 24 * 3600 * 1000),
}


def main() -> None:
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    partitions = int(os.getenv("KAFKA_PARTITIONS", "12"))
    try:
        from confluent_kafka.admin import AdminClient, NewTopic
    except ImportError:
        print(
            "Optional dependency 'confluent-kafka' not installed.\n"
            "Install with: uv sync --extra kafka\n"
            "Or run `docker compose up -d` which auto-initializes Table 1 topics."
        )
        return

    admin = AdminClient({"bootstrap.servers": bootstrap})
    new_topics = []
    for spec in ALL_TOPICS:
        cfg = {"cleanup.policy": spec.cleanup_policy}
        if spec.retention in RETENTION_MS_MAP:
            cfg["retention.ms"] = RETENTION_MS_MAP[spec.retention]
        new_topics.append(
            NewTopic(
                topic=spec.name,
                num_partitions=partitions,
                replication_factor=1,
                config=cfg,
            )
        )

    futures = admin.create_topics(new_topics)
    for topic, fut in futures.items():
        try:
            fut.result()
            print(f"Created topic: {topic}")
        except Exception as exc:  # noqa: BLE001
            print(f"Topic {topic}: {exc}")


if __name__ == "__main__":
    main()
