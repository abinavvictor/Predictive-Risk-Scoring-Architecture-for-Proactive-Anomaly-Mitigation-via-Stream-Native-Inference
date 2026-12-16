"""Section 3.1 & Lemma 1: Partition-Aligned RocksDB-Style Time-Bucketed State Store.

Key formal properties enforced:
- Co-partitioned by SHA-256(card_token_hash) so all transactions for a cardholder
  reside on the same worker node's local state partition without remote network lookups.
- Fixed-size time-bucketed prefix scans bounded by at most K buckets per window
  (Lemma 1: guaranteed O(1) amortized feature extraction).
- Multi-horizon velocity aggregates: 1-minute, 15-minute, 1-hour, and 24-hour
  transaction counts, cumulative amounts, distinct merchant category codes (MCCs),
  and Haversine geographic velocity (km/h).
- Compacted changelog emission (tx.state.velocity.changelog) + deterministic failover
  state reconstruction for Section 6 Validity Study (i).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.schema import AuthEvent, EnrichedFeatureVector
from src.streaming.broker import InMemoryKafkaCluster
from src.streaming.topics import TOPIC_STATE_CHANGELOG, cryptographic_partition

HIGH_RISK_MCCS: frozenset[str] = frozenset(
    {"5967", "7995", "6051", "4829", "5966", "6012", "5816"}
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS-84 coordinates in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


@dataclass
class TimeBucket:
    """Single fixed-width time bucket in a RocksDB prefix-scanned window."""

    bucket_id: int
    count: int = 0
    amount_sum: float = 0.0
    mccs: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_id": self.bucket_id,
            "count": self.count,
            "amount_sum": self.amount_sum,
            "mccs": sorted(self.mccs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimeBucket":
        return cls(
            bucket_id=int(data["bucket_id"]),
            count=int(data["count"]),
            amount_sum=float(data["amount_sum"]),
            mccs=set(data.get("mccs", [])),
        )


@dataclass
class CardVelocityState:
    """Bounded per-cardholder state stored in a local RocksDB partition.

    Each horizon uses a fixed bucket width and strict bucket count ceiling <= K:
      - 1-minute window:  12 buckets x 5s   (K = 12)
      - 15-minute window: 15 buckets x 60s  (K = 15)
      - 1-hour window:    12 buckets x 300s (K = 12)
      - 24-hour window:   24 buckets x 3600s (K = 24)
    """

    buckets_1m: dict[int, TimeBucket] = field(default_factory=dict)
    buckets_15m: dict[int, TimeBucket] = field(default_factory=dict)
    buckets_1h: dict[int, TimeBucket] = field(default_factory=dict)
    buckets_24h: dict[int, TimeBucket] = field(default_factory=dict)
    last_timestamp: Optional[float] = None
    last_lat: Optional[float] = None
    last_lon: Optional[float] = None

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "buckets_1m": [b.to_dict() for b in self.buckets_1m.values()],
            "buckets_15m": [b.to_dict() for b in self.buckets_15m.values()],
            "buckets_1h": [b.to_dict() for b in self.buckets_1h.values()],
            "buckets_24h": [b.to_dict() for b in self.buckets_24h.values()],
            "last_timestamp": self.last_timestamp,
            "last_lat": self.last_lat,
            "last_lon": self.last_lon,
        }

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any]) -> "CardVelocityState":
        state = cls(
            last_timestamp=snap.get("last_timestamp"),
            last_lat=snap.get("last_lat"),
            last_lon=snap.get("last_lon"),
        )
        for attr in ("buckets_1m", "buckets_15m", "buckets_1h", "buckets_24h"):
            target = getattr(state, attr)
            for item in snap.get(attr, []):
                b = TimeBucket.from_dict(item)
                target[b.bucket_id] = b
        return state


class PartitionedVelocityStateStore:
    """RocksDB-aligned local partitioned state store with compacted changelog support."""

    # Window specs: (attribute_name, bucket_width_sec, max_buckets_K)
    WINDOW_SPECS: tuple[tuple[str, int, int], ...] = (
        ("buckets_1m", 5, 12),
        ("buckets_15m", 60, 15),
        ("buckets_1h", 300, 12),
        ("buckets_24h", 3600, 24),
    )

    def __init__(
        self,
        num_partitions: int = 12,
        broker: Optional[InMemoryKafkaCluster] = None,
        emit_changelog: bool = True,
    ) -> None:
        self.num_partitions = num_partitions
        self.broker = broker
        self.emit_changelog = emit_changelog
        # partition_id -> card_token_hash -> CardVelocityState
        self._partitions: dict[int, dict[str, CardVelocityState]] = {
            p: {} for p in range(num_partitions)
        }
        self._last_scan_buckets = 0

    @property
    def last_scan_buckets(self) -> int:
        """Exact number of buckets inspected on the previous prefix scan (for Lemma 1 checks)."""
        return self._last_scan_buckets

    def partition_for_card(self, card_token_hash: str) -> int:
        return cryptographic_partition(card_token_hash, self.num_partitions)

    def _prune_and_aggregate(
        self,
        buckets: dict[int, TimeBucket],
        now_ts: float,
        bucket_width: int,
        max_buckets: int,
    ) -> tuple[int, float, set[str], int]:
        current_bid = int(now_ts // bucket_width)
        min_bid = current_bid - max_buckets + 1
        expired = [bid for bid in buckets if bid < min_bid]
        for bid in expired:
            del buckets[bid]

        count = 0
        amount_sum = 0.0
        mccs: set[str] = set()
        scanned = 0
        for bid, b in buckets.items():
            if min_bid <= bid <= current_bid:
                count += b.count
                amount_sum += b.amount_sum
                mccs.update(b.mccs)
                scanned += 1
        return count, amount_sum, mccs, scanned

    def extract_and_update(self, event: AuthEvent) -> EnrichedFeatureVector:
        """Compute O(1) multi-horizon velocity features and update local partition state.

        Strict causal ordering: computes features from historical buckets prior to
        recording the current event so there is zero self-inclusion leakage.
        """
        part = self.partition_for_card(event.card_token_hash)
        part_map = self._partitions[part]
        card_state = part_map.get(event.card_token_hash)
        if card_state is None:
            card_state = CardVelocityState()
            part_map[event.card_token_hash] = card_state

        now_ts = event.event_timestamp

        c1m, a1m, _, s1m = self._prune_and_aggregate(card_state.buckets_1m, now_ts, 5, 12)
        c15m, a15m, _, s15m = self._prune_and_aggregate(card_state.buckets_15m, now_ts, 60, 15)
        c1h, a1h, m1h, s1h = self._prune_and_aggregate(card_state.buckets_1h, now_ts, 300, 12)
        c24h, a24h, m24h, s24h = self._prune_and_aggregate(
            card_state.buckets_24h, now_ts, 3600, 24
        )
        self._last_scan_buckets = max(s1m, s15m, s1h, s24h)

        # Geographic velocity since previous authorization on this card_token_hash
        if (
            card_state.last_timestamp is not None
            and card_state.last_lat is not None
            and card_state.last_lon is not None
        ):
            dt_sec = max(1.0, now_ts - card_state.last_timestamp)
            dist_km = haversine_km(
                card_state.last_lat, card_state.last_lon, event.latitude, event.longitude
            )
            geo_vel_kmh = min(50000.0, dist_km / (dt_sec / 3600.0))
        else:
            dt_sec = 86400.0
            dist_km = 0.0
            geo_vel_kmh = 0.0

        avg_24h = (a24h / c24h) if c24h > 0 else max(25.0, event.amount_usd)
        amount_ratio = min(50.0, event.amount_usd / max(1.0, avg_24h))

        features = EnrichedFeatureVector(
            tx_id=event.tx_id,
            card_token_hash=event.card_token_hash,
            merchant_id=event.merchant_id,
            amount_usd=event.amount_usd,
            tx_count_1m=c1m,
            tx_count_15m=c15m,
            tx_count_1h=c1h,
            tx_count_24h=c24h,
            cum_amount_1m=round(a1m, 4),
            cum_amount_15m=round(a15m, 4),
            cum_amount_1h=round(a1h, 4),
            cum_amount_24h=round(a24h, 4),
            distinct_mcc_1h=len(m1h),
            distinct_mcc_24h=len(m24h),
            geo_velocity_kmh=round(geo_vel_kmh, 3),
            distance_from_prev_km=round(dist_km, 3),
            seconds_since_prev_tx=round(dt_sec, 3),
            amount_to_24h_avg_ratio=round(amount_ratio, 4),
            device_trust_score=event.device_trust_score,
            avs_match=1 if event.avs_match else 0,
            cvv_match=1 if event.cvv_match else 0,
            is_international=1 if event.is_international else 0,
            is_card_not_present=1 if event.channel == "card_not_present" else 0,
            prior_dispute_count_90d=event.prior_dispute_count_90d,
            merchant_dispute_rate_30d=event.merchant_dispute_rate_30d,
            card_age_days=event.card_age_days,
            high_risk_mcc=1 if event.mcc in HIGH_RISK_MCCS else 0,
        )

        # Record current event into bounded buckets
        for attr, width, max_k in self.WINDOW_SPECS:
            buckets: dict[int, TimeBucket] = getattr(card_state, attr)
            bid = int(now_ts // width)
            if bid not in buckets:
                buckets[bid] = TimeBucket(bucket_id=bid)
            b = buckets[bid]
            b.count += 1
            b.amount_sum += event.amount_usd
            b.mccs.add(event.mcc)
            # Enforce strict bucket cap <= K
            if len(buckets) > max_k:
                oldest = min(buckets.keys())
                del buckets[oldest]

        card_state.last_timestamp = now_ts
        card_state.last_lat = event.latitude
        card_state.last_lon = event.longitude

        if self.emit_changelog and self.broker is not None:
            self.broker.produce(
                topic=TOPIC_STATE_CHANGELOG.name,
                key=event.card_token_hash,
                value=card_state.to_snapshot(),
                timestamp_ms=now_ts * 1000.0,
            )

        return features

    def wipe_partition(self, partition_id: int) -> None:
        """Simulate local RocksDB disk loss on a worker node failure."""
        self._partitions[partition_id] = {}

    def recover_partition_from_changelog(self, partition_id: int) -> dict[str, Any]:
        """Rebuild local RocksDB partition state strictly from compacted changelog topic.

        Measures exact recovery time and record count for Section 6 Validity Study (i).
        """
        if self.broker is None:
            raise RuntimeError("Changelog recovery requires an attached broker.")
        t0 = time.perf_counter()
        log_records = self.broker.read_partition_log(TOPIC_STATE_CHANGELOG.name, partition_id)
        restored: dict[str, CardVelocityState] = {}
        for msg in log_records:
            restored[msg.key] = CardVelocityState.from_snapshot(msg.value)
        self._partitions[partition_id] = restored
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "partition_id": partition_id,
            "records_replayed": len(log_records),
            "unique_cards_restored": len(restored),
            "recovery_time_ms": round(elapsed_ms, 4),
        }

    def card_count(self) -> int:
        return sum(len(p) for p in self._partitions.values())
