"""Tests for Section 3.3: Adaptive Back-Pressure, Hysteresis Pause/Resume, and Rebalance Prevention."""

from __future__ import annotations

from src.streaming.backpressure import AdaptiveBackPressureController, BoundedRingBuffer
from src.streaming.broker import InMemoryKafkaCluster
from src.streaming.topics import TOPIC_AUTH_INBOUND


def test_ring_buffer_bounded_capacity_and_non_blocking_overflow() -> None:
    rb: BoundedRingBuffer[int] = BoundedRingBuffer(capacity=4)
    for i in range(4):
        assert rb.try_push(i) is True
    assert rb.try_push(99) is False
    assert rb.dropped_overflow == 1
    assert len(rb) == 4
    assert rb.pop() == 0
    assert rb.try_push(100) is True


def test_adaptive_backpressure_queue_hysteresis_pause_resume() -> None:
    broker = InMemoryKafkaCluster(num_partitions=4)
    group = "test-bp-group"
    broker.register_consumer_group(group, max_poll_interval_ms=300000.0)

    bp = AdaptiveBackPressureController(
        capacity=100,
        w_commit_ms=85.0,
        high_watermark=0.80,
        low_watermark=0.40,
        latency_ratio=0.60,
        on_pause=lambda parts: broker.pause(group, TOPIC_AUTH_INBOUND.name, parts),
        on_resume=lambda parts: broker.resume(group, TOPIC_AUTH_INBOUND.name, parts),
    )

    # Below 0.8 * C_max -> inactive
    assert bp.evaluate(queue_depth=75, affected_partitions={0, 1}) is False
    assert bp.telemetry.pause_calls == 0

    # Exceeds 0.8 * C_max -> activates load shedding + calls Kafka pause()
    assert bp.evaluate(queue_depth=85, affected_partitions={0, 1}) is True
    assert bp.telemetry.pause_calls == 1
    assert (TOPIC_AUTH_INBOUND.name, 0) in broker.get_group_state(group).paused_partitions

    # Hysteresis band [0.4 * C_max, 0.8 * C_max] -> remains active (no flapping!)
    assert bp.evaluate(queue_depth=55, affected_partitions={0, 1}) is True
    assert bp.telemetry.resume_calls == 0

    # Drops below 0.4 * C_max -> releases load shedding + calls Kafka resume()
    assert bp.evaluate(queue_depth=35, affected_partitions={0, 1}) is False
    assert bp.telemetry.resume_calls == 1
    assert len(broker.get_group_state(group).paused_partitions) == 0


def test_ema_latency_threshold_activates_load_shedding() -> None:
    bp = AdaptiveBackPressureController(
        capacity=100,
        w_commit_ms=85.0,  # 0.6 * 85 = 51.0 ms
        latency_ratio=0.60,
        ema_alpha=0.50,
        initial_ema_latency_ms=10.0,
    )
    # Repeated high Tier-1 latency spikes push L_hat_inf > 51.0 ms
    for _ in range(4):
        bp.observe_tier1_latency(75.0, affected_partitions={2})
    assert bp.ema_latency_ms > 51.0
    assert bp.is_active is True

    # Latency recovers -> EMA decays back <= 51.0 ms and queue empty -> releases
    for _ in range(6):
        bp.observe_tier1_latency(3.0, affected_partitions={2})
    assert bp.ema_latency_ms <= 51.0
    assert bp.is_active is False


def test_consumer_group_rebalance_detection_on_poll_stall() -> None:
    broker = InMemoryKafkaCluster(num_partitions=4)
    broker.register_consumer_group("stalling-group", max_poll_interval_ms=200.0)
    assert broker.heartbeat_poll("stalling-group", 1000.0) is False
    assert broker.heartbeat_poll("stalling-group", 1150.0) is False
    assert broker.heartbeat_poll("stalling-group", 1500.0) is True  # 350ms > 200ms
    assert broker.get_group_state("stalling-group").rebalance_count == 1
