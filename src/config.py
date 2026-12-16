"""Configuration for the S_stream Predictive Risk-Scoring Architecture.

All defaults align directly with Sections 3, 4, and 5 of:
"Predictive Risk-Scoring Architecture for Proactive Anomaly Mitigation via
Stream-Native Inference" (Korati, 2026).
"""

from __future__ import annotations

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StreamConfig(BaseSettings):
    """Formal temporal, back-pressure, escalation, and Kafka topology parameters."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Section 4 & Section 5.1: Hard synchronous commit-window ceiling (ms)
    # Table 1 tx.verdict.sync <= 85 ms (< 100 ms payment-gateway ceiling)
    w_commit_ms: float = Field(default=85.0, gt=0.0, le=100.0)

    # Section 4.1 Eq. (2)-(3): Worst-case serialization and producer-flush bound (ms)
    delta_io_ms: float = Field(default=4.0, ge=0.0)

    # Lemma 1 & Theorem 1: Upper bound on deterministic state transitions outside v_fast (ms)
    epsilon_det_ms: float = Field(default=3.0, gt=0.0)

    # Section 4.1 Eq. (2): Safety factor kappa >= 1.5
    kappa_safety_factor: float = Field(default=1.5, ge=1.5)

    # Section 3.2 & Algorithm 1: Gray-zone risk interval [tau_low, tau_high) & uncertainty threshold
    tau_low: float = Field(default=0.25, ge=0.0, le=1.0)
    tau_high: float = Field(default=0.75, ge=0.0, le=1.0)
    tau_unc: float = Field(default=0.22, ge=0.0, le=1.0)

    # Section 3.3: Adaptive Back-Pressure & Consumer Coordination
    ring_buffer_capacity: int = Field(default=256, ge=8)
    backpressure_high_watermark: float = Field(default=0.80, gt=0.0, le=1.0)
    backpressure_low_watermark: float = Field(default=0.40, ge=0.0, lt=1.0)
    backpressure_latency_ratio: float = Field(default=0.60, gt=0.0, le=1.0)
    ema_alpha: float = Field(default=0.20, gt=0.0, le=1.0)
    initial_ema_latency_ms: float = Field(default=3.5, gt=0.0)

    # Section 3.1: Partition-aligned state store bucket ceiling (Lemma 1: <= K buckets per window)
    max_buckets_per_window: int = Field(default=24, ge=4)

    # Table 1: Kafka topic partitioning & broker configuration
    stream_backend: str = Field(default="embedded")
    kafka_bootstrap_servers: str = Field(default="localhost:9092")
    kafka_consumer_group: str = Field(default="sentinel-stream-risk-workers")
    kafka_partitions: int = Field(default=12, ge=1)
    kafka_max_poll_interval_ms: float = Field(default=300000.0, gt=0.0)

    # Audit persistence (SQLite default, PostgreSQL supported)
    database_url: str = Field(default="sqlite:///stream_audit.db")

    # Section 3.2 & Table 1: Tier-2 asynchronous escalation SLA (<= 5000 ms)
    tier2_auditor_endpoint: str = Field(default="")
    tier2_budget_ms: float = Field(default=5000.0, gt=0.0)

    @model_validator(mode="after")
    def validate_formal_invariants(self) -> "StreamConfig":
        if self.delta_io_ms + self.epsilon_det_ms >= self.w_commit_ms:
            raise ValueError(
                "Formal invariant violated: delta_io_ms + epsilon_det_ms must be < w_commit_ms."
            )
        if not (0.0 <= self.tau_low < self.tau_high <= 1.0):
            raise ValueError("Gray-zone thresholds must satisfy 0 <= tau_low < tau_high <= 1.")
        if self.backpressure_low_watermark >= self.backpressure_high_watermark:
            raise ValueError(
                "Back-pressure hysteresis requires low_watermark < high_watermark."
            )
        return self
