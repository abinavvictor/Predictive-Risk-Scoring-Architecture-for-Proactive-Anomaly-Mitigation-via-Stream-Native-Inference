"""Section 3.3: Adaptive Back-Pressure and Consumer Coordination.

Implements:
- Bounded ring buffer of capacity C_max
- Exponential moving average (EMA) tracker of Tier-1 inference latency L_hat_inf
- Load shedding trigger when queue_depth > 0.8 * C_max OR L_hat_inf > 0.6 * W_commit
- Kafka partition pause() / resume() with hysteresis release below 0.4 * C_max
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Generic, Optional, TypeVar

T = TypeVar("T")


class BoundedRingBuffer(Generic[T]):
    """Fixed-capacity bounded ring buffer (capacity C_max) for worker ingress coordination."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Ring buffer capacity C_max must be positive.")
        self._capacity = capacity
        self._buf: deque[T] = deque(maxlen=capacity)
        self._lock = Lock()
        self._dropped_overflow = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    @property
    def occupancy_ratio(self) -> float:
        return len(self) / float(self._capacity)

    @property
    def dropped_overflow(self) -> int:
        return self._dropped_overflow

    def try_push(self, item: T) -> bool:
        """Non-blocking push; returns False if buffer is full (never stalls poll loop)."""
        with self._lock:
            if len(self._buf) >= self._capacity:
                self._dropped_overflow += 1
                return False
            self._buf.append(item)
            return True

    def pop(self) -> Optional[T]:
        with self._lock:
            if not self._buf:
                return None
            return self._buf.popleft()

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


@dataclass
class BackPressureTelemetry:
    """Observable back-pressure state transitions and counters."""

    active: bool = False
    shed_events: int = 0
    pause_calls: int = 0
    resume_calls: int = 0
    peak_queue_depth: int = 0
    peak_ema_latency_ms: float = 0.0
    paused_partitions: set[int] = field(default_factory=set)


class AdaptiveBackPressureController:
    """Adaptive back-pressure and Kafka partition pause/resume controller (Section 3.3).

    Triggers deterministic load shedding + Kafka pause() when:
        queue_depth > high_watermark * C_max (default 0.8 * C_max)
        OR L_hat_inf > latency_ratio * W_commit (default 0.6 * W_commit)

    Releases load shedding + calls Kafka resume() when:
        queue_depth < low_watermark * C_max (default 0.4 * C_max)
        AND L_hat_inf <= latency_ratio * W_commit
    """

    def __init__(
        self,
        capacity: int = 256,
        w_commit_ms: float = 85.0,
        high_watermark: float = 0.80,
        low_watermark: float = 0.40,
        latency_ratio: float = 0.60,
        ema_alpha: float = 0.20,
        initial_ema_latency_ms: float = 3.5,
        on_pause: Optional[Callable[[set[int]], None]] = None,
        on_resume: Optional[Callable[[set[int]], None]] = None,
    ) -> None:
        self.ring_buffer: BoundedRingBuffer[Any] = BoundedRingBuffer(capacity=capacity)
        self.w_commit_ms = w_commit_ms
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark
        self.latency_ratio = latency_ratio
        self.ema_alpha = ema_alpha
        self._ema_latency_ms = initial_ema_latency_ms
        self._on_pause = on_pause
        self._on_resume = on_resume
        self.telemetry = BackPressureTelemetry(peak_ema_latency_ms=initial_ema_latency_ms)
        self._lock = Lock()

    @property
    def ema_latency_ms(self) -> float:
        """Current exponential moving average L_hat_inf of Tier-1 inference latency (ms)."""
        with self._lock:
            return self._ema_latency_ms

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.telemetry.active

    def observe_tier1_latency(self, latency_ms: float, affected_partitions: Optional[set[int]] = None) -> bool:
        """Update EMA L_hat_inf and re-evaluate back-pressure state."""
        with self._lock:
            self._ema_latency_ms = (
                self.ema_alpha * latency_ms + (1.0 - self.ema_alpha) * self._ema_latency_ms
            )
            if self._ema_latency_ms > self.telemetry.peak_ema_latency_ms:
                self.telemetry.peak_ema_latency_ms = self._ema_latency_ms
        return self.evaluate(queue_depth=len(self.ring_buffer), affected_partitions=affected_partitions)

    def evaluate(
        self,
        queue_depth: Optional[int] = None,
        affected_partitions: Optional[set[int]] = None,
    ) -> bool:
        """Evaluate Section 3.3 thresholds and execute pause()/resume() transitions."""
        depth = len(self.ring_buffer) if queue_depth is None else queue_depth
        partitions = affected_partitions if affected_partitions is not None else {0}
        pause_cb: Optional[Callable[[set[int]], None]] = None
        resume_cb: Optional[Callable[[set[int]], None]] = None
        to_pause: set[int] = set()
        to_resume: set[int] = set()

        with self._lock:
            if depth > self.telemetry.peak_queue_depth:
                self.telemetry.peak_queue_depth = depth

            high_depth_threshold = self.high_watermark * self.ring_buffer.capacity
            low_depth_threshold = self.low_watermark * self.ring_buffer.capacity
            latency_threshold = self.latency_ratio * self.w_commit_ms

            should_shed = (depth > high_depth_threshold) or (
                self._ema_latency_ms > latency_threshold
            )
            can_release = (depth < low_depth_threshold) and (
                self._ema_latency_ms <= latency_threshold
            )

            if not self.telemetry.active and should_shed:
                self.telemetry.active = True
                self.telemetry.pause_calls += 1
                self.telemetry.paused_partitions.update(partitions)
                to_pause = set(partitions)
                pause_cb = self._on_pause
            elif self.telemetry.active and can_release:
                self.telemetry.active = False
                self.telemetry.resume_calls += 1
                to_resume = set(self.telemetry.paused_partitions or partitions)
                self.telemetry.paused_partitions.clear()
                resume_cb = self._on_resume

            active_now = self.telemetry.active

        if pause_cb is not None and to_pause:
            pause_cb(to_pause)
        if resume_cb is not None and to_resume:
            resume_cb(to_resume)

        return active_now

    def record_shed_event(self) -> None:
        with self._lock:
            self.telemetry.shed_events += 1
