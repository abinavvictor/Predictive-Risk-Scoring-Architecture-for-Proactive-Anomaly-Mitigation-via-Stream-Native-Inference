"""Section 4 & Algorithm 1: Deadline-Bounded Stream Event Disposition (S_stream).

Implements Algorithm 1 lines 1-21 verbatim over the DAG state set:
    V = {v_0, v_feat, v_fast, v_guard, v_rule, v_sync_out, v_async_q}
with hardware monotonic wall-clock tracking (time.monotonic), interruptible
deadline-enforced Tier-1 execution, Equation (2) pre-inference budget guard
g_budget, Equation (3) post-inference verification guard g_tau, adaptive
back-pressure load shedding, and non-blocking Tier-2 async escalation.

Also provides UnboundedStreamProcessor for Section 5.1 Baseline 2 comparison.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from src.config import StreamConfig
from src.fsm.guards import evaluate_g_budget, evaluate_g_tau
from src.fsm.rules import evaluate_deterministic_rules, map_score_to_disposition
from src.models.tier1_onnx import Tier1ScorerProtocol
from src.schema import (
    AsyncEscalationEvent,
    AuthEvent,
    EnrichedFeatureVector,
    FSMState,
    SyncDisposition,
    SyncVerdict,
    Tier1Output,
    Tier1Status,
)
from src.state.repository import AuditRepository
from src.state.rocksdb_store import PartitionedVelocityStateStore
from src.streaming.backpressure import AdaptiveBackPressureController
from src.streaming.broker import InMemoryKafkaCluster
from src.streaming.topics import (
    TOPIC_AUDIT_WRITEBACK,
    TOPIC_ESCALATE_ASYNC,
    TOPIC_FEATURES_ENRICHED,
    TOPIC_VERDICT_SYNC,
    cryptographic_partition,
)


def _elapsed_ms(t0_monotonic: float) -> float:
    """High-resolution monotonic hardware clock delta (QueryPerformanceCounter / CLOCK_MONOTONIC)."""
    return (time.perf_counter() - t0_monotonic) * 1000.0


class StreamNativeRiskProcessor:
    """Algorithm 1 implementation of S_stream = (V, E, Sigma, delta, v_0, F, W_commit)."""

    def __init__(
        self,
        config: StreamConfig,
        state_store: PartitionedVelocityStateStore,
        tier1_scorer: Tier1ScorerProtocol,
        backpressure: Optional[AdaptiveBackPressureController] = None,
        broker: Optional[InMemoryKafkaCluster] = None,
        repository: Optional[AuditRepository] = None,
        max_timeout_workers: int = 128,
        enable_async_escalation: bool = True,
    ) -> None:
        self.config = config
        self.state_store = state_store
        self.tier1_scorer = tier1_scorer
        self.broker = broker
        self.repository = repository
        self.enable_async_escalation = enable_async_escalation
        self.backpressure = backpressure or AdaptiveBackPressureController(
            capacity=config.ring_buffer_capacity,
            w_commit_ms=config.w_commit_ms,
            high_watermark=config.backpressure_high_watermark,
            low_watermark=config.backpressure_low_watermark,
            latency_ratio=config.backpressure_latency_ratio,
            ema_alpha=config.ema_alpha,
            initial_ema_latency_ms=config.initial_ema_latency_ms,
        )
        # Daemon thread pool isolates slow/hanging Tier-1 calls from the synchronous stream worker
        self._executor = ThreadPoolExecutor(
            max_workers=max_timeout_workers,
            thread_name_prefix="tier1-timeout",
        )

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _invoke_tier1_with_timeout(
        self,
        features: EnrichedFeatureVector,
        timeout_budget_ms: float,
    ) -> Tier1Output:
        """Algorithm 1 Line 11 & Theorem 1 Proof: Interruptible timer set to B_rem - eps_det.

        Never allows a slow or hanging model server to exceed the remaining synchronous
        commit-window budget.
        """
        effective_timeout_ms = timeout_budget_ms - self.config.epsilon_det_ms
        if effective_timeout_ms <= 0.5:
            return Tier1Output(
                p_risk=0.0,
                u=1.0,
                status=Tier1Status.TIMEOUT,
                inference_ms=0.0,
                error_detail="Zero remaining deadline after epsilon_det reserve.",
            )

        done_event = threading.Event()
        result_box: dict[str, Any] = {}

        def _worker() -> None:
            t_start = time.perf_counter()
            try:
                out = self.tier1_scorer.score(features)
                result_box["output"] = out
            except Exception as exc:  # noqa: BLE001
                result_box["output"] = Tier1Output(
                    p_risk=0.0,
                    u=1.0,
                    status=Tier1Status.ERROR,
                    inference_ms=_elapsed_ms(t_start),
                    error_detail=str(exc),
                )
            finally:
                done_event.set()

        t_call = time.perf_counter()
        self._executor.submit(_worker)

        # Account for OS timer-tick & GIL wakeup quantization (Windows default ~15.6ms
        # tick + burst contention margin vs Linux ~1-2ms) and cap single-call wait to
        # preserve generous deterministic headroom before W_commit (Tier-1 SLA < 8ms).
        os_jitter_ms = 24.0 if (sys.platform == "win32" and effective_timeout_ms > 34.0) else 2.0
        adaptive_cap_ms = max(22.0, 4.0 * self.config.kappa_safety_factor * self.backpressure.ema_latency_ms)
        bounded_wait_ms = min(effective_timeout_ms - os_jitter_ms, adaptive_cap_ms)
        wait_sec = max(0.0005, bounded_wait_ms / 1000.0)
        finished = done_event.wait(timeout=wait_sec)
        call_elapsed_ms = _elapsed_ms(t_call)

        if not finished:
            return Tier1Output(
                p_risk=0.0,
                u=1.0,
                status=Tier1Status.TIMEOUT,
                inference_ms=round(call_elapsed_ms, 4),
                error_detail=f"Tier-1 deadline expired at {call_elapsed_ms:.2f}ms (budget {effective_timeout_ms:.2f}ms)",
            )

        return result_box["output"]

    def _emit_sync(
        self,
        event: AuthEvent,
        partition_id: int,
        disposition: SyncDisposition,
        t0_monotonic: float,
        path_taken: str,
        state_trace: list[FSMState],
        tier1_status: Tier1Status,
        g_budget_passed: bool,
        g_tau_passed: bool,
        backpressure_active: bool,
        escalated_async: bool = False,
        p_risk: Optional[float] = None,
        u: Optional[float] = None,
        rule_triggered: Optional[str] = None,
        features: Optional[EnrichedFeatureVector] = None,
    ) -> SyncVerdict:
        """Terminal state v_sync_out: publish tx.verdict.sync and tx.audit.writeback."""
        state_trace.append(FSMState.V_SYNC_OUT)
        total_ms = _elapsed_ms(t0_monotonic)
        verdict = SyncVerdict(
            tx_id=event.tx_id,
            card_token_hash=event.card_token_hash,
            merchant_id=event.merchant_id,
            partition_id=partition_id,
            disposition=disposition,
            terminal_state=FSMState.V_SYNC_OUT,
            path_taken=path_taken,
            p_risk=p_risk,
            u=u,
            tier1_status=tier1_status,
            g_budget_passed=g_budget_passed,
            g_tau_passed=g_tau_passed,
            backpressure_active=backpressure_active,
            escalated_async=escalated_async,
            rule_triggered=rule_triggered,
            elapsed_ms=round(total_ms, 4),
            w_commit_ms=self.config.w_commit_ms,
            deadline_met=(total_ms <= self.config.w_commit_ms),
            state_trace=state_trace,
        )

        if self.broker is not None:
            self.broker.produce(
                topic=TOPIC_VERDICT_SYNC.name,
                key=event.tx_id,
                value=verdict,
                timestamp_ms=event.event_timestamp * 1000.0,
            )
            self.broker.produce(
                topic=TOPIC_AUDIT_WRITEBACK.name,
                key=event.tx_id,
                value={"type": "sync_verdict", "payload": verdict.model_dump()},
                timestamp_ms=event.event_timestamp * 1000.0,
            )

        if self.repository is not None:
            self.repository.record_sync_verdict(verdict, features=features)

        return verdict

    def process_event(
        self,
        event: AuthEvent,
        t0_monotonic: Optional[float] = None,
    ) -> SyncVerdict:
        """Execute Algorithm 1 (lines 1-21) for a single ingested transaction event e."""
        t0 = time.perf_counter() if t0_monotonic is None else t0_monotonic
        partition_id = cryptographic_partition(event.card_token_hash, self.config.kafka_partitions)
        trace: list[FSMState] = [FSMState.V0_INGEST]

        # Lines 1-4: Immediate ingress budget check before state lookup
        dt_ms = _elapsed_ms(t0)
        if dt_ms >= (self.config.w_commit_ms - self.config.delta_io_ms):
            return self._emit_sync(
                event=event,
                partition_id=partition_id,
                disposition=SyncDisposition.DEFAULT_ALLOW,
                t0_monotonic=t0,
                path_taken="PRE_FEAT_DEADLINE_EXCEEDED->DEFAULT_ALLOW",
                state_trace=trace,
                tier1_status=Tier1Status.SKIPPED_PRE_FEATURE_BUDGET,
                g_budget_passed=False,
                g_tau_passed=False,
                backpressure_active=self.backpressure.is_active,
            )

        # Line 5: v_feat -> O(1) bounded prefix scan over local RocksDB state store
        trace.append(FSMState.V_FEAT)
        x = self.state_store.extract_and_update(event)
        if self.broker is not None:
            self.broker.produce(
                topic=TOPIC_FEATURES_ENRICHED.name,
                key=event.card_token_hash,
                value=x,
                timestamp_ms=event.event_timestamp * 1000.0,
            )

        # Lines 6-10: Pre-inference budget guard g_budget (Eq. 2) & back-pressure load shedding
        dt_ms = _elapsed_ms(t0)
        bp_active = self.backpressure.is_active
        g_budget_ok = evaluate_g_budget(
            elapsed_ms=dt_ms,
            ema_inf_ms=self.backpressure.ema_latency_ms,
            w_commit_ms=self.config.w_commit_ms,
            delta_io_ms=self.config.delta_io_ms,
            kappa=self.config.kappa_safety_factor,
        )
        if (not g_budget_ok) or bp_active:
            trace.append(FSMState.V_RULE)
            if bp_active:
                self.backpressure.record_shed_event()
            rule_res = evaluate_deterministic_rules(x)
            return self._emit_sync(
                event=event,
                partition_id=partition_id,
                disposition=rule_res.disposition,
                t0_monotonic=t0,
                path_taken=(
                    "BACKPRESSURE_LOAD_SHED->V_RULE"
                    if bp_active
                    else "BUDGET_GUARD_BYPASS->V_RULE"
                ),
                state_trace=trace,
                tier1_status=(
                    Tier1Status.SKIPPED_BACKPRESSURE
                    if bp_active
                    else Tier1Status.SKIPPED_BUDGET
                ),
                g_budget_passed=g_budget_ok,
                g_tau_passed=False,
                backpressure_active=bp_active,
                rule_triggered=rule_res.rule_id,
                features=x,
            )

        # Line 11: v_fast -> InvokeTier1WithTimeout(M_fast, x, W_commit - Delta_t - delta_io)
        trace.append(FSMState.V_FAST)
        remaining_for_tier1 = self.config.w_commit_ms - dt_ms - self.config.delta_io_ms
        sigma = self._invoke_tier1_with_timeout(x, remaining_for_tier1)

        # Update EMA latency tracker L_hat_inf (Section 3.3)
        self.backpressure.observe_tier1_latency(
            sigma.inference_ms if sigma.inference_ms > 0.0 else remaining_for_tier1,
            affected_partitions={partition_id},
        )

        # Lines 12-16: v_guard -> Deterministic verification guard g_tau(sigma, Delta_t) (Eq. 3)
        trace.append(FSMState.V_GUARD)
        dt_ms = _elapsed_ms(t0)
        g_tau_ok = evaluate_g_tau(
            sigma=sigma,
            elapsed_ms=dt_ms,
            w_commit_ms=self.config.w_commit_ms,
            delta_io_ms=self.config.delta_io_ms,
        )
        if not g_tau_ok:
            trace.append(FSMState.V_RULE)
            rule_res = evaluate_deterministic_rules(x)
            return self._emit_sync(
                event=event,
                partition_id=partition_id,
                disposition=rule_res.disposition,
                t0_monotonic=t0,
                path_taken=f"GUARD_FALLBACK({sigma.status.value})->V_RULE",
                state_trace=trace,
                tier1_status=sigma.status,
                g_budget_passed=True,
                g_tau_passed=False,
                backpressure_active=self.backpressure.is_active,
                rule_triggered=rule_res.rule_id,
                features=x,
            )

        # Line 17: MapScoreToDisposition(sigma.p_risk, sigma.u, R_det)
        disposition, reason = map_score_to_disposition(sigma.p_risk, sigma.u, x, self.config)

        # Lines 18-20: Non-blocking asynchronous Tier-2 escalation for gray-zone / high-uncertainty events
        escalated = False
        in_gray_zone = self.config.tau_low <= sigma.p_risk < self.config.tau_high
        high_uncertainty = sigma.u > self.config.tau_unc
        if self.enable_async_escalation and (in_gray_zone or high_uncertainty):
            trace.append(FSMState.V_ASYNC_Q)
            escalated = True
            if self.broker is not None:
                esc_payload = AsyncEscalationEvent(
                    tx_id=event.tx_id,
                    merchant_id=event.merchant_id,
                    card_token_hash=event.card_token_hash,
                    event=event,
                    features=x,
                    tier1_output=sigma,
                    sync_disposition=disposition,
                    enqueued_at_monotonic=time.perf_counter(),
                )
                self.broker.produce(
                    topic=TOPIC_ESCALATE_ASYNC.name,
                    key=event.merchant_id,
                    value=esc_payload,
                    timestamp_ms=event.event_timestamp * 1000.0,
                )

        # Line 21: EmitSync(y, e.id)
        return self._emit_sync(
            event=event,
            partition_id=partition_id,
            disposition=disposition,
            t0_monotonic=t0,
            path_taken="TIER1_ESCALATED_ASYNC" if escalated else "TIER1_DIRECT",
            state_trace=trace,
            tier1_status=sigma.status,
            g_budget_passed=True,
            g_tau_passed=True,
            backpressure_active=self.backpressure.is_active,
            escalated_async=escalated,
            p_risk=sigma.p_risk,
            u=sigma.u,
            rule_triggered=reason,
            features=x,
        )


class UnboundedStreamProcessor:
    """Section 5.1 Baseline 2: Naive synchronous Kafka consumer without g_tau or pause().

    Invokes M_fast synchronously inline on the consumer thread with no deadline guard
    and no adaptive back-pressure shedding, demonstrating unbounded tail latency and
    consumer-group session timeout rebalances under latency spikes / bursts.
    """

    def __init__(
        self,
        config: StreamConfig,
        state_store: PartitionedVelocityStateStore,
        tier1_scorer: Tier1ScorerProtocol,
        broker: Optional[InMemoryKafkaCluster] = None,
    ) -> None:
        self.config = config
        self.state_store = state_store
        self.tier1_scorer = tier1_scorer
        self.broker = broker

    def process_event(
        self,
        event: AuthEvent,
        t0_monotonic: Optional[float] = None,
    ) -> SyncVerdict:
        t0 = time.perf_counter() if t0_monotonic is None else t0_monotonic
        partition_id = cryptographic_partition(event.card_token_hash, self.config.kafka_partitions)
        x = self.state_store.extract_and_update(event)

        try:
            sigma = self.tier1_scorer.score(x)
            if sigma.p_risk != sigma.p_risk or not (0.0 <= sigma.p_risk <= 1.0):
                disp = SyncDisposition.DEFAULT_ALLOW
                status = Tier1Status.ERROR
                p_val = None
                u_val = None
            else:
                disp, _ = map_score_to_disposition(sigma.p_risk, sigma.u, x, self.config)
                status = sigma.status
                p_val = sigma.p_risk
                u_val = sigma.u
        except Exception:  # noqa: BLE001
            disp = SyncDisposition.DEFAULT_ALLOW
            status = Tier1Status.ERROR
            p_val = None
            u_val = None

        elapsed_ms = _elapsed_ms(t0)
        return SyncVerdict(
            tx_id=event.tx_id,
            card_token_hash=event.card_token_hash,
            merchant_id=event.merchant_id,
            partition_id=partition_id,
            disposition=disp,
            terminal_state=FSMState.V_SYNC_OUT,
            path_taken="UNBOUNDED_SYNC_BASELINE",
            p_risk=p_val,
            u=u_val,
            tier1_status=status,
            g_budget_passed=True,
            g_tau_passed=False,
            backpressure_active=False,
            escalated_async=False,
            elapsed_ms=round(elapsed_ms, 4),
            w_commit_ms=self.config.w_commit_ms,
            deadline_met=(elapsed_ms <= self.config.w_commit_ms),
            state_trace=[FSMState.V0_INGEST, FSMState.V_FEAT, FSMState.V_FAST, FSMState.V_SYNC_OUT],
        )
