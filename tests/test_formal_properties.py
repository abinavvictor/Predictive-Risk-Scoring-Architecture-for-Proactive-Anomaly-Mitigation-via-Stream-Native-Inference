"""Formal Verification Tests for S_stream: DAG Acyclicity, Equations (2)-(3), Lemma 1, and Theorem 1."""

from __future__ import annotations

import math
import time

from src.config import StreamConfig
from src.fsm.guards import (
    S_STREAM_DAG_EDGES,
    evaluate_g_budget,
    evaluate_g_tau,
    verify_fsm_is_dag,
)
from src.fsm.rules import MAX_DECISION_TREE_DEPTH, evaluate_deterministic_rules
from src.fsm.stream_fsm import StreamNativeRiskProcessor
from src.schema import (
    AuthEvent,
    EnrichedFeatureVector,
    FSMState,
    SyncDisposition,
    Tier1Output,
    Tier1Status,
)
from src.state.rocksdb_store import PartitionedVelocityStateStore


class _HangingScorer:
    """Adversarial Tier-1 scorer that hangs far beyond W_commit (300 ms)."""

    def __init__(self, sleep_ms: float = 300.0) -> None:
        self.sleep_ms = sleep_ms

    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        time.sleep(self.sleep_ms / 1000.0)
        return Tier1Output(p_risk=0.9, u=0.05, status=Tier1Status.OK, inference_ms=self.sleep_ms)


class _CrashingScorer:
    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        raise RuntimeError("Simulated ONNX runtime segfault/timeout")


class _CorruptNaNScorer:
    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        return Tier1Output(p_risk=float("nan"), u=0.1, status=Tier1Status.OK, inference_ms=0.5)


class _OutOfRangeScorer:
    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        return Tier1Output(p_risk=1.42, u=0.1, status=Tier1Status.OK, inference_ms=0.5)


def _sample_event(idx: int = 0) -> AuthEvent:
    return AuthEvent(
        tx_id=f"tx_formal_{idx}",
        card_token_hash="card_formal_001",
        merchant_id="mrc_0007",
        mcc="5411",
        amount_usd=125.0,
        event_timestamp=1760000000.0 + idx * 10.0,
        latitude=40.7128,
        longitude=-74.0060,
    )


def test_fsm_state_graph_is_strict_dag_zero_backward_edges() -> None:
    assert verify_fsm_is_dag(S_STREAM_DAG_EDGES) is True
    assert set(S_STREAM_DAG_EDGES.keys()) == set(FSMState)
    # Terminal state v_sync_out has out-degree 0
    assert S_STREAM_DAG_EDGES[FSMState.V_SYNC_OUT] == ()

    # Sanity check: injecting a backward edge v_guard -> v_fast must fail DAG verification
    cyclic = dict(S_STREAM_DAG_EDGES)
    cyclic[FSMState.V_GUARD] = (FSMState.V_FAST,)
    assert verify_fsm_is_dag(cyclic) is False


def test_equation_2_g_budget_truth_table() -> None:
    # W_commit=85, delta_io=4, kappa=1.5 -> remaining = 81 - elapsed
    assert evaluate_g_budget(elapsed_ms=5.0, ema_inf_ms=10.0, w_commit_ms=85.0, delta_io_ms=4.0, kappa=1.5) is True
    # remaining = 11.0 < 1.5 * 10.0 = 15.0 -> False
    assert evaluate_g_budget(elapsed_ms=70.0, ema_inf_ms=10.0, w_commit_ms=85.0, delta_io_ms=4.0, kappa=1.5) is False
    # Exact equality boundary: remaining = 15.0 >= 15.0 -> True
    assert evaluate_g_budget(elapsed_ms=66.0, ema_inf_ms=10.0, w_commit_ms=85.0, delta_io_ms=4.0, kappa=1.5) is True


def test_equation_3_g_tau_truth_table() -> None:
    ok_sig = Tier1Output(p_risk=0.42, u=0.10, status=Tier1Status.OK)
    assert evaluate_g_tau(ok_sig, elapsed_ms=20.0, w_commit_ms=85.0, delta_io_ms=4.0) is True
    # Deadline exceeded: elapsed > W_commit - delta_io
    assert evaluate_g_tau(ok_sig, elapsed_ms=82.0, w_commit_ms=85.0, delta_io_ms=4.0) is False
    # Timeout status
    to_sig = Tier1Output(p_risk=0.42, u=0.10, status=Tier1Status.TIMEOUT)
    assert evaluate_g_tau(to_sig, elapsed_ms=20.0, w_commit_ms=85.0, delta_io_ms=4.0) is False
    # NaN / Inf / out-of-range probability
    for bad_p in (float("nan"), float("inf"), -0.01, 1.01):
        bad_sig = Tier1Output(p_risk=bad_p, u=0.10, status=Tier1Status.OK)
        assert evaluate_g_tau(bad_sig, elapsed_ms=10.0, w_commit_ms=85.0, delta_io_ms=4.0) is False


def test_lemma_1_deterministic_overhead_strictly_bounded() -> None:
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    durations_ms: list[float] = []
    for i in range(200):
        t0 = time.perf_counter()
        feat = store.extract_and_update(_sample_event(i))
        rule_res = evaluate_deterministic_rules(feat)
        ok = evaluate_g_tau(
            Tier1Output(p_risk=0.1, u=0.05, status=Tier1Status.OK),
            elapsed_ms=1.0,
            w_commit_ms=85.0,
            delta_io_ms=4.0,
        )
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
        assert rule_res.depth_traversed <= MAX_DECISION_TREE_DEPTH
        assert ok is True
        assert store.last_scan_buckets <= 24

    # Deterministic overhead eps_det << W_commit (85 ms); p99 should be sub-millisecond
    durations_ms.sort()
    p99 = durations_ms[int(0.99 * len(durations_ms))]
    assert p99 < 3.0


def test_theorem_1_strict_commit_window_under_hanging_scorer() -> None:
    """Theorem 1: Even under a 300ms hanging Tier-1 model, T_total <= W_commit (85ms)."""
    cfg = StreamConfig(w_commit_ms=85.0, delta_io_ms=4.0, epsilon_det_ms=3.0)
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    proc = StreamNativeRiskProcessor(
        config=cfg,
        state_store=store,
        tier1_scorer=_HangingScorer(sleep_ms=300.0),
    )
    try:
        for i in range(10):
            verdict = proc.process_event(_sample_event(i))
            assert verdict.terminal_state == FSMState.V_SYNC_OUT
            assert verdict.deadline_met is True
            assert verdict.elapsed_ms <= cfg.w_commit_ms
            assert FSMState.V_RULE in verdict.state_trace
            assert verdict.disposition in (
                SyncDisposition.ALLOW,
                SyncDisposition.CHALLENGE,
                SyncDisposition.HOLD,
            )
    finally:
        proc.close()


def test_theorem_1_crashing_nan_and_out_of_range_scorers_route_to_v_rule() -> None:
    cfg = StreamConfig(w_commit_ms=85.0)
    for scorer in (_CrashingScorer(), _CorruptNaNScorer(), _OutOfRangeScorer()):
        store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
        proc = StreamNativeRiskProcessor(config=cfg, state_store=store, tier1_scorer=scorer)
        try:
            verdict = proc.process_event(_sample_event(0))
            assert verdict.terminal_state == FSMState.V_SYNC_OUT
            assert verdict.g_tau_passed is False
            assert FSMState.V_RULE in verdict.state_trace
            assert verdict.elapsed_ms <= cfg.w_commit_ms
            assert verdict.deadline_met is True
        finally:
            proc.close()


def test_algorithm_1_lines_1_to_4_pre_feature_deadline_exceeded_emits_default_allow() -> None:
    cfg = StreamConfig(w_commit_ms=85.0, delta_io_ms=4.0)
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    proc = StreamNativeRiskProcessor(
        config=cfg, state_store=store, tier1_scorer=_HangingScorer(sleep_ms=5.0)
    )
    try:
        # Simulate an event already delayed 82 ms in ingress before processing starts
        stale_t0 = time.perf_counter() - 0.082
        verdict = proc.process_event(_sample_event(0), t0_monotonic=stale_t0)
        assert verdict.disposition == SyncDisposition.DEFAULT_ALLOW
        assert verdict.tier1_status == Tier1Status.SKIPPED_PRE_FEATURE_BUDGET
        assert verdict.state_trace == [FSMState.V0_INGEST, FSMState.V_SYNC_OUT]
    finally:
        proc.close()
