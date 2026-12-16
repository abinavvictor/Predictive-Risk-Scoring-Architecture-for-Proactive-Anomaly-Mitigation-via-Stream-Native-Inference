"""Section 4.1: Formal Monotonic Deadline Guards and FSM DAG Topology Verification.

Implements:
- Equation (2): Pre-inference budget guard g_budget(Delta_t, L_hat_inf)
- Equation (3): Post-inference deterministic verification guard g_tau(sigma, Delta_t)
- Formal DAG acyclicity check over V = {v_0, v_feat, v_fast, v_guard, v_rule, v_sync_out, v_async_q}
"""

from __future__ import annotations

import math

from src.schema import FSMState, Tier1Output, Tier1Status

# Directed edges E of S_stream = (V, E, Sigma, delta, v_0, F, W_commit)
# Zero backward edges by construction (Theorem 1 Proof).
S_STREAM_DAG_EDGES: dict[FSMState, tuple[FSMState, ...]] = {
    FSMState.V0_INGEST: (FSMState.V_FEAT, FSMState.V_SYNC_OUT),
    FSMState.V_FEAT: (FSMState.V_FAST, FSMState.V_RULE),
    FSMState.V_FAST: (FSMState.V_GUARD,),
    FSMState.V_GUARD: (FSMState.V_RULE, FSMState.V_ASYNC_Q, FSMState.V_SYNC_OUT),
    FSMState.V_RULE: (FSMState.V_SYNC_OUT,),
    FSMState.V_ASYNC_Q: (FSMState.V_SYNC_OUT,),
    FSMState.V_SYNC_OUT: (),
}


def verify_fsm_is_dag(edges: dict[FSMState, tuple[FSMState, ...]] = S_STREAM_DAG_EDGES) -> bool:
    """Verify via 3-color DFS that S_stream has zero cycles / zero backward edges."""
    color: dict[FSMState, int] = {state: 0 for state in FSMState}  # 0=white, 1=gray, 2=black

    def dfs(node: FSMState) -> bool:
        color[node] = 1
        for nxt in edges.get(node, ()):
            if color[nxt] == 1:
                return False  # Back-edge detected
            if color[nxt] == 0 and not dfs(nxt):
                return False
        color[node] = 2
        return True

    for state in FSMState:
        if color[state] == 0 and not dfs(state):
            return False
    return True


def evaluate_g_budget(
    elapsed_ms: float,
    ema_inf_ms: float,
    w_commit_ms: float,
    delta_io_ms: float,
    kappa: float = 1.5,
) -> bool:
    """Section 4.1 Equation (2): Pre-inference temporal budget guard.

        g_budget(Delta_t, L_hat_inf) = I(W_commit - Delta_t - delta_io >= kappa * L_hat_inf)
    """
    remaining_ms = w_commit_ms - elapsed_ms - delta_io_ms
    return remaining_ms >= (kappa * ema_inf_ms)


def evaluate_g_tau(
    sigma: Tier1Output,
    elapsed_ms: float,
    w_commit_ms: float,
    delta_io_ms: float,
) -> bool:
    """Section 4.1 Equation (3): Deterministic post-inference verification guard v_guard.

        g_tau(sigma, Delta_t) = (status == OK) AND (Delta_t <= W_commit - delta_io) AND (p_risk in [0, 1])
    """
    status_ok = sigma.status == Tier1Status.OK
    within_deadline = elapsed_ms <= (w_commit_ms - delta_io_ms)
    prob_valid = (
        isinstance(sigma.p_risk, (int, float))
        and math.isfinite(sigma.p_risk)
        and (0.0 <= sigma.p_risk <= 1.0)
        and isinstance(sigma.u, (int, float))
        and math.isfinite(sigma.u)
        and (0.0 <= sigma.u <= 1.0)
    )
    return bool(status_ok and within_deadline and prob_valid)
