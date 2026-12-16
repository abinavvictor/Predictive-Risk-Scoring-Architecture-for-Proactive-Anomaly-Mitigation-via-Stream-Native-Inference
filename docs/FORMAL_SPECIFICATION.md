# Formal Specification & Code Traceability — $S_{\text{stream}}$

This document maps every formal definition, transition guard, lemma, theorem, and algorithm in *"Predictive Risk-Scoring Architecture for Proactive Anomaly Mitigation via Stream-Native Inference"* (Korati, 2026) directly to its executable code and automated verification test.

---

## 1. Timed Deterministic-Stochastic State Machine ($S_{\text{stream}}$)

$$S_{\text{stream}} = (V, E, \Sigma, \delta, v_0, F, W_{\text{commit}})$$

| Formal Symbol | Definition | Implementation Reference |
|---|---|---|
| $V$ | $\{v_0, v_{\text{feat}}, v_{\text{fast}}, v_{\text{guard}}, v_{\text{rule}}, v_{\text{sync\_out}}, v_{\text{async\_q}}\}$ | `FSMState` in [`src/schema.py`](../src/schema.py) |
| $E$ | Directed acyclic transition graph (zero backward edges) | `S_STREAM_DAG_EDGES` in [`src/fsm/guards.py`](../src/fsm/guards.py) |
| $v_0$ | Event ingestion with hardware monotonic entry timestamp $t_0$ | `StreamNativeRiskProcessor.process_event` in [`src/fsm/stream_fsm.py`](../src/fsm/stream_fsm.py) |
| $F$ | $\{v_{\text{sync\_out}}\}$ terminal synchronous emission state | `_emit_sync` in [`src/fsm/stream_fsm.py`](../src/fsm/stream_fsm.py) |
| $W_{\text{commit}}$ | Hard latency ceiling ($85\text{ ms} < 100\text{ ms}$ gateway window) | `StreamConfig.w_commit_ms` in [`src/config.py`](../src/config.py) |

### DAG Acyclicity Verification
`verify_fsm_is_dag()` performs a 3-color DFS over `S_STREAM_DAG_EDGES` and confirms zero cycles / zero backward edges (`tests/test_formal_properties.py::test_fsm_state_graph_is_strict_dag_zero_backward_edges`).

---

## 2. Monotonic Deadline Guards (Section 4.1)

Let $\Delta t = t_{\text{now}} - t_0$ be elapsed monotonic wall-clock time (`time.perf_counter()`), $\delta_{\text{io}}$ be the worst-case serialization and producer-flush bound (`4.0 ms`), $\epsilon_{\text{det}}$ be the deterministic overhead reserve (`3.0 ms`), and $\kappa \ge 1.5$ be the safety multiplier.

### Equation (2): Pre-Inference Budget Guard
$$g_{\text{budget}}(\Delta t, \hat{L}_{\text{inf}}) = \mathbb{I}\!\left(W_{\text{commit}} - \Delta t - \delta_{\text{io}} \ge \kappa \cdot \hat{L}_{\text{inf}}\right)$$

- **Code:** `evaluate_g_budget()` in [`src/fsm/guards.py`](../src/fsm/guards.py)
- **Behavior:** If $g_{\text{budget}} = 0$ or `BackPressureActive()` holds, $S_{\text{stream}}$ bypasses $v_{\text{fast}}$ entirely and transitions directly to deterministic rule fallback $v_{\text{rule}}$.
- **Verification:** `tests/test_formal_properties.py::test_equation_2_g_budget_truth_table`

### Equation (3): Deterministic Post-Inference Verification Guard ($v_{\text{guard}}$)
$$g_\tau(\sigma, \Delta t) = (\text{status} = \text{OK}) \wedge (\Delta t \le W_{\text{commit}} - \delta_{\text{io}}) \wedge (p_{\text{risk}} \in [0, 1])$$

- **Code:** `evaluate_g_tau()` in [`src/fsm/guards.py`](../src/fsm/guards.py) (enforcing `math.isfinite` on both $p_{\text{risk}}$ and $u$ to reject `NaN`/`Inf` outputs).
- **Verification:** `tests/test_formal_properties.py::test_equation_3_g_tau_truth_table`

---

## 3. Lemma 1 & Theorem 1 Proof Traceability (Section 4.2)

### Lemma 1 (Bounded Deterministic Transition Overhead)
> Every deterministic state transition in $S_{\text{stream}}$ outside $v_{\text{fast}}$ executes in bounded constant time $T_{\text{det}} \le \epsilon_{\text{det}}$, where $\epsilon_{\text{det}} \ll W_{\text{commit}}$.

- **RocksDB Prefix Scan Bound:** `PartitionedVelocityStateStore` caps window buckets at $K \le 24$ (`1m: 12x5s`, `15m: 15x60s`, `1h: 12x300s`, `24h: 24x3600s`), verified by `store.last_scan_buckets <= 24`.
- **Finite Acyclic Rule Tree:** `evaluate_deterministic_rules()` in [`src/fsm/rules.py`](../src/fsm/rules.py) has strict maximum depth $D_{\max} = 5$, zero loops, and zero external I/O.
- **Verification:** `tests/test_formal_properties.py::test_lemma_1_deterministic_overhead_strictly_bounded` confirms empirical p99 deterministic overhead $< 3.0\text{ ms} \ll 85\text{ ms}$.

### Theorem 1 (Strict Commit-Window Termination)
> For any transaction event $e$ ingested at $t_0$ and any underlying Tier-1 scoring model $M_{\text{fast}}$ (including models exhibiting arbitrary tail latency or timeout failures), Algorithm 1 is guaranteed to reach the terminal synchronous state $v_{\text{sync\_out}}$ within total elapsed time $T_{\text{total}} \le W_{\text{commit}}$.

- **Implementation:** `StreamNativeRiskProcessor._invoke_tier1_with_timeout()` wraps $M_{\text{fast}}$ in an isolated worker pool with an interruptible timer bounded strictly by $B_{\text{rem}} - \epsilon_{\text{det}} - \delta_{\text{os\_jitter}}$. Upon expiration or exception, execution immediately enters $v_{\text{guard}} \to v_{\text{rule}} \to v_{\text{sync\_out}}$.
- **Verification:**
  - `tests/test_formal_properties.py::test_theorem_1_strict_commit_window_under_hanging_scorer` (300 ms hanging model terminated $\le 85\text{ ms}$)
  - `tests/test_formal_properties.py::test_theorem_1_crashing_nan_and_out_of_range_scorers_route_to_v_rule`
  - `tests/test_evaluation_protocol.py::test_end_to_end_replay_harness_and_validity_studies_smoke` (`0.0%` deadline violations across $1\times, 5\times, 10\times$ burst loads with 120–190 ms injected spikes)

---

## 4. Adaptive Back-Pressure Hysteresis (Section 3.3)

- **Trigger:** $\text{queue\_depth} > 0.8 C_{\max}$ **OR** $\hat{L}_{\text{inf}} > 0.6 W_{\text{commit}}$ $\implies$ activate deterministic load shedding + call Kafka `pause()` on affected partitions.
- **Release:** $\text{queue\_depth} < 0.4 C_{\max}$ **AND** $\hat{L}_{\text{inf}} \le 0.6 W_{\text{commit}}$ $\implies$ call Kafka `resume()` on paused partitions.
- **Code:** `AdaptiveBackPressureController` in [`src/streaming/backpressure.py`](../src/streaming/backpressure.py).
- **Verification:** `tests/test_backpressure.py` (4 unit tests covering ring buffer overflow, 0.8/0.4 hysteresis without flapping, EMA latency trigger, and consumer-group rebalance prevention).
