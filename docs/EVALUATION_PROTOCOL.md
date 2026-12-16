# Reproducible Evaluation Protocol & Threats-to-Validity Plan (Sections 5 & 6)

## Transparency & Scope Statement (Section 6 Alignment)

Consistent with Section 6 of the manuscript (*Limitations and Current Status*):
- **Production payment-gateway stream replay benchmarks have NOT been executed** against live payment processor logs and remain deferred pending production replay infrastructure access.
- All empirical numbers saved under [`artifacts/benchmarks/`](../artifacts/benchmarks/) are generated **reproducibly** on a **SHA-256 hash-locked, controlled synthetic payment-stream replay corpus** (`N = 32,000` chronological events: `16,000` train, `4,000` val, `6,000` pre-drift test, `6,000` post-concept-drift test, `0.483%` held-out fraud prevalence) using real **ONNX Runtime** inference and live monotonic wall-clock deadline timers.
- No placeholder or fabricated numbers exist anywhere in this repository; every table in the README maps 1-to-1 to machine-readable JSON outputs produced by `scripts/`.

---

## 1. Section 5.1 Experimental Conditions

| Condition | Description | Module |
|---|---|---|
| **Baseline 1 (Reactive Sentinel Recover)** | Post-hoc chargeback webhook invocation only (`0%` pre-dispute interception) | `replay_harness.py` |
| **Baseline 2 (Unbounded Stream Scoring)** | Naive Kafka consumer invoking $M_{\text{fast}}$ synchronously without $g_\tau$ or `pause()` | `UnboundedStreamProcessor` |
| **Treatment ($S_{\text{stream}}$ Dual-Tier)** | Deadline-bounded FSM ($W_{\text{commit}} = 85\text{ ms}$), Tier-1 ONNX scorer, adaptive back-pressure, Tier-2 async neuro-symbolic Auditor (`tx.escalate.async`) | `StreamNativeRiskProcessor` + `Tier2NeuroSymbolicAuditor` |
| **Ablation (Tier-1 Only)** | $S_{\text{stream}}$ with Tier-1 ONNX scorer + guards, `enable_async_escalation=False` | `StreamNativeRiskProcessor` |

---

## 2. Section 5.2 Metrics & Statistical Plan

1. **Tail-Latency Compliance:**
   - Empirical `p50`, `p95`, `p99`, `p99.9`, `max` end-to-end synchronous latency under nominal and synthetic burst loads ($1\times$, $5\times$, $10\times$ with 120–190 ms injected tail latency spikes).
   - Exact deadline-violation rate $\mathbb{P}(T_{\text{total}} > W_{\text{commit}})$ and consumer-group rebalance count (`max.poll.interval.ms` breach tracking).
2. **Tail-Distribution Anomaly Recall:**
   - `AUPRC` and `Recall@1%FPR` with 2,000-resample stratified bootstrap 95% confidence intervals strictly in $[0, 1]$, evaluated overall, pre-drift, post-concept-drift, and stratified across 5 rare ($<0.25\%$ each) dispute categories.
3. **Pre-Dispute Mitigation Rate:**
   - Paired **McNemar's test** ($\alpha = 0.05$, exact two-sided binomial + Edwards continuity-corrected $\chi^2$) with **Holm-Bonferroni FWER adjustment** across all four pairwise comparisons.

---

## 3. Section 6 Threats-to-Validity Studies

1. **Validity Study (i) — Compaction Interval vs. RocksDB Recovery Time:**
   - Replays 8,000 events into `PartitionedVelocityStateStore` + compacted `tx.state.velocity.changelog` across 4 compaction policies (`no_compaction`, `4000`, `1000`, `250` events).
   - Simulates worker node failure (`wipe_partition`) and measures single-partition and full-cluster recovery latency alongside 100% exact-once state snapshot verification.
2. **Validity Study (ii) — Retraining Feedback Bias under Tier-2 Holds:**
   - Evaluates next-generation Tier-1 retraining across four labeling regimes (`oracle_full_labels`, `censored_drop_held`, `naive_assume_held_fraud`, and `ips_corrected_retraining` with 15% randomized exploration audit + $1/p$ Inverse Propensity Scoring weights) on the held-out post-concept-drift split.

---

## 4. Exact Reproduction Commands

```bash
# 1. Install pinned Python 3.12 environment via uv
uv sync --python 3.12

# 2. Run all 21 formal verification & integration tests
uv run pytest -v

# 3. Train, Platt-calibrate, export & microbenchmark Tier-1 ONNX model
uv run python scripts/train_tier1_onnx.py

# 4. Run full Section 5 replay protocol (4 conditions + 1x/5x/10x burst stress)
uv run python scripts/run_replay_benchmark.py

# 5. Run Section 6 compaction-recovery & feedback-bias studies
uv run python scripts/run_validity_studies.py
```
