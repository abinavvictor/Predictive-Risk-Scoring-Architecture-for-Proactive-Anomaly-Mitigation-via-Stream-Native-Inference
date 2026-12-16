# Predictive Risk-Scoring Architecture for Proactive Anomaly Mitigation via Stream-Native Inference ($S_{\text{stream}}$)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-21%20passed-2ea44f)](tests/)
[![ONNX Runtime](https://img.shields.io/badge/Tier--1-ONNX%20Runtime%20p99%200.28ms-005CED)](artifacts/models/tier1_onnx/tier1_latency_microbenchmark.json)
[![Commit Window](https://img.shields.io/badge/W__commit-85ms%20%280%25%20burst%20violations%29-FF6F00)](artifacts/benchmarks/section5_replay_benchmark.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](pyproject.toml)

> Reference implementation, formal verification suite, and reproducible replay evaluation protocol supporting the research paper:
> **"Predictive Risk-Scoring Architecture for Proactive Anomaly Mitigation via Stream-Native Inference"**
> *Elizah Krupa Abhinav Victor Korati* (`github.com/abinavvictor`)
>
> Companion upstream stream-native architecture extending **Sentinel Recover** [1] (`doi:10.5281/zenodo.23159929`) and **QLoRA Domain Induction** [2] (`doi:10.5281/zenodo.23160777`).

Autonomous financial dispute-resolution systems like Sentinel Recover operate reactively—invoked days or weeks after settlement via a chargeback webhook. Moving upstream onto live payment authorization and clearing streams exposes three structural failure modes absent from webhook orchestration: **unbounded tail latency vs. hard `< 100 ms` commit windows**, **state drift across Kafka partition rebalances**, and **non-stationary tail-distribution concept drift (`< 0.5%` prevalence)**.

**`predictive-risk-scoring-stream`** implements the complete **$S_{\text{stream}}$ Dual-Tier Stream-Native Architecture**: a deadline-bounded timed deterministic-stochastic state machine embedded in partitioned Kafka workers, pairing a sub-millisecond ONNX Runtime Tier-1 fast scorer with adaptive back-pressure load shedding (`pause()`/`resume()` hysteresis), RocksDB-aligned $O(1)$ time-bucketed velocity state, and asynchronous Tier-2 neuro-symbolic Auditor escalation.

---

## Transparency Notice (Section 6 Scientific Reporting Alignment)

Consistent with Section 6 of the paper (*Limitations and Current Status*):
- **Production payment-gateway stream benchmarks remain deferred** pending live payment-processor replay access.
- Every metric reported below is generated **reproducibly** from real **ONNX Runtime** inference, real wall-clock deadline timers, and our **SHA-256 hash-locked local synthetic replay corpus** ([`artifacts/replay_corpus/corpus_manifest.json`](artifacts/replay_corpus/corpus_manifest.json)) engineered specifically to validate $S_{\text{stream}}$ formal bounds, $1\times / 5\times / 10\times$ burst stability, rare-tail (`0.483% < 0.5%`) concept drift, and Section 6 threats to validity.

---

## Stream-Native State Machine ($S_{\text{stream}}$) & Dual-Tier Topology

```mermaid
flowchart LR
    v0["v_0: Ingress<br/>tx.auth.inbound<br/>(SHA-256 card_token_hash)"] -->|"Δt ≥ W_commit - δ_io"| sync["F = v_sync_out<br/>tx.verdict.sync<br/>(≤ 85 ms)"]
    v0 -->|"within budget"| vfeat["v_feat: O(1) RocksDB<br/>K-Bucket Velocity Scan<br/>tx.features.enriched (≤ 12 ms)"]
    vfeat -->|"g_budget = 0 OR<br/>BackPressureActive()"| vrule["v_rule: Deterministic Rules R_det<br/>(Acyclic Tree Depth D_max ≤ 5)"]
    vfeat -->|"g_budget = 1"| vfast["v_fast: Tier-1 ONNX M_fast<br/>Interruptible Deadline Timer<br/>(p99 = 0.28 ms)"]
    vfast -->|"σ = (p_risk, u, status)"| vguard["v_guard: Verification Guard g_τ(σ, Δt)<br/>OK ∧ Δt ≤ W_commit-δ_io ∧ p_risk ∈ [0,1]"]
    vguard -->|"g_τ = false"| vrule
    vguard -->|"p_risk ∈ [τ_low, τ_high)<br/>OR u > τ_unc"| vasync["v_async_q: Non-Blocking Enqueue<br/>tx.escalate.async (merchant_id)"]
    vguard -->|"clear ALLOW / HOLD"| sync
    vrule --> sync
    vasync -->|"conservative sync verdict"| sync
    vasync -.->|"Async ≤ 5000 ms"| t2["Tier-2 Neuro-Symbolic Auditor<br/>Sentinel Recover M_agent + v_ver<br/>→ tx.audit.writeback (PostgreSQL)"]
```

---

## Table 1: Kafka Topic Topology, Partitioning Keys, and Latency Budgets

| Topic Name | Partition Key | Guarantees | Budget | Architectural Role | Implementation |
|---|---|---|---|---|---|
| `tx.auth.inbound` | `card_token_hash` | 24h / At-least-once | `0 ms` (Ingress) | Raw payment authorization & clearing events | [`src/streaming/topics.py`](src/streaming/topics.py) |
| `tx.features.enriched` | `card_token_hash` | 6h / Exactly-once | `≤ 12 ms` | Events joined with local RocksDB sliding-window velocity aggregates | [`src/state/rocksdb_store.py`](src/state/rocksdb_store.py) |
| `tx.verdict.sync` | `tx_id` | 7d / Exactly-once | `≤ 85 ms` | Synchronous inline disposition (`ALLOW`, `CHALLENGE`, `HOLD`) | [`src/fsm/stream_fsm.py`](src/fsm/stream_fsm.py) |
| `tx.escalate.async` | `merchant_id` | 30d / At-least-once | `≤ 5000 ms` | Borderline events routed to multi-agent neuro-symbolic Auditor | [`src/models/tier2_auditor.py`](src/models/tier2_auditor.py) |
| `tx.audit.writeback` | `tx_id` | Compacted / EOS | Async | Immutable telemetry & outcome records written to PostgreSQL | [`src/state/repository.py`](src/state/repository.py) |
| `tx.state.velocity.changelog` | `card_token_hash` | Compacted / EOS | Async | Co-partitioned compacted changelog backing local RocksDB stores | [`src/state/rocksdb_store.py`](src/state/rocksdb_store.py) |

---

## Repository Structure Mapped to the Paper

| Paper Section / Artifact | Module Path | Description |
|---|---|---|
| **Section 3.1 & Table 1** | [`src/streaming/topics.py`](src/streaming/topics.py), [`src/streaming/broker.py`](src/streaming/broker.py), [`docker-compose.yml`](docker-compose.yml) | Exact Table 1 Kafka topic registry, SHA-256 cryptographic co-partitioning, consumer-group heartbeat & `max.poll.interval.ms` rebalance tracking, plus KRaft Kafka + Postgres Docker stack |
| **Section 3.1 State Store** | [`src/state/rocksdb_store.py`](src/state/rocksdb_store.py), [`sql/schema.sql`](sql/schema.sql), [`src/state/repository.py`](src/state/repository.py) | Partition-aligned $O(1)$ time-bucketed prefix scans ($\le 24$ buckets/window) for 1m/15m/1h/24h velocity & Haversine geographic velocity, compacted changelog failover, and SQLite/PostgreSQL audit writeback |
| **Section 3.2 Dual-Tier Models** | [`src/models/tier1_onnx.py`](src/models/tier1_onnx.py), [`src/models/tier2_auditor.py`](src/models/tier2_auditor.py) | 3-head Platt-calibrated ONNX Runtime GBDT fast scorer ($p_{\text{risk}}, u$) + asynchronous merchant-keyed neuro-symbolic Tier-2 Auditor with Sentinel Recover $v_{\text{ver}}$ checkpoint |
| **Section 3.3 Back-Pressure** | [`src/streaming/backpressure.py`](src/streaming/backpressure.py) | Bounded ring buffer ($C_{\max}$), EMA Tier-1 latency tracker ($\hat{L}_{\text{inf}}$), `0.8·C_max` / `0.6·W_commit` shedding trigger, and `0.4·C_max` hysteresis Kafka `pause()`/`resume()` |
| **Section 4, Eq. (2)–(3), Alg. 1** | [`src/fsm/guards.py`](src/fsm/guards.py), [`src/fsm/rules.py`](src/fsm/rules.py), [`src/fsm/stream_fsm.py`](src/fsm/stream_fsm.py) | Exact line-by-line Algorithm 1 DAG FSM, $g_{\text{budget}}$, $g_\tau$, finite depth-5 acyclic rule tree $R_{\text{det}}$, interruptible deadline execution, and `UnboundedStreamProcessor` (Baseline 2) |
| **Section 5 Replay Protocol** | [`src/evaluation/dataset_generator.py`](src/evaluation/dataset_generator.py), [`src/evaluation/metrics.py`](src/evaluation/metrics.py), [`src/evaluation/replay_harness.py`](src/evaluation/replay_harness.py) | Hash-locked `< 0.5%` temporal replay corpus, all 4 experimental conditions, $1\times/5\times/10\times$ burst stress tests, bootstrap 95% CIs, paired McNemar's test, and Holm-Bonferroni FWER |
| **Section 6 Validity Studies** | [`src/evaluation/validity_studies.py`](src/evaluation/validity_studies.py) | Empirical evaluation of (i) RocksDB state recovery sensitivity to changelog compaction intervals and (ii) Tier-1 retraining feedback bias (Oracle vs. Censored vs. Naive vs. IPS) |
| **Formal & Integration Tests** | [`tests/`](tests/) | 21 automated tests verifying DAG acyclicity, Lemma 1, Theorem 1 under 300ms hangs/crashes/NaNs, real ONNX export (`< 8 ms` p99), back-pressure hysteresis, and evaluation protocol invariants |

---

## Reproducible Local Replay Benchmark Results

> Full machine-readable reports:
> - Tier-1 ONNX microbenchmark: [`artifacts/models/tier1_onnx/tier1_latency_microbenchmark.json`](artifacts/models/tier1_onnx/tier1_latency_microbenchmark.json)
> - Section 5 replay benchmark: [`artifacts/benchmarks/section5_replay_benchmark.json`](artifacts/benchmarks/section5_replay_benchmark.json)
> - Section 6 validity studies: [`artifacts/benchmarks/section6_validity_studies.json`](artifacts/benchmarks/section6_validity_studies.json)
> - Corpus SHA-256 manifest: [`artifacts/replay_corpus/corpus_manifest.json`](artifacts/replay_corpus/corpus_manifest.json)

### 1. Tier-1 ONNX Runtime Microbenchmark (1,500 Events, CPU Execution Provider)

| Metric | Measured Result | Paper Target (Section 3.2) |
|---|---:|---:|
| ONNX Runtime `p50` latency | **`0.159 ms`** | — |
| ONNX Runtime `p95` latency | **`0.192 ms`** | — |
| ONNX Runtime `p99` latency | **`0.284 ms`** | `< 8.0 ms` |
| ONNX Runtime `max` latency | **`0.399 ms`** | — |
| Validation AUPRC / ROC-AUC (`N = 4,000`) | `0.9742` / `0.9998` | Calibrated $p_{\text{risk}} \in [0, 1]$ |

### 2. Burst-Load Tail Latency & Consumer-Group Rebalance Stability ($W_{\text{commit}} = 85\text{ ms}$)

Under synthetic $1\times, 5\times, 10\times$ throughput bursts with injected downstream model-server tail spikes (`120–190 ms` GC pauses / CPU contention):

| Burst Load | Condition | `p50` (ms) | `p95` (ms) | `p99` (ms) | `max` (ms) | $\mathbb{P}(T_{\text{total}} > W_{\text{commit}})$ | Rebalances | Back-Pressure (`pause`/`shed`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`1x`** (`120ms` spikes) | Baseline 2 (Unbounded) | 0.38 | 0.90 | 121.70 | 122.39 | `2.29%` (`8/350`) | 0 | — |
| **`1x`** (`120ms` spikes) | **Treatment ($S_{\text{stream}}$)** | **0.37** | **1.07** | **2.56** | **33.94** | **`0.00%` (`0/350`)** | **0** | `0` pauses / `0` shed |
| **`5x`** (`150ms` spikes) | Baseline 2 (Unbounded) | 0.58 | 2.08 | 152.34 | 160.25 | `4.57%` (`16/350`) | **5** | — |
| **`5x`** (`150ms` spikes) | **Treatment ($S_{\text{stream}}$)** | **0.56** | **1.58** | **29.46** | **43.27** | **`0.00%` (`0/350`)** | **0** | `12` pauses / `108` shed |
| **`10x`** (`190ms` spikes) | Baseline 2 (Unbounded) | 0.92 | 192.08 | 192.58 | 192.84 | `12.86%` (`45/350`) | **5** | — |
| **`10x`** (`190ms` spikes) | **Treatment ($S_{\text{stream}}$)** | **0.19** | **2.09** | **32.54** | **48.30** | **`0.00%` (`0/350`)** | **0** | `20` pauses / `184` shed |

*Nominal 12,000-event replay latency:* `Tier-1 Only` achieved `p50 = 0.32 ms`, `p99 = 0.58 ms`, `max = 2.21 ms` (`0/12,000` violations). `Treatment (Dual-Tier)` achieved `p50 = 0.32 ms`, `p99 = 0.84 ms`, `p99.9 = 4.12 ms` (with 1 OS/Python GC outlier at `122.3 ms` = `0.0083%`, transparently logged in `section5_replay_benchmark.json`). Tier-2 asynchronous Auditor completed all 44 escalations at `p99 = 0.022 ms` (within the `≤ 5000 ms` Table 1 budget).

### 3. Rare Tail-Distribution Recall (`0.483%` Prevalence) & Pre-Dispute Mitigation Rate

Evaluated across `12,000` held-out chronological events (`6,000` pre-drift + `6,000` post-concept-drift; `58` total chargebacks = **`0.483%`**):

| Experimental Condition | Pre-Dispute Mitigation Rate | Benign FPR | Paired McNemar vs. Baseline 1 ($p_{\text{Holm}}$) | Paired McNemar vs. Tier-1 Hold ($p_{\text{Holm}}$) |
|---|---:|---:|---|---|
| **Baseline 1 (Reactive Sentinel Recover)** | `0.00%` (`0/58`) | `0.00%` | — | — |
| **Ablation (Tier-1 Strict Hold Only)** | `58.62%` (`34/58`) | `3.14%` | $+58.62\text{ pp}$ ($p_{\text{Holm}} = 3.49 \times 10^{-10}$) | — |
| **Treatment ($S_{\text{stream}}$ Dual-Tier)** | **`72.41%` (`42/58`)** | `3.35%` | **`+72.41 pp`** ($p_{\text{Holm}} = 1.82 \times 10^{-12}$) | **`+13.79 pp`** ($p_{\text{Holm}} = 0.0156$, `8` rescued / `0` regressions) |

- **Concept-Drift Stress:** Pre-drift Tier-1 `AUPRC = 0.9051 [0.826, 0.966]` (`Recall@1%FPR = 1.000`) degrades under non-stationary post-concept-drift to `AUPRC = 0.5880 [0.429, 0.746]` (`Recall@1%FPR = 0.710`), demonstrating why static classifiers degrade on emerging adversarial patterns.
- **Per-Category Stratification (`< 0.25%` each):** Dual-Tier lifts `friendly_fraud_borderline` mitigation from `33.3%` $\to$ **`75.0%`** (`+41.7 pp`), `card_testing_burst` from `91.7%` $\to$ **`100.0%`**, and `slow_burn_multi_mcc` from `0.0%` $\to$ **`11.1%`**, while transparently exposing that ultra-camouflaged `merchant_collusion_cluster` events that stay below Tier-1's gray-zone floor require periodic Tier-1 retraining.

### 4. Section 6 Threats-to-Validity Empirical Findings

#### Study (i): Local RocksDB Recovery Time vs. Changelog Compaction Interval (`8,000` Events, `12` Partitions)

| Compaction Policy | Replayed Records (All Partitions) | Obsolete Reclaimed | Full-Cluster Recovery (ms) | Single-Partition Recovery (ms) | Speedup | Exact-Once State Fidelity |
|---|---:|---:|---:|---:|---:|---|
| `no_compaction` | 8,000 | 0 | `101.60 ms` | `8.68 ms` | `1.00×` | **100% (`True`)** |
| `compact_every_4000_events` | 850 | 7,150 | **`16.12 ms`** | `2.30 ms` | **`6.30×`** | **100% (`True`)** |
| `compact_every_1000_events` | 850 | 7,150 | **`16.19 ms`** | **`1.09 ms`** | **`6.27×`** | **100% (`True`)** |
| `compact_every_250_events` | 850 | 7,150 | `87.18 ms` | `1.02 ms` | `1.17×` | **100% (`True`)** |

#### Study (ii): Tier-1 Retraining Feedback Bias Under Tier-2 Holds (`10,000` Retrain Window, `70.7%` Intercept Precision)

| Retraining Regime | Retrain Positives | Post-Drift Eval AUPRC | Post-Drift `Recall@1%FPR` | Post-Drift Brier Score ($\downarrow$) |
|---|---:|---:|---:|---:|
| `oracle_full_labels` *(unbiased upper bound)* | 56 | `0.5788` | `0.6774` | `0.00361` |
| `censored_drop_held` *(selection bias)* | 3 | **`0.0694`** (`-50.9 pp` collapse) | `0.0645` | `0.00490` |
| `naive_assume_held_fraud` *(confirmation bias)* | 78 | `0.5228` | `0.6452` | `0.00563` *(worst calibration)* |
| **`ips_corrected_retraining`** *(15% exploration audit + IPS)* | 9 | **`0.2899`** (`+22.1 pp` vs censored) | **`0.4194`** (`+35.5 pp`) | **`0.00398`** *(near-Oracle calibration)* |

---

## Quickstart

```bash
# Clone & install pinned Python 3.12 environment
git clone https://github.com/abinavvictor/predictive-risk-scoring-stream.git
cd predictive-risk-scoring-stream
uv sync --python 3.12

# Verify all 21 formal-property & integration tests
uv run pytest -v

# Reproduce Tier-1 ONNX export, Section 5 replay benchmark, and Section 6 validity studies
uv run python scripts/train_tier1_onnx.py
uv run python scripts/run_replay_benchmark.py
uv run python scripts/run_validity_studies.py

# Inspect Table 1 Kafka topology or launch live FastAPI telemetry server (http://127.0.0.1:8090/docs)
uv run python main.py topology
uv run python main.py serve

# Optional: spin up live Apache Kafka (KRaft) + Table 1 topics + PostgreSQL 16
docker compose up -d
```

---

## Citation

```bibtex
@article{korati2026streamnative,
  title   = {Predictive Risk-Scoring Architecture for Proactive Anomaly Mitigation via Stream-Native Inference},
  author  = {Korati, Elizah Krupa Abhinav Victor},
  year    = {2026},
  url     = {https://github.com/abinavvictor/predictive-risk-scoring-stream}
}
```
