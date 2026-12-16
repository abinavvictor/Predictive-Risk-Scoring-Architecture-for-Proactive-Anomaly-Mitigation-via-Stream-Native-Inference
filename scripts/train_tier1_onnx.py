"""Train, calibrate, export, and microbenchmark the Tier-1 ONNX Fast Scorer (M_fast)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.dataset_generator import generate_replay_corpus, materialize_feature_matrix
from src.evaluation.metrics import compute_latency_compliance
from src.models.tier1_onnx import ONNXTier1Scorer, train_and_export_tier1_onnx
from src.state.rocksdb_store import PartitionedVelocityStateStore


def main() -> None:
    artifacts_dir = ROOT / "artifacts"
    corpus_dir = artifacts_dir / "replay_corpus"
    model_dir = artifacts_dir / "models" / "tier1_onnx"

    print("[1/3] Generating deterministic, SHA-256 hash-locked replay corpus...")
    corpus = generate_replay_corpus(manifest_dir=corpus_dir)

    print("[2/3] Materializing causal multi-horizon velocity features & exporting Tier-1 ONNX...")
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    X_train, y_train, _ = materialize_feature_matrix(corpus.train_events, store)
    X_val, y_val, val_features = materialize_feature_matrix(corpus.val_events, store)

    meta = train_and_export_tier1_onnx(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        output_dir=model_dir,
        seed=42,
        n_members=3,
    )

    print("[3/3] Microbenchmarking ONNX Runtime synchronous latency (< 8 ms p99 target)...")
    scorer = ONNXTier1Scorer(model_dir=model_dir)
    # Warmup ONNX Runtime execution session
    for f in val_features[:50]:
        scorer.score(f)

    latencies = []
    for f in val_features[:1500]:
        t0 = time.perf_counter()
        scorer.score(f)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    lat_stats = compute_latency_compliance(latencies, w_commit_ms=8.0)
    bench_out = {
        "model_metadata": meta,
        "onnx_inference_microbenchmark_1500_events": lat_stats,
    }
    (model_dir / "tier1_latency_microbenchmark.json").write_text(
        json.dumps(bench_out, indent=2), encoding="utf-8"
    )

    print(
        f"Exported ONNX Tier-1 model to {model_dir}\n"
        f"  Val AUPRC={meta['val_auprc']:.4f}, Val ROC-AUC={meta['val_roc_auc']:.4f}\n"
        f"  ONNX Runtime p50={lat_stats['p50_ms']:.3f}ms, p95={lat_stats['p95_ms']:.3f}ms, "
        f"p99={lat_stats['p99_ms']:.3f}ms, max={lat_stats['max_ms']:.3f}ms (target < 8 ms p99)"
    )


if __name__ == "__main__":
    main()
