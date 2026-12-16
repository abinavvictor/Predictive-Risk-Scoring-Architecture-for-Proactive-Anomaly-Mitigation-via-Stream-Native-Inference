"""Execute the full Section 5 Deterministic Replay Evaluation Protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import StreamConfig
from src.evaluation.dataset_generator import generate_replay_corpus
from src.evaluation.replay_harness import run_full_replay_evaluation
from src.models.tier1_onnx import ONNXTier1Scorer


def main() -> None:
    artifacts_dir = ROOT / "artifacts"
    corpus_dir = artifacts_dir / "replay_corpus"
    model_dir = artifacts_dir / "models" / "tier1_onnx"
    bench_path = artifacts_dir / "benchmarks" / "section5_replay_benchmark.json"

    if not (model_dir / "tier1_metadata.json").exists():
        raise FileNotFoundError(
            "Tier-1 ONNX model not found. Run `python scripts/train_tier1_onnx.py` first."
        )

    config = StreamConfig()
    corpus = generate_replay_corpus(manifest_dir=corpus_dir)
    scorer = ONNXTier1Scorer(model_dir=model_dir)

    print("Running Section 5 Replay Evaluation Protocol (4 conditions + 1x/5x/10x bursts)...")
    report = run_full_replay_evaluation(
        corpus=corpus,
        onnx_scorer=scorer,
        config=config,
        output_path=bench_path,
        n_bootstrap=2000,
    )

    print(f"\nSaved complete replay report to {bench_path}")
    print(json.dumps(
        {
            "eval_corpus_summary": report["eval_corpus_summary"],
            "nominal_sync_p99_ms": report["nominal_latency_compliance"]["treatment_dual_tier_sync_ms"]["p99_ms"],
            "burst_10x_baseline2_violations": report["burst_load_stress_tests"]["10x"]["baseline2_unbounded"]["latency"]["deadline_violation_rate"],
            "burst_10x_sstream_violations": report["burst_load_stress_tests"]["10x"]["treatment_sstream"]["latency"]["deadline_violation_rate"],
            "burst_10x_baseline2_rebalances": report["burst_load_stress_tests"]["10x"]["baseline2_unbounded"]["consumer_group_rebalances"],
            "burst_10x_sstream_rebalances": report["burst_load_stress_tests"]["10x"]["treatment_sstream"]["consumer_group_rebalances"],
            "post_drift_tier1_auprc": report["tail_distribution_anomaly_recall"]["post_concept_drift_split"]["ablation_tier1_only"]["auprc"],
            "post_drift_dual_auprc": report["tail_distribution_anomaly_recall"]["post_concept_drift_split"]["treatment_dual_tier"]["auprc"],
            "mitigation_rates": {
                "baseline1_reactive": report["pre_dispute_mitigation_and_friction"]["baseline1_reactive_mitigation_rate"],
                "ablation_tier1_hold": report["pre_dispute_mitigation_and_friction"]["ablation_tier1_strict_hold_mitigation_rate"],
                "treatment_dual_tier": report["pre_dispute_mitigation_and_friction"]["treatment_dual_tier_mitigation_rate"],
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
