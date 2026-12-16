"""Tests for Section 5 Evaluation Protocol, Statistical Tests, and Section 6 Validity Studies."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import StreamConfig
from src.evaluation.dataset_generator import generate_replay_corpus, materialize_feature_matrix
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_latency_compliance,
    holm_bonferroni_adjust,
    paired_mcnemar_test,
)
from src.evaluation.replay_harness import run_full_replay_evaluation
from src.evaluation.validity_studies import run_all_validity_studies
from src.models.tier1_onnx import ONNXTier1Scorer, train_and_export_tier1_onnx
from src.state.rocksdb_store import PartitionedVelocityStateStore


def test_replay_corpus_sha256_determinism_and_rare_tail_prevalence() -> None:
    c1 = generate_replay_corpus(
        n_train=2000, n_val=600, n_test_pre_drift=600, n_test_post_drift=600, seed=101
    )
    c2 = generate_replay_corpus(
        n_train=2000, n_val=600, n_test_pre_drift=600, n_test_post_drift=600, seed=101
    )
    assert c1.manifest["splits"]["test_post_drift"]["sha256"] == c2.manifest["splits"]["test_post_drift"]["sha256"]
    # Verify < 0.5% base rate target is respected (accounting for small-sample Poisson variance)
    assert c1.manifest["splits"]["train"]["prevalence"] < 0.015
    assert c1.manifest["splits"]["test_post_drift"]["positives"] > 0


def test_statistical_metrics_mcnemar_and_holm_bonferroni() -> None:
    lat = compute_latency_compliance([1.0, 2.0, 3.0, 90.0], w_commit_ms=85.0)
    assert lat["deadline_violations"] == 1
    assert lat["deadline_violation_rate"] == 0.25

    y = np.array([0] * 190 + [1] * 10)
    scores = np.concatenate([np.linspace(0.01, 0.30, 190), np.linspace(0.60, 0.99, 10)])
    cls_metrics = compute_classification_metrics(y, scores, n_bootstrap=200, seed=7)
    assert cls_metrics["auprc"] > 0.99
    assert cls_metrics["recall_at_1pct_fpr"] == 1.0
    assert 0.0 <= cls_metrics["auprc_ci95"][0] <= cls_metrics["auprc_ci95"][1] <= 1.0

    # Paired McNemar: A detects 28/30, B detects 8/30 -> highly significant
    det_a = [True] * 28 + [False] * 2
    det_b = [True] * 8 + [False] * 22
    mc = paired_mcnemar_test(det_a, det_b, alpha=0.05)
    assert mc["significant_at_alpha"] is True
    assert mc["exact_p_value"] < 1e-4

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.20])
    assert adj[0] == 0.003
    assert adj[1] == 0.08
    assert adj[2] == 0.20


def test_end_to_end_replay_harness_and_validity_studies_smoke(tmp_path: Path) -> None:
    corpus = generate_replay_corpus(
        n_train=2000,
        n_val=600,
        n_test_pre_drift=600,
        n_test_post_drift=600,
        base_fraud_rate=0.0048,
        seed=42,
    )
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    X_tr, y_tr, _ = materialize_feature_matrix(corpus.train_events, store)
    X_val, y_val, _ = materialize_feature_matrix(corpus.val_events, store)
    train_and_export_tier1_onnx(X_tr, y_tr, X_val, y_val, output_dir=tmp_path, seed=42)
    scorer = ONNXTier1Scorer(model_dir=tmp_path)

    report = run_full_replay_evaluation(
        corpus=corpus,
        onnx_scorer=scorer,
        config=StreamConfig(),
        n_bootstrap=100,
    )
    # Theorem 1 must hold across all burst loads (0.0% deadline violation rate for S_stream)
    for mult_key in ("1x", "5x", "10x"):
        assert report["burst_load_stress_tests"][mult_key]["treatment_sstream"]["latency"]["deadline_violation_rate"] == 0.0
        assert report["burst_load_stress_tests"][mult_key]["treatment_sstream"]["consumer_group_rebalances"] == 0

    validity = run_all_validity_studies(corpus=corpus)
    for row in validity["validity_study_i_compaction_recovery"]["conditions"]:
        assert row["exact_once_state_fidelity"] is True
    assert "ips_corrected_retraining" in validity["validity_study_ii_feedback_bias"]["regimes"]
