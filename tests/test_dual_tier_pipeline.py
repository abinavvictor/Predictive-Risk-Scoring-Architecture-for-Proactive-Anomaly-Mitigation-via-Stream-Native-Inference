"""Integration Tests: Real ONNX Tier-1 Scorer, Async Tier-2 Escalation, Audit DB, and FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.telemetry_api import create_app
from src.config import StreamConfig
from src.evaluation.dataset_generator import generate_replay_corpus, materialize_feature_matrix
from src.fsm.stream_fsm import StreamNativeRiskProcessor
from src.models.tier1_onnx import ONNXTier1Scorer, train_and_export_tier1_onnx
from src.models.tier2_auditor import Tier2NeuroSymbolicAuditor
from src.schema import AuthEvent, EnrichedFeatureVector, SyncDisposition, Tier1Output, Tier1Status
from src.state.repository import AuditRepository
from src.state.rocksdb_store import PartitionedVelocityStateStore
from src.streaming.broker import InMemoryKafkaCluster
from src.streaming.topics import TOPIC_AUDIT_WRITEBACK, TOPIC_ESCALATE_ASYNC, TOPIC_VERDICT_SYNC


class _GrayZoneScorer:
    """Forces gray-zone score p_risk=0.48 and high uncertainty u=0.30 to test Tier-2 path."""

    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        return Tier1Output(p_risk=0.48, u=0.30, status=Tier1Status.OK, inference_ms=0.8)


def test_real_onnx_training_export_and_sub_8ms_inference(tmp_path: Path) -> None:
    corpus = generate_replay_corpus(
        n_train=1200,
        n_val=400,
        n_test_pre_drift=200,
        n_test_post_drift=200,
        base_fraud_rate=0.0045,
        seed=77,
    )
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    X_tr, y_tr, _ = materialize_feature_matrix(corpus.train_events, store)
    X_val, y_val, val_feats = materialize_feature_matrix(corpus.val_events, store)

    meta = train_and_export_tier1_onnx(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        output_dir=tmp_path,
        seed=77,
        n_members=3,
    )
    assert len(meta["onnx_files"]) == 3
    for fname in meta["onnx_files"]:
        assert (tmp_path / fname).exists()

    scorer = ONNXTier1Scorer(model_dir=tmp_path)
    # Warmup
    for f in val_feats[:10]:
        scorer.score(f)

    latencies = []
    for f in val_feats[:100]:
        out = scorer.score(f)
        assert out.status == Tier1Status.OK
        assert 0.0 <= out.p_risk <= 1.0
        assert 0.0 <= out.u <= 1.0
        latencies.append(out.inference_ms)

    latencies.sort()
    p99 = latencies[int(0.99 * len(latencies))]
    assert p99 < 8.0


def test_dual_tier_gray_zone_escalation_and_audit_writeback() -> None:
    cfg = StreamConfig()
    broker = InMemoryKafkaCluster(num_partitions=12)
    store = PartitionedVelocityStateStore(num_partitions=12, broker=broker)
    repo = AuditRepository(db_path=":memory:")
    proc = StreamNativeRiskProcessor(
        config=cfg,
        state_store=store,
        tier1_scorer=_GrayZoneScorer(),
        broker=broker,
        repository=repo,
        enable_async_escalation=True,
    )
    tier2 = Tier2NeuroSymbolicAuditor(config=cfg, broker=broker, repository=repo)

    ev = AuthEvent(
        tx_id="tx_gray_001",
        card_token_hash="card_gray_abc",
        merchant_id="mrc_collusion_01",
        mcc="5967",
        amount_usd=420.0,
        event_timestamp=1760005000.0,
        latitude=40.71,
        longitude=-74.00,
        device_trust_score=0.45,
        avs_match=False,
        cvv_match=True,
        card_age_days=20,
        prior_dispute_count_90d=2,
        merchant_dispute_rate_30d=0.04,
    )

    try:
        verdict = proc.process_event(ev)
        assert verdict.disposition == SyncDisposition.CHALLENGE
        assert verdict.escalated_async is True
        assert verdict.deadline_met is True
        assert broker.topic_message_count(TOPIC_VERDICT_SYNC.name) == 1
        assert broker.topic_message_count(TOPIC_ESCALATE_ASYNC.name) == 1

        mitigations = tier2.drain_topic()
        assert len(mitigations) == 1
        assert mitigations[0].verification_passed is True
        assert mitigations[0].within_budget is True
        assert broker.topic_message_count(TOPIC_AUDIT_WRITEBACK.name) == 2
        counts = repo.counts()
        assert counts["risk_audit_trajectories"] == 1
        assert counts["proactive_mitigations"] == 1
    finally:
        proc.close()
        repo.close()


def test_telemetry_fastapi_endpoints() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["fsm_is_dag"] is True

    r_topo = client.get("/topology")
    assert r_topo.status_code == 200
    assert "tx.verdict.sync" in r_topo.json()["topics"]

    ev_payload = {
        "tx_id": "tx_api_001",
        "card_token_hash": "card_api_hash",
        "merchant_id": "mrc_0010",
        "mcc": "5411",
        "amount_usd": 64.50,
        "event_timestamp": 1760000123.0,
        "latitude": 37.7749,
        "longitude": -122.4194,
    }
    r_score = client.post("/score", json=ev_payload)
    assert r_score.status_code == 200
    body = r_score.json()
    assert body["sync_verdict"]["deadline_met"] is True
    assert body["sync_verdict"]["terminal_state"] == "v_sync_out"
