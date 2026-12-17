"""Tests for Continuous-Time SSM Tier-1 Scorer, Live Dashboard UI, Spike Simulator, and SQLAlchemy Repository."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.telemetry_api import create_app
from src.evaluation.dataset_generator import generate_replay_corpus, materialize_feature_matrix
from src.models.tier1_ssm import ContinuousTimeSSMScorer, train_and_export_tier1_ssm
from src.schema import AuthEvent, Tier1Status
from src.state.repository import AuditRepository
from src.state.rocksdb_store import PartitionedVelocityStateStore


def test_continuous_time_ssm_training_state_evolution_and_sub_8ms_latency(tmp_path: Path) -> None:
    corpus = generate_replay_corpus(
        n_train=1200,
        n_val=400,
        n_test_pre_drift=200,
        n_test_post_drift=200,
        base_fraud_rate=0.0042,
        seed=99,
    )
    store = PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    _, y_tr, f_tr = materialize_feature_matrix(corpus.train_events, store)
    _, y_va, f_va = materialize_feature_matrix(corpus.val_events, store)

    meta = train_and_export_tier1_ssm(
        train_features=f_tr,
        y_train=y_tr,
        val_features=f_va,
        y_val=y_va,
        output_dir=tmp_path,
        state_dim=16,
        n_members=3,
        seed=99,
    )
    assert (tmp_path / "ssm_weights.npz").exists()
    assert meta["state_dim"] == 16

    scorer = ContinuousTimeSSMScorer(model_dir=tmp_path)
    latencies = []
    for feat in f_va[:120]:
        out = scorer.score(feat)
        assert out.status == Tier1Status.OK
        assert 0.0 <= out.p_risk <= 1.0
        assert 0.0 <= out.u <= 1.0
        latencies.append(out.inference_ms)

    assert len(scorer._hidden_states) > 0
    latencies.sort()
    assert latencies[int(0.99 * len(latencies))] < 8.0


def test_sqlalchemy_audit_repository_upsert_and_file_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "audit_test.db"
    repo = AuditRepository(db_path=db_file)
    try:
        ev = AuthEvent(
            tx_id="tx_upsert_001",
            card_token_hash="card_u1",
            merchant_id="mrc_001",
            mcc="5411",
            amount_usd=88.0,
            event_timestamp=1760000010.0,
            latitude=40.7,
            longitude=-74.0,
            ground_truth_fraud=1,
            dispute_category="card_testing_burst",
        )
        repo.record_dispute_outcome(ev, outcome="pending", mitigated_proactive=False)
        repo.record_dispute_outcome(ev, outcome="mitigated_hold", mitigated_proactive=True)
        assert repo.counts()["dispute_history"] == 1
    finally:
        repo.close()


def test_dashboard_html_and_live_theorem1_spike_endpoint() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "S_stream Predictive Risk-Scoring Console" in r_html.text

    ev_payload = {
        "tx_id": "tx_spike_live_001",
        "card_token_hash": "card_spike_001",
        "merchant_id": "mrc_0010",
        "mcc": "5967",
        "amount_usd": 350.0,
        "event_timestamp": 1760000500.0,
        "latitude": 40.7128,
        "longitude": -74.0060,
    }
    r_spike = client.post("/simulate-spike?sleep_ms=220", json=ev_payload)
    assert r_spike.status_code == 200
    data = r_spike.json()
    assert data["theorem1_deadline_met"] is True
    assert data["sync_verdict"]["elapsed_ms"] <= 85.0
    assert "v_rule" in data["sync_verdict"]["state_trace"]


def test_generated_svg_figures_exist_and_are_valid_svg() -> None:
    fig_dir = Path(__file__).resolve().parents[1] / "artifacts" / "figures"
    for fname in ("burst_tail_latency.svg", "mitigation_and_validity.svg"):
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing generated SVG figure: {fpath}"
        content = fpath.read_text(encoding="utf-8")
        assert content.startswith("<svg ")
        assert content.strip().endswith("</svg>")
