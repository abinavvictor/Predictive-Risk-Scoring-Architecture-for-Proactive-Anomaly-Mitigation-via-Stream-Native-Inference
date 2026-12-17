"""FastAPI Telemetry & Interactive S_stream Scoring Server.

Exposes:
  - GET  /health           : Liveness, active Tier-1 ONNX model & W_commit config
  - GET  /topology         : Exact Table 1 Kafka topic topology & live broker counts
  - GET  /metrics          : Back-pressure telemetry (EMA L_hat_inf, pause/resume/shed counts)
  - POST /score            : Execute Algorithm 1 S_stream synchronously on an AuthEvent
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from src.config import StreamConfig
from src.fsm.guards import verify_fsm_is_dag
from src.fsm.stream_fsm import StreamNativeRiskProcessor
from src.models.tier1_onnx import ONNXTier1Scorer
from src.models.tier2_auditor import Tier2NeuroSymbolicAuditor
from src.schema import AuthEvent, EnrichedFeatureVector, Tier1Output, Tier1Status
from src.state.repository import AuditRepository
from src.state.rocksdb_store import PartitionedVelocityStateStore
from src.streaming.broker import InMemoryKafkaCluster

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "tier1_onnx"
DASHBOARD_HTML_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"


class _FallbackScorer:
    """Zero-dependency fallback if ONNX artifacts have not been trained yet."""

    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        score = min(
            0.99,
            max(
                0.01,
                0.08
                + 0.25 * (1.0 - features.device_trust_score)
                + 0.15 * (1 - features.cvv_match)
                + 0.10 * features.high_risk_mcc
                + min(0.35, features.tx_count_1m * 0.08),
            ),
        )
        return Tier1Output(p_risk=round(score, 5), u=0.12, status=Tier1Status.OK, inference_ms=0.25)


def create_app(
    config: StreamConfig | None = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
    db_path: str = ":memory:",
) -> FastAPI:
    cfg = config or StreamConfig()
    broker = InMemoryKafkaCluster(num_partitions=cfg.kafka_partitions)
    store = PartitionedVelocityStateStore(num_partitions=cfg.kafka_partitions, broker=broker)
    repo = AuditRepository(db_path=db_path)

    model_backend = "fallback_heuristic"
    if (model_dir / "tier1_metadata.json").exists():
        scorer: Any = ONNXTier1Scorer(model_dir=model_dir)
        model_backend = "onnx_runtime_gbdt_ensemble"
    else:
        scorer = _FallbackScorer()

    processor = StreamNativeRiskProcessor(
        config=cfg,
        state_store=store,
        tier1_scorer=scorer,
        broker=broker,
        repository=repo,
    )
    tier2 = Tier2NeuroSymbolicAuditor(config=cfg, broker=broker, repository=repo)

    app = FastAPI(
        title="Predictive Risk-Scoring Architecture (S_stream)",
        version="0.1.0",
        description="Deadline-bounded dual-tier stream-native inference & observability API",
    )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "fsm_is_dag": verify_fsm_is_dag(),
            "model_backend": model_backend,
            "w_commit_ms": cfg.w_commit_ms,
            "delta_io_ms": cfg.delta_io_ms,
            "kappa": cfg.kappa_safety_factor,
        }

    @app.get("/topology")
    def topology() -> dict[str, Any]:
        return broker.summary()

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        bp = processor.backpressure
        return {
            "ema_tier1_latency_ms": round(bp.ema_latency_ms, 4),
            "backpressure_active": bp.is_active,
            "shed_events": bp.telemetry.shed_events,
            "pause_calls": bp.telemetry.pause_calls,
            "resume_calls": bp.telemetry.resume_calls,
            "peak_queue_depth": bp.telemetry.peak_queue_depth,
            "audit_counts": repo.counts(),
        }

    @app.post("/score")
    def score_event(event: AuthEvent) -> dict[str, Any]:
        try:
            verdict = processor.process_event(event)
            t2_results = tier2.drain_topic() if verdict.escalated_async else []
            return {
                "sync_verdict": verdict.model_dump(),
                "tier2_async_mitigations": [r.model_dump() for r in t2_results],
            }
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/simulate-spike")
    def simulate_spike(event: AuthEvent, sleep_ms: float = 220.0) -> dict[str, Any]:
        """Inject an adversarial Tier-1 stall to demonstrate Theorem 1 live (T_total <= W_commit)."""

        class _SpikeScorer:
            def score(self, features: EnrichedFeatureVector) -> Tier1Output:
                time.sleep(min(1000.0, max(10.0, sleep_ms)) / 1000.0)
                return Tier1Output(p_risk=0.95, u=0.05, status=Tier1Status.OK, inference_ms=sleep_ms)

        spike_proc = StreamNativeRiskProcessor(
            config=cfg,
            state_store=store,
            tier1_scorer=_SpikeScorer(),
            broker=broker,
            repository=repo,
            enable_async_escalation=False,
        )
        try:
            verdict = spike_proc.process_event(event)
            return {
                "injected_stall_ms": sleep_ms,
                "theorem1_deadline_met": verdict.deadline_met,
                "sync_verdict": verdict.model_dump(),
            }
        finally:
            spike_proc.close()

    return app


def run_server() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=8090)
