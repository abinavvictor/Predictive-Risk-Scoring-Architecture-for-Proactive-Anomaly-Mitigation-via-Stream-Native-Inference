"""Unified CLI entrypoint for Predictive Risk-Scoring Architecture (S_stream)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.api.telemetry_api import run_server
from src.config import StreamConfig
from src.fsm.guards import verify_fsm_is_dag
from src.streaming.topics import TABLE1_TOPICS


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        prog="stream-risk",
        description="Stream-Native Predictive Risk-Scoring Architecture (S_stream)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("topology", help="Print Table 1 Kafka topic topology & formal FSM checks")
    sub.add_parser("train-tier1", help="Train, calibrate, and export Tier-1 ONNX model")
    sub.add_parser("replay-eval", help="Run full Section 5 replay evaluation protocol")
    sub.add_parser("validity-studies", help="Run Section 6 compaction & feedback-bias studies")
    sub.add_parser("serve", help="Start FastAPI telemetry & live S_stream scoring server")

    args = parser.parse_args()

    if args.command == "topology":
        cfg = StreamConfig()
        payload = {
            "fsm_dag_acyclic": verify_fsm_is_dag(),
            "w_commit_ms": cfg.w_commit_ms,
            "delta_io_ms": cfg.delta_io_ms,
            "kappa_safety_factor": cfg.kappa_safety_factor,
            "table1_topics": [
                {
                    "name": t.name,
                    "partition_key": t.partition_key,
                    "guarantees": f"{t.retention} / {t.delivery_guarantee}",
                    "budget_ms": t.latency_budget_ms,
                    "role": t.architectural_role,
                }
                for t in TABLE1_TOPICS
            ],
        }
        print(json.dumps(payload, indent=2))
    elif args.command == "train-tier1":
        from scripts.train_tier1_onnx import main as train_main

        train_main()
    elif args.command == "replay-eval":
        from scripts.run_replay_benchmark import main as eval_main

        eval_main()
    elif args.command == "validity-studies":
        from scripts.run_validity_studies import main as val_main

        val_main()
    elif args.command == "serve":
        run_server()


if __name__ == "__main__":
    cli_main()
