"""Execute Section 6 Threats-to-Validity Empirical Studies (Compaction Recovery & Feedback Bias)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.dataset_generator import generate_replay_corpus
from src.evaluation.validity_studies import run_all_validity_studies


def main() -> None:
    artifacts_dir = ROOT / "artifacts"
    corpus = generate_replay_corpus(manifest_dir=artifacts_dir / "replay_corpus")
    out_path = artifacts_dir / "benchmarks" / "section6_validity_studies.json"

    print("Running Section 6 Threats-to-Validity Studies...")
    report = run_all_validity_studies(corpus=corpus, output_path=out_path)
    print(f"Saved Section 6 validity studies report to {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
