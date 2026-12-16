"""Section 3.2: Tier-1 Synchronous Fast Scorer (M_fast) via ONNX Runtime.

Trains and serves a real ONNX-compiled gradient-boosted tabular risk scorer with:
- Sub-8ms p99 synchronous inference latency via onnxruntime.InferenceSession
- Calibrated probability output p_risk in [0, 1]
- Epistemic uncertainty estimate u in [0, 1] derived from lightweight ONNX sub-ensemble
  prediction variance + out-of-distribution feature distance
- FaultInjectingScorerWrapper for deterministic Theorem 1 and Baseline 2 stress tests
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np
import onnxruntime as ort
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from src.schema import EnrichedFeatureVector, Tier1Output, Tier1Status


class Tier1ScorerProtocol(Protocol):
    """Interface for any synchronous Tier-1 risk scorer M_fast."""

    def score(self, features: EnrichedFeatureVector) -> Tier1Output: ...


@dataclass
class Tier1ModelMetadata:
    model_sha256: str
    feature_dim: int
    train_samples: int
    val_auprc: float
    val_roc_auc: float
    platt_coef: float
    platt_intercept: float
    feature_mean: list[float]
    feature_std: list[float]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


class ONNXTier1Scorer:
    """Production ONNX Runtime Tier-1 fast scorer M_fast (< 8 ms p99 latency)."""

    def __init__(
        self,
        model_dir: str | Path,
        intra_op_num_threads: int = 1,
    ) -> None:
        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "tier1_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Tier-1 ONNX metadata not found at {meta_path}. Run train_tier1_onnx.py first."
            )
        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._sessions: list[ort.InferenceSession] = []
        self._input_names: list[str] = []
        for fname in self.metadata["onnx_files"]:
            fpath = self.model_dir / fname
            sess = ort.InferenceSession(
                str(fpath),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._sessions.append(sess)
            self._input_names.append(sess.get_inputs()[0].name)

        self._platt_a = float(self.metadata["platt_coef"])
        self._platt_b = float(self.metadata["platt_intercept"])
        self._feat_mean = np.asarray(self.metadata["feature_mean"], dtype=np.float32)
        self._feat_std = np.maximum(
            np.asarray(self.metadata["feature_std"], dtype=np.float32), 1e-6
        )

    def _run_member_prob(self, idx: int, x_arr: np.ndarray) -> float:
        outputs = self._sessions[idx].run(None, {self._input_names[idx]: x_arr})
        # skl2onnx zipmap=False returns [labels, probabilities_matrix]
        probs = outputs[1]
        if isinstance(probs, list):
            # zipmap=True fallback
            return float(probs[0].get(1, 0.0))
        return float(probs[0, 1])

    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        """Execute synchronous ONNX inference and return calibrated (p_risk, u, OK)."""
        t0 = time.perf_counter()
        raw_vec = np.asarray([features.to_model_array()], dtype=np.float32)

        member_probs = [self._run_member_prob(i, raw_vec) for i in range(len(self._sessions))]
        raw_p = float(np.mean(member_probs))

        # Platt probability calibration clipped strictly to [0, 1]
        logit_in = math.log(min(max(raw_p, 1e-6), 1.0 - 1e-6) / (1.0 - min(max(raw_p, 1e-6), 1.0 - 1e-6)))
        p_cal = float(expit(self._platt_a * logit_in + self._platt_b))
        p_cal = min(1.0, max(0.0, p_cal))

        # Epistemic uncertainty u in [0, 1]: ensemble disagreement + OOD Mahalanobis-like shift
        disagreement = float(np.std(member_probs)) if len(member_probs) > 1 else 0.0
        z_scores = np.abs((raw_vec[0] - self._feat_mean) / self._feat_std)
        ood_signal = float(np.clip((float(np.mean(np.minimum(z_scores, 8.0))) - 1.2) / 4.5, 0.0, 1.0))
        # Boundary proximity also contributes mildly when ensemble diverges
        uncertainty = float(np.clip(2.4 * disagreement + 0.35 * ood_signal, 0.0, 1.0))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Tier1Output(
            p_risk=round(p_cal, 6),
            u=round(uncertainty, 6),
            status=Tier1Status.OK,
            inference_ms=round(elapsed_ms, 4),
        )


def train_and_export_tier1_onnx(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: str | Path,
    seed: int = 42,
    n_members: int = 3,
) -> dict[str, Any]:
    """Train a 3-member GBDT ensemble, Platt-calibrate on validation set, and export to ONNX."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_train_f32 = np.asarray(X_train, dtype=np.float32)
    y_train_i = np.asarray(y_train, dtype=np.int64)
    X_val_f32 = np.asarray(X_val, dtype=np.float32)
    y_val_i = np.asarray(y_val, dtype=np.int64)

    n_features = X_train_f32.shape[1]
    rng = np.random.default_rng(seed)

    # Inverse-frequency sample weights for rare (<0.5%) tail-distribution fraud
    pos_count = max(1, int(np.sum(y_train_i == 1)))
    neg_count = max(1, int(np.sum(y_train_i == 0)))
    pos_weight = min(40.0, neg_count / float(pos_count))

    onnx_files: list[str] = []
    file_hashes: dict[str, str] = {}
    val_member_probs: list[np.ndarray] = []

    for m_idx in range(n_members):
        # Bootstrap resample for genuine epistemic disagreement across ensemble heads
        if m_idx == 0:
            boot_idx = np.arange(len(X_train_f32))
        else:
            boot_idx = rng.integers(0, len(X_train_f32), size=len(X_train_f32))

        X_b = X_train_f32[boot_idx]
        y_b = y_train_i[boot_idx]
        sample_w = np.where(y_b == 1, pos_weight, 1.0)

        clf = GradientBoostingClassifier(
            n_estimators=64,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.85,
            random_state=seed + m_idx * 17,
        )
        clf.fit(X_b, y_b, sample_weight=sample_w)
        val_probs = clf.predict_proba(X_val_f32)[:, 1]
        val_member_probs.append(val_probs)

        initial_type = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model = convert_sklearn(
            clf,
            initial_types=initial_type,
            options={id(clf): {"zipmap": False}},
            target_opset=15,
        )
        fname = f"tier1_gbdt_member_{m_idx}.onnx"
        fpath = out / fname
        fpath.write_bytes(onnx_model.SerializeToString())
        onnx_files.append(fname)
        file_hashes[fname] = _file_sha256(fpath)

    # Fit Platt calibration on validation ensemble mean logits
    val_raw_mean = np.clip(np.mean(val_member_probs, axis=0), 1e-6, 1.0 - 1e-6)
    val_logits = np.log(val_raw_mean / (1.0 - val_raw_mean)).reshape(-1, 1)
    calibrator = LogisticRegression(solver="lbfgs")
    calibrator.fit(val_logits, y_val_i)
    platt_a = float(calibrator.coef_[0, 0])
    platt_b = float(calibrator.intercept_[0])

    val_cal_probs = expit(platt_a * val_logits[:, 0] + platt_b)
    val_auprc = float(average_precision_score(y_val_i, val_cal_probs))
    val_roc = float(roc_auc_score(y_val_i, val_cal_probs))

    metadata = {
        "architecture": "Tier-1 ONNX GradientBoosted Ensemble (3 calibrated heads)",
        "onnx_files": onnx_files,
        "sha256": file_hashes,
        "feature_dim": n_features,
        "feature_names": EnrichedFeatureVector.feature_names(),
        "train_samples": int(len(X_train_f32)),
        "train_positives": int(pos_count),
        "val_samples": int(len(X_val_f32)),
        "val_auprc": round(val_auprc, 6),
        "val_roc_auc": round(val_roc, 6),
        "platt_coef": round(platt_a, 6),
        "platt_intercept": round(platt_b, 6),
        "feature_mean": [round(float(v), 6) for v in np.mean(X_train_f32, axis=0)],
        "feature_std": [round(float(v), 6) for v in np.std(X_train_f32, axis=0)],
    }
    (out / "tier1_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class FaultInjectingScorerWrapper:
    """Deterministic latency-spike & adversarial-fault wrapper around any Tier-1 scorer.

    Used to verify Theorem 1 (Strict Commit-Window Termination under arbitrary tail
    latency, hangs, NaNs, or crashes) and simulate model server GC pauses in Section 5.
    """

    def __init__(
        self,
        base_scorer: Tier1ScorerProtocol,
        spike_probability: float = 0.0,
        spike_latency_ms: float = 180.0,
        corrupt_output_probability: float = 0.0,
        exception_probability: float = 0.0,
        seed: int = 123,
    ) -> None:
        self.base_scorer = base_scorer
        self.spike_probability = spike_probability
        self.spike_latency_ms = spike_latency_ms
        self.corrupt_output_probability = corrupt_output_probability
        self.exception_probability = exception_probability
        self._rng = np.random.default_rng(seed)
        self.injected_spikes = 0
        self.injected_corruptions = 0
        self.injected_exceptions = 0

    def score(self, features: EnrichedFeatureVector) -> Tier1Output:
        r_exc = float(self._rng.random())
        if r_exc < self.exception_probability:
            self.injected_exceptions += 1
            raise RuntimeError("Simulated downstream model server crash")

        r_spike = float(self._rng.random())
        if r_spike < self.spike_probability:
            self.injected_spikes += 1
            time.sleep(self.spike_latency_ms / 1000.0)

        out = self.base_scorer.score(features)

        r_corrupt = float(self._rng.random())
        if r_corrupt < self.corrupt_output_probability:
            self.injected_corruptions += 1
            return Tier1Output(
                p_risk=float("nan"),
                u=out.u,
                status=Tier1Status.OK,
                inference_ms=out.inference_ms,
            )

        return out
