"""Section 5.2: Tail-Latency Compliance, Anomaly Recall, and Statistical Significance Metrics.

Implements:
- Empirical latency percentiles (p50, p95, p99, p99.9, max) & exact deadline-violation rate P(T_total > W_commit)
- AUPRC and Recall@1%FPR (overall, stratified on rare <0.5% categories, and post-concept-drift splits)
- 2,000-to-5,000 resample paired/stratified bootstrap 95% confidence intervals strictly in [0, 1]
- Paired McNemar's test (exact binomial + continuity-corrected chi2, alpha = 0.05)
- Holm-Bonferroni FWER multiple-comparison adjustment
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_latency_compliance(
    latencies_ms: list[float] | np.ndarray,
    w_commit_ms: float = 85.0,
) -> dict[str, Any]:
    """Compute empirical p50, p95, p99, p99.9 and exact P(T_total > W_commit)."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "p99_9_ms": 0.0,
            "max_ms": 0.0,
            "w_commit_ms": w_commit_ms,
            "deadline_violations": 0,
            "deadline_violation_rate": 0.0,
        }
    violations = int(np.sum(arr > w_commit_ms))
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50.0)), 4),
        "p95_ms": round(float(np.percentile(arr, 95.0)), 4),
        "p99_ms": round(float(np.percentile(arr, 99.0)), 4),
        "p99_9_ms": round(float(np.percentile(arr, 99.9)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "w_commit_ms": float(w_commit_ms),
        "deadline_violations": violations,
        "deadline_violation_rate": round(violations / float(arr.size), 6),
    }


def recall_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Compute exact Recall@target_fpr (default Recall@1%FPR) on binary labels."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos_scores = y_s[y_t == 1]
    neg_scores = y_s[y_t == 0]
    if pos_scores.size == 0:
        return 0.0
    if neg_scores.size == 0:
        return 1.0
    # Threshold such that at most target_fpr fraction of negatives strictly exceed threshold
    threshold = float(np.quantile(neg_scores, 1.0 - target_fpr, method="higher"))
    detected = int(np.sum(pos_scores > threshold))
    # Handle ties conservatively at boundary
    at_thresh_neg = float(np.mean(neg_scores >= threshold))
    if at_thresh_neg <= target_fpr + 1e-9:
        detected = int(np.sum(pos_scores >= threshold))
    return float(detected / float(pos_scores.size))


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AUPRC, ROC-AUC, and Recall@1%FPR with stratified bootstrap 95% CIs."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    n_total = int(y_t.size)

    if n_pos == 0 or n_pos == n_total:
        return {
            "n_total": n_total,
            "n_positives": n_pos,
            "prevalence": round(n_pos / max(1, n_total), 6),
            "auprc": 0.0,
            "auprc_ci95": [0.0, 0.0],
            "roc_auc": 0.5,
            "recall_at_1pct_fpr": 0.0,
            "recall_at_1pct_fpr_ci95": [0.0, 0.0],
        }

    auprc = float(average_precision_score(y_t, y_s))
    roc = float(roc_auc_score(y_t, y_s))
    rec_1pct = recall_at_fpr(y_t, y_s, target_fpr=0.01)

    # Stratified bootstrap preserving rare-class positivity in every resample
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    boot_auprc = np.empty(n_bootstrap, dtype=np.float64)
    boot_rec = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        p_sample = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        n_sample = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        idx = np.concatenate([p_sample, n_sample])
        yt_b = y_t[idx]
        ys_b = y_s[idx]
        boot_auprc[b] = average_precision_score(yt_b, ys_b)
        boot_rec[b] = recall_at_fpr(yt_b, ys_b, target_fpr=0.01)

    return {
        "n_total": n_total,
        "n_positives": n_pos,
        "prevalence": round(n_pos / float(n_total), 6),
        "auprc": round(auprc, 5),
        "auprc_ci95": [
            round(float(np.clip(np.percentile(boot_auprc, 2.5), 0.0, 1.0)), 5),
            round(float(np.clip(np.percentile(boot_auprc, 97.5), 0.0, 1.0)), 5),
        ],
        "roc_auc": round(roc, 5),
        "recall_at_1pct_fpr": round(rec_1pct, 5),
        "recall_at_1pct_fpr_ci95": [
            round(float(np.clip(np.percentile(boot_rec, 2.5), 0.0, 1.0)), 5),
            round(float(np.clip(np.percentile(boot_rec, 97.5), 0.0, 1.0)), 5),
        ],
    }


def paired_mcnemar_test(
    detected_a: list[bool] | np.ndarray,
    detected_b: list[bool] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired McNemar's test comparing two mitigation systems on identical ground-truth chargebacks.

    Let b = count(A=True, B=False) and c = count(A=False, B=True).
    Computes both exact two-sided binomial p-value and Edwards continuity-corrected chi2.
    """
    a = np.asarray(detected_a, dtype=bool)
    b_arr = np.asarray(detected_b, dtype=bool)
    if a.shape != b_arr.shape:
        raise ValueError("Paired McNemar arrays must have identical length.")

    n = int(a.size)
    n11 = int(np.sum(a & b_arr))
    n10 = int(np.sum(a & (~b_arr)))  # A mitigates, B misses
    n01 = int(np.sum((~a) & b_arr))  # B mitigates, A misses
    n00 = int(np.sum((~a) & (~b_arr)))

    discordant = n10 + n01
    if discordant == 0:
        exact_p = 1.0
        chi2_stat = 0.0
        chi2_p = 1.0
    else:
        exact_p = float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
        chi2_stat = float(((abs(n10 - n01) - 1.0) ** 2) / float(discordant)) if abs(n10 - n01) >= 1 else 0.0
        chi2_p = float(1.0 - chi2.cdf(chi2_stat, df=1))

    rate_a = float(np.mean(a)) if n > 0 else 0.0
    rate_b = float(np.mean(b_arr)) if n > 0 else 0.0
    return {
        "n_paired_chargebacks": n,
        "rate_a": round(rate_a, 5),
        "rate_b": round(rate_b, 5),
        "delta_rate_a_minus_b": round(rate_a - rate_b, 5),
        "contingency": {"both_yes": n11, "a_only": n10, "b_only": n01, "both_no": n00},
        "exact_p_value": exact_p,
        "chi2_corrected_stat": round(chi2_stat, 4),
        "chi2_corrected_p_value": chi2_p,
        "alpha": alpha,
        "significant_at_alpha": bool(exact_p < alpha),
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate (FWER) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted
