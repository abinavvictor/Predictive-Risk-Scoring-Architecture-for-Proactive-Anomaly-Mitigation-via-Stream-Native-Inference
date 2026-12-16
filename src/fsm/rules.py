"""Lemma 1 Compliant Deterministic Rule Engine R_det (Finite Acyclic Decision Tree).

Evaluates deterministic risk rules in strictly bounded O(1) time (depth D_max <= 5,
zero loops, zero external I/O) used for:
  1. Load-shedding / budget-bypass fallback state v_rule (Algorithm 1 lines 7-10 & 13-16)
  2. Score-to-disposition mapping MapScoreToDisposition (Algorithm 1 line 17)
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import StreamConfig
from src.schema import EnrichedFeatureVector, SyncDisposition

MAX_DECISION_TREE_DEPTH = 5


@dataclass(frozen=True)
class RuleEvaluationResult:
    disposition: SyncDisposition
    rule_id: str
    depth_traversed: int


def evaluate_deterministic_rules(x: EnrichedFeatureVector) -> RuleEvaluationResult:
    """Finite acyclic decision tree R_det of bounded depth D_max <= 5 (Lemma 1).

    Evaluates immutable payment-risk invariants without remote calls or loops.
    """
    # Depth 1: Impossible geographic travel velocity (> 950 km/h across > 150 km)
    if x.geo_velocity_kmh > 950.0 and x.distance_from_prev_km > 150.0:
        return RuleEvaluationResult(
            disposition=SyncDisposition.HOLD,
            rule_id="R1_IMPOSSIBLE_TRAVEL",
            depth_traversed=1,
        )

    # Depth 2: Severe short-horizon card-testing / burst spend anomaly
    if x.tx_count_1m >= 4 or (x.tx_count_15m >= 8 and x.cum_amount_15m >= 1500.0):
        return RuleEvaluationResult(
            disposition=SyncDisposition.HOLD,
            rule_id="R2_EXTREME_VELOCITY_BURST",
            depth_traversed=2,
        )

    # Depth 3: Failed CVV + AVS on high-value card-not-present transaction
    if x.is_card_not_present == 1 and x.cvv_match == 0 and x.avs_match == 0 and x.amount_usd >= 250.0:
        return RuleEvaluationResult(
            disposition=SyncDisposition.HOLD,
            rule_id="R3_CVV_AVS_MISMATCH_HIGH_CNP",
            depth_traversed=3,
        )

    # Depth 4: Elevated merchant dispute history + low device trust or high-risk MCC
    if (
        (x.device_trust_score < 0.35 and x.amount_usd >= 300.0)
        or (x.merchant_dispute_rate_30d >= 0.035 and x.amount_to_24h_avg_ratio >= 3.0)
        or (x.high_risk_mcc == 1 and x.is_international == 1 and x.amount_usd >= 400.0)
    ):
        return RuleEvaluationResult(
            disposition=SyncDisposition.CHALLENGE,
            rule_id="R4_HIGH_RISK_CONTEXT_CHALLENGE",
            depth_traversed=4,
        )

    # Depth 5: Prior dispute history + elevated spend spike or multi-MCC burst
    if (x.prior_dispute_count_90d >= 2 and x.amount_usd >= 200.0) or x.distinct_mcc_1h >= 5:
        return RuleEvaluationResult(
            disposition=SyncDisposition.CHALLENGE,
            rule_id="R5_DISPUTE_HISTORY_OR_MCC_SPREAD",
            depth_traversed=5,
        )

    return RuleEvaluationResult(
        disposition=SyncDisposition.ALLOW,
        rule_id="R0_CLEAN_ALLOW",
        depth_traversed=5,
    )


def map_score_to_disposition(
    p_risk: float,
    u: float,
    x: EnrichedFeatureVector,
    config: StreamConfig,
) -> tuple[SyncDisposition, str]:
    """Algorithm 1 Line 17: MapScoreToDisposition(sigma.p_risk, sigma.u, R_det).

    Combines calibrated Tier-1 risk score p_risk, epistemic uncertainty u, and
    hard deterministic safety overrides from R_det.
    """
    rule_res = evaluate_deterministic_rules(x)
    # Hard safety invariant: deterministic HOLD overrides optimistic stochastic scores
    if rule_res.disposition == SyncDisposition.HOLD:
        return SyncDisposition.HOLD, f"HARD_RULE:{rule_res.rule_id}"

    if p_risk >= config.tau_high:
        return SyncDisposition.HOLD, "TIER1_HIGH_RISK_HOLD"

    if (config.tau_low <= p_risk < config.tau_high) or (u > config.tau_unc):
        # Section 3.2: Immediate conservative synchronous disposition while escalating async
        return SyncDisposition.CHALLENGE, "TIER1_GRAY_ZONE_CONSERVATIVE_CHALLENGE"

    if rule_res.disposition == SyncDisposition.CHALLENGE:
        return SyncDisposition.CHALLENGE, f"SOFT_RULE:{rule_res.rule_id}"

    return SyncDisposition.ALLOW, "TIER1_LOW_RISK_ALLOW"
