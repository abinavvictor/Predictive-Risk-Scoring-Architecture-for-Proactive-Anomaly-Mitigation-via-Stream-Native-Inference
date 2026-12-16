"""Strict Pydantic schemas for events, features, Tier-1/Tier-2 outputs, and FSM states."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class FSMState(str, Enum):
    """State set V = {v_0, v_feat, v_fast, v_guard, v_rule, v_sync_out, v_async_q} (Section 4)."""

    V0_INGEST = "v_0"
    V_FEAT = "v_feat"
    V_FAST = "v_fast"
    V_GUARD = "v_guard"
    V_RULE = "v_rule"
    V_SYNC_OUT = "v_sync_out"
    V_ASYNC_Q = "v_async_q"


class SyncDisposition(str, Enum):
    """Terminal synchronous dispositions on tx.verdict.sync (Table 1 & Algorithm 1)."""

    ALLOW = "ALLOW"
    DEFAULT_ALLOW = "DEFAULT_ALLOW"
    CHALLENGE = "CHALLENGE"
    HOLD = "HOLD"


class Tier1Status(str, Enum):
    """Status returned by InvokeTier1WithTimeout (Section 4.1 Eq. 3)."""

    OK = "OK"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"
    SKIPPED_BUDGET = "SKIPPED_BUDGET"
    SKIPPED_BACKPRESSURE = "SKIPPED_BACKPRESSURE"
    SKIPPED_PRE_FEATURE_BUDGET = "SKIPPED_PRE_FEATURE_BUDGET"


class Tier2Action(str, Enum):
    """Proactive mitigation actions from asynchronous Tier-2 neuro-symbolic Auditor."""

    PROACTIVE_REFUND = "PROACTIVE_REFUND"
    MERCHANT_ALERT = "MERCHANT_ALERT"
    CLEARING_HOLD_CONFIRM = "CLEARING_HOLD_CONFIRM"
    CLEAR_TRANSACTION = "CLEAR_TRANSACTION"


class AuthEvent(BaseModel):
    """Inbound payment authorization / clearing event on tx.auth.inbound (Table 1)."""

    tx_id: str
    card_token_hash: str
    merchant_id: str
    mcc: str
    amount_usd: float = Field(ge=0.0)
    currency: str = "USD"
    event_timestamp: float = Field(description="Event-time Unix epoch seconds")
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    channel: str = Field(default="card_not_present")
    device_trust_score: float = Field(default=0.85, ge=0.0, le=1.0)
    avs_match: bool = True
    cvv_match: bool = True
    is_international: bool = False
    prior_dispute_count_90d: int = Field(default=0, ge=0)
    merchant_dispute_rate_30d: float = Field(default=0.004, ge=0.0, le=1.0)
    card_age_days: int = Field(default=365, ge=0)
    # Optional metadata for replay evaluation (NEVER read by inference scorers or rules)
    ground_truth_fraud: Optional[int] = Field(default=None, exclude=False)
    dispute_category: Optional[str] = Field(default=None, exclude=False)
    regime: Optional[str] = Field(default=None, exclude=False)


class EnrichedFeatureVector(BaseModel):
    """Sliding-window velocity & contextual features emitted to tx.features.enriched (Section 3.1)."""

    tx_id: str
    card_token_hash: str
    merchant_id: str
    amount_usd: float
    # Multi-horizon velocity counts (1m, 15m, 1h, 24h)
    tx_count_1m: int
    tx_count_15m: int
    tx_count_1h: int
    tx_count_24h: int
    # Multi-horizon cumulative amounts
    cum_amount_1m: float
    cum_amount_15m: float
    cum_amount_1h: float
    cum_amount_24h: float
    # Distinct MCCs across horizons
    distinct_mcc_1h: int
    distinct_mcc_24h: int
    # Geographic velocity (km/h since last authorization on same card_token_hash)
    geo_velocity_kmh: float
    distance_from_prev_km: float
    seconds_since_prev_tx: float
    # Contextual authorization signals
    amount_to_24h_avg_ratio: float
    device_trust_score: float
    avs_match: int
    cvv_match: int
    is_international: int
    is_card_not_present: int
    prior_dispute_count_90d: int
    merchant_dispute_rate_30d: float
    card_age_days: int
    high_risk_mcc: int

    def to_model_array(self) -> list[float]:
        """Fixed deterministic 24-feature vector for Tier-1 ONNX inference (zero leakage)."""
        return [
            float(self.amount_usd),
            float(self.tx_count_1m),
            float(self.tx_count_15m),
            float(self.tx_count_1h),
            float(self.tx_count_24h),
            float(self.cum_amount_1m),
            float(self.cum_amount_15m),
            float(self.cum_amount_1h),
            float(self.cum_amount_24h),
            float(self.distinct_mcc_1h),
            float(self.distinct_mcc_24h),
            float(self.geo_velocity_kmh),
            float(self.distance_from_prev_km),
            float(self.seconds_since_prev_tx),
            float(self.amount_to_24h_avg_ratio),
            float(self.device_trust_score),
            float(self.avs_match),
            float(self.cvv_match),
            float(self.is_international),
            float(self.is_card_not_present),
            float(self.prior_dispute_count_90d),
            float(self.merchant_dispute_rate_30d),
            float(self.card_age_days),
            float(self.high_risk_mcc),
        ]

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "amount_usd",
            "tx_count_1m",
            "tx_count_15m",
            "tx_count_1h",
            "tx_count_24h",
            "cum_amount_1m",
            "cum_amount_15m",
            "cum_amount_1h",
            "cum_amount_24h",
            "distinct_mcc_1h",
            "distinct_mcc_24h",
            "geo_velocity_kmh",
            "distance_from_prev_km",
            "seconds_since_prev_tx",
            "amount_to_24h_avg_ratio",
            "device_trust_score",
            "avs_match",
            "cvv_match",
            "is_international",
            "is_card_not_present",
            "prior_dispute_count_90d",
            "merchant_dispute_rate_30d",
            "card_age_days",
            "high_risk_mcc",
        ]


class Tier1Output(BaseModel):
    """Output tuple sigma = (p_risk, u, status) from M_fast (Section 4.1)."""

    p_risk: float = Field(description="Calibrated risk probability in [0, 1] when status == OK")
    u: float = Field(description="Epistemic uncertainty estimate in [0, 1]")
    status: Tier1Status
    inference_ms: float = 0.0
    error_detail: Optional[str] = None


class SyncVerdict(BaseModel):
    """Terminal synchronous verdict published to tx.verdict.sync (Table 1 & Algorithm 1)."""

    tx_id: str
    card_token_hash: str
    merchant_id: str
    partition_id: int
    disposition: SyncDisposition
    terminal_state: FSMState = FSMState.V_SYNC_OUT
    path_taken: str
    p_risk: Optional[float] = None
    u: Optional[float] = None
    tier1_status: Tier1Status
    g_budget_passed: bool
    g_tau_passed: bool
    backpressure_active: bool = False
    escalated_async: bool = False
    rule_triggered: Optional[str] = None
    elapsed_ms: float
    w_commit_ms: float
    deadline_met: bool
    state_trace: list[FSMState]


class AsyncEscalationEvent(BaseModel):
    """Borderline context published non-blockingly to tx.escalate.async (partitioned by merchant_id)."""

    tx_id: str
    merchant_id: str
    card_token_hash: str
    event: AuthEvent
    features: EnrichedFeatureVector
    tier1_output: Tier1Output
    sync_disposition: SyncDisposition
    enqueued_at_monotonic: float


class Tier2MitigationResult(BaseModel):
    """Result from asynchronous Tier-2 neuro-symbolic Sentinel Recover Auditor."""

    tx_id: str
    merchant_id: str
    tier1_disposition: SyncDisposition
    action: Tier2Action
    risk_score_refined: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_summary: dict[str, Any]
    verification_passed: bool
    elapsed_ms: float
    within_budget: bool
