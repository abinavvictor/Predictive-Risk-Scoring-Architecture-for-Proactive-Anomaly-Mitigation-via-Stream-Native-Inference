"""Deterministic, SHA-256 Hash-Locked Payment Stream Replay Corpus Generator.

Constructs reproducible temporal payment authorization & clearing streams paired
with ground-truth chargeback outcomes (dispute_history) conforming to Section 5:
  - Extreme tail class imbalance (< 0.5% fraud/chargeback base rate)
  - Multi-horizon velocity anomalies (1m, 15m, 1h, 24h) & geographic velocity
  - Rare dispute categories stratified across pre-drift and post-concept-drift splits
  - Cryptographic SHA-256 split manifest for zero-tampering reproducibility

Transparency Note (Section 6): This generator produces a controlled synthetic
replay corpus for local architectural, latency-bound, and protocol validation;
it is NOT production payment network telemetry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.schema import AuthEvent, EnrichedFeatureVector
from src.state.rocksdb_store import PartitionedVelocityStateStore

NORMAL_MCCS = ["5411", "5812", "5912", "5541", "5311", "5999", "4111", "5732", "5651", "7011"]
HIGH_RISK_MCCS = ["5967", "7995", "6051", "4829", "5966", "6012", "5816"]

# Representative US/EU city coordinates for realistic cardholder home bases
CITY_COORDS = [
    (40.7128, -74.0060),  # New York
    (34.0522, -118.2437),  # Los Angeles
    (41.8781, -87.6298),  # Chicago
    (29.7604, -95.3698),  # Houston
    (37.7749, -122.4194),  # San Francisco
    (47.6062, -122.3321),  # Seattle
    (25.7617, -80.1918),  # Miami
    (51.5074, -0.1278),  # London
    (48.8566, 2.3522),  # Paris
    (52.5200, 13.4050),  # Berlin
]


@dataclass
class ReplayCorpus:
    """Chronologically partitioned replay events and SHA-256 manifest."""

    train_events: list[AuthEvent]
    val_events: list[AuthEvent]
    test_pre_drift_events: list[AuthEvent]
    test_post_drift_events: list[AuthEvent]
    manifest: dict[str, Any]


def _hash_events(events: list[AuthEvent]) -> str:
    h = hashlib.sha256()
    for ev in events:
        h.update(ev.model_dump_json().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def generate_replay_corpus(
    n_train: int = 16000,
    n_val: int = 4000,
    n_test_pre_drift: int = 6000,
    n_test_post_drift: int = 6000,
    base_fraud_rate: float = 0.0032,
    seed: int = 20260417,
    manifest_dir: str | Path | None = None,
) -> ReplayCorpus:
    """Generate deterministic temporal payment stream with <0.5% rare-tail fraud & drift."""
    if not (0.001 <= base_fraud_rate < 0.005):
        raise ValueError("base_fraud_rate must lie in [0.001, 0.005) per Section 1 & 5.2.")

    rng = np.random.default_rng(seed)
    n_cards = 850
    n_merchants = 220

    # Fixed cardholder home locations & ages
    card_ids = [hashlib.sha256(f"card_{i}".encode()).hexdigest()[:20] for i in range(n_cards)]
    card_home = [CITY_COORDS[int(rng.integers(0, len(CITY_COORDS)))] for _ in range(n_cards)]
    card_age = [int(rng.integers(30, 1800)) for _ in range(n_cards)]

    merchant_ids = [f"mrc_{i:04d}" for i in range(n_merchants)]
    # Designate 12 merchants as elevated-dispute / collusion-prone in post-drift regime
    collusion_merchants = set(merchant_ids[:12])
    merchant_base_dispute = {
        mid: (float(rng.uniform(0.024, 0.055)) if mid in collusion_merchants else float(rng.uniform(0.001, 0.009)))
        for mid in merchant_ids
    }

    total = n_train + n_val + n_test_pre_drift + n_test_post_drift
    all_events: list[AuthEvent] = []
    current_ts = 1760000000.0  # Fixed deterministic epoch start

    # Track recent card event times to allow genuine velocity-burst injection
    burst_queue: list[tuple[int, float, str, tuple[float, float], str]] = []

    for idx in range(total):
        if idx < n_train:
            regime = "train_pre_drift"
        elif idx < n_train + n_val:
            regime = "val_pre_drift"
        elif idx < n_train + n_val + n_test_pre_drift:
            regime = "test_pre_drift"
        else:
            regime = "test_post_drift"

        is_post_drift = regime == "test_post_drift"
        current_ts += float(rng.exponential(scale=14.0))

        # Drain scheduled burst/slow-burn follow-up events first
        if burst_queue and burst_queue[0][1] <= current_ts:
            c_idx, b_ts, cat, (lat, lon), m_id = burst_queue.pop(0)
            ev_ts = b_ts
            is_fraud = 1
            dispute_category = cat
            if cat == "card_testing_burst":
                amount = float(np.round(rng.uniform(45.0, 290.0), 2))
                mcc = str(rng.choice(HIGH_RISK_MCCS))
                dev_trust = float(np.round(rng.uniform(0.18, 0.45), 3))
                avs, cvv = bool(rng.random() < 0.35), bool(rng.random() < 0.30)
                intl = bool(rng.random() < 0.55)
                prior_disp = int(rng.integers(0, 2))
                c_age = card_age[c_idx]
            elif cat == "slow_burn_multi_mcc":
                amount = float(np.round(rng.uniform(110.0, 420.0), 2))
                mcc = str(rng.choice(NORMAL_MCCS + HIGH_RISK_MCCS))
                dev_trust = float(np.round(rng.uniform(0.38, 0.60), 3))
                avs, cvv = True, bool(rng.random() < 0.80)
                intl = bool(rng.random() < 0.40)
                prior_disp = int(rng.integers(0, 2))
                c_age = int(rng.integers(15, 120))
            else:
                amount = float(np.round(rng.uniform(220.0, 780.0), 2))
                mcc = str(rng.choice(HIGH_RISK_MCCS))
                dev_trust = float(np.round(rng.uniform(0.40, 0.68), 3))
                avs, cvv = True, True
                intl = False
                prior_disp = int(rng.integers(1, 3))
                c_age = card_age[c_idx]

            all_events.append(
                AuthEvent(
                    tx_id=f"tx_{idx:07d}",
                    card_token_hash=card_ids[c_idx],
                    merchant_id=m_id,
                    mcc=mcc,
                    amount_usd=amount,
                    event_timestamp=round(ev_ts, 3),
                    latitude=round(lat, 5),
                    longitude=round(lon, 5),
                    channel="card_not_present",
                    device_trust_score=dev_trust,
                    avs_match=avs,
                    cvv_match=cvv,
                    is_international=intl,
                    prior_dispute_count_90d=prior_disp,
                    merchant_dispute_rate_30d=round(merchant_base_dispute[m_id], 5),
                    card_age_days=c_age,
                    ground_truth_fraud=is_fraud,
                    dispute_category=dispute_category,
                    regime=regime,
                )
            )
            continue

        c_idx = int(rng.integers(0, n_cards))
        home_lat, home_lon = card_home[c_idx]
        is_fraud = 1 if float(rng.random()) < base_fraud_rate else 0

        if is_fraud == 0:
            # Benign transaction with realistic feature overlap (travelers, digital goods,
            # moderate device trust, occasional AVS/CVV typos, new cards) so static GBDTs face
            # genuine gray-zone ambiguity rather than trivial synthetic separability.
            dispute_category = "none"
            m_id = merchant_ids[int(rng.integers(12, n_merchants))]
            if float(rng.random()) < 0.045:
                m_id = merchant_ids[int(rng.integers(0, 12))]
            amount = float(np.round(np.exp(rng.normal(3.85, 0.95)), 2))
            amount = min(2500.0, max(2.50, amount))
            mcc = str(rng.choice(NORMAL_MCCS))
            if float(rng.random()) < 0.11:
                mcc = str(rng.choice(HIGH_RISK_MCCS))
            # Mild local jitter around cardholder home + occasional legitimate travel
            if float(rng.random()) < 0.02:
                trip = CITY_COORDS[int(rng.integers(0, len(CITY_COORDS)))]
                lat = trip[0] + float(rng.normal(0.0, 0.10))
                lon = trip[1] + float(rng.normal(0.0, 0.10))
            else:
                lat = home_lat + float(rng.normal(0.0, 0.10))
                lon = home_lon + float(rng.normal(0.0, 0.10))
            channel = "card_not_present" if float(rng.random()) < 0.65 else "card_present"
            dev_trust = float(np.round(np.clip(rng.normal(0.76, 0.17), 0.18, 0.99), 3))
            avs = bool(rng.random() < 0.93)
            cvv = bool(rng.random() < 0.95)
            intl = bool(rng.random() < 0.12)
            prior_disp = 1 if float(rng.random()) < 0.06 else 0
            c_age = card_age[c_idx]
        else:
            # Rare tail-distribution fraud / chargeback categories (<0.5% total)
            if not is_post_drift:
                cat = str(
                    rng.choice(
                        ["card_testing_burst", "impossible_travel_ato", "friendly_fraud_borderline"],
                        p=[0.42, 0.36, 0.22],
                    )
                )
            else:
                # Post-concept-drift introduces emerging adversarial tactics:
                # slow-burn multi-MCC probing and merchant-collusion clusters
                cat = str(
                    rng.choice(
                        [
                            "card_testing_burst",
                            "impossible_travel_ato",
                            "slow_burn_multi_mcc",
                            "merchant_collusion_cluster",
                            "friendly_fraud_borderline",
                        ],
                        p=[0.18, 0.17, 0.25, 0.25, 0.15],
                    )
                )

            dispute_category = cat
            if cat == "card_testing_burst":
                m_id = merchant_ids[int(rng.integers(0, 40))]
                amount = float(np.round(rng.uniform(35.0, 310.0), 2))
                mcc = str(rng.choice(HIGH_RISK_MCCS))
                lat = home_lat + float(rng.normal(0.0, 0.25))
                lon = home_lon + float(rng.normal(0.0, 0.25))
                channel = "card_not_present"
                dev_trust = float(np.round(rng.uniform(0.15, 0.42), 3))
                avs = bool(rng.random() < 0.35)
                cvv = bool(rng.random() < 0.30)
                intl = bool(rng.random() < 0.50)
                prior_disp = int(rng.integers(0, 2))
                c_age = int(rng.integers(5, 180))
                # Schedule 1 rapid follow-up hit within 25s
                burst_queue.append((c_idx, current_ts + float(rng.uniform(4.0, 25.0)), cat, (lat, lon), m_id))
            elif cat == "impossible_travel_ato":
                m_id = merchant_ids[int(rng.integers(0, n_merchants))]
                # Pick distant city > 2000 km away
                far_city = CITY_COORDS[(CITY_COORDS.index((home_lat, home_lon)) + 5) % len(CITY_COORDS)]
                lat, lon = far_city[0] + float(rng.normal(0.0, 0.05)), far_city[1] + float(rng.normal(0.0, 0.05))
                amount = float(np.round(rng.uniform(280.0, 1450.0), 2))
                mcc = str(rng.choice(HIGH_RISK_MCCS + NORMAL_MCCS[:2]))
                channel = "card_not_present"
                dev_trust = float(np.round(rng.uniform(0.20, 0.52), 3))
                avs = bool(rng.random() < 0.45)
                cvv = bool(rng.random() < 0.55)
                intl = True
                prior_disp = int(rng.integers(0, 2))
                c_age = card_age[c_idx]
            elif cat == "slow_burn_multi_mcc":
                # Subtle post-drift tactic: camouflages inside benign card-level features
                m_id = merchant_ids[int(rng.integers(0, 60))]
                amount = float(np.round(rng.uniform(85.0, 340.0), 2))
                mcc = str(rng.choice(NORMAL_MCCS))
                lat = home_lat + float(rng.normal(0.0, 0.25))
                lon = home_lon + float(rng.normal(0.0, 0.25))
                channel = "card_not_present"
                dev_trust = float(np.round(rng.uniform(0.46, 0.68), 3))
                avs = True
                cvv = bool(rng.random() < 0.85)
                intl = bool(rng.random() < 0.25)
                prior_disp = 1 if float(rng.random()) < 0.35 else 0
                c_age = int(rng.integers(12, 44))
                # Enqueue slow-burn probing across distinct MCCs within 15m-2h
                for k_step in range(2):
                    burst_queue.append(
                        (c_idx, current_ts + float(rng.uniform(120.0, 900.0)) * (k_step + 1), cat, (lat, lon), m_id)
                    )
            elif cat == "merchant_collusion_cluster":
                # Merchant-partitioned anomaly: looks largely benign on card-level features,
                # concentrated on collusion merchants detectable via merchant_id-partitioned Tier-2
                m_id = merchant_ids[int(rng.integers(0, 12))]
                amount = float(np.round(rng.uniform(190.0, 640.0), 2))
                mcc = str(rng.choice(NORMAL_MCCS + HIGH_RISK_MCCS[:2]))
                lat = home_lat + float(rng.normal(0.0, 0.12))
                lon = home_lon + float(rng.normal(0.0, 0.12))
                channel = "card_not_present"
                dev_trust = float(np.round(rng.uniform(0.54, 0.78), 3))
                avs = True
                cvv = True
                intl = bool(rng.random() < 0.20)
                prior_disp = 1 if float(rng.random()) < 0.25 else 0
                c_age = int(rng.integers(14, 45))
            else:
                # friendly_fraud_borderline: legitimate cardholder with prior dispute history & spend spike
                m_id = merchant_ids[int(rng.integers(0, 80))]
                amount = float(np.round(rng.uniform(220.0, 760.0), 2))
                mcc = str(rng.choice(HIGH_RISK_MCCS + NORMAL_MCCS[:3]))
                lat = home_lat + float(rng.normal(0.0, 0.08))
                lon = home_lon + float(rng.normal(0.0, 0.08))
                channel = "card_not_present"
                dev_trust = float(np.round(rng.uniform(0.58, 0.84), 3))
                avs = True
                cvv = True
                intl = False
                prior_disp = int(rng.integers(1, 3))
                c_age = card_age[c_idx]

        all_events.append(
            AuthEvent(
                tx_id=f"tx_{idx:07d}",
                card_token_hash=card_ids[c_idx],
                merchant_id=m_id,
                mcc=mcc,
                amount_usd=amount,
                event_timestamp=round(current_ts, 3),
                latitude=round(max(-89.9, min(89.9, lat)), 5),
                longitude=round(max(-179.9, min(179.9, lon)), 5),
                channel=channel,
                device_trust_score=dev_trust,
                avs_match=avs,
                cvv_match=cvv,
                is_international=intl,
                prior_dispute_count_90d=prior_disp,
                merchant_dispute_rate_30d=round(merchant_base_dispute[m_id], 5),
                card_age_days=c_age,
                ground_truth_fraud=is_fraud,
                dispute_category=dispute_category,
                regime=regime,
            )
        )

    # Sort strictly chronologically to guarantee causal event-time replay
    all_events.sort(key=lambda e: e.event_timestamp)
    train_events = all_events[:n_train]
    val_events = all_events[n_train : n_train + n_val]
    test_pre = all_events[n_train + n_val : n_train + n_val + n_test_pre_drift]
    test_post = all_events[n_train + n_val + n_test_pre_drift :]

    def _split_stats(evts: list[AuthEvent]) -> dict[str, Any]:
        pos = sum(1 for e in evts if e.ground_truth_fraud == 1)
        cats: dict[str, int] = {}
        for e in evts:
            if e.ground_truth_fraud == 1:
                c = e.dispute_category or "unknown"
                cats[c] = cats.get(c, 0) + 1
        return {
            "count": len(evts),
            "positives": pos,
            "prevalence": round(pos / max(1, len(evts)), 6),
            "categories": cats,
            "sha256": _hash_events(evts),
        }

    manifest = {
        "corpus_type": "deterministic_synthetic_replay_benchmark",
        "transparency_notice": (
            "Controlled synthetic payment-stream replay corpus engineered to validate "
            "S_stream formal bounds, burst stability, and rare-tail (<0.5%) protocol metrics; "
            "not production payment network telemetry (Section 6)."
        ),
        "seed": seed,
        "base_fraud_rate_target": base_fraud_rate,
        "splits": {
            "train": _split_stats(train_events),
            "val": _split_stats(val_events),
            "test_pre_drift": _split_stats(test_pre),
            "test_post_drift": _split_stats(test_post),
        },
    }

    if manifest_dir is not None:
        out_dir = Path(manifest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "corpus_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    return ReplayCorpus(
        train_events=train_events,
        val_events=val_events,
        test_pre_drift_events=test_pre,
        test_post_drift_events=test_post,
        manifest=manifest,
    )


def materialize_feature_matrix(
    events: list[AuthEvent],
    state_store: PartitionedVelocityStateStore | None = None,
) -> tuple[np.ndarray, np.ndarray, list[EnrichedFeatureVector]]:
    """Replay events causally through the RocksDB velocity state store into (X, y, features)."""
    store = state_store or PartitionedVelocityStateStore(num_partitions=12, emit_changelog=False)
    feats: list[EnrichedFeatureVector] = []
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    for ev in events:
        f = store.extract_and_update(ev)
        feats.append(f)
        X_rows.append(f.to_model_array())
        y_rows.append(int(ev.ground_truth_fraud or 0))
    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int64), feats
