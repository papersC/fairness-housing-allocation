"""
Synthetic Public Housing Allocation Benchmark Generator.

NOTE: This module generates a controlled synthetic benchmark dataset strictly for
reproducible algorithmic evaluation. It does not use real government records or PII.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


GROUP_NAMES: Dict[int, str] = {
    0: "G0: Majority Urban",
    1: "G1: Low-Income Migrant",
    2: "G2: Single-Parent Household",
    3: "G3: Elderly / Disability",
}

GROUP_PROBS: np.ndarray = np.array([0.40, 0.25, 0.20, 0.15])


@dataclass
class ApplicantBatch:
    round_id: int
    applicant_ids: np.ndarray          # (N,) int
    groups: np.ndarray                 # (N,) int in {0, 1, 2, 3}
    true_urgency: np.ndarray           # (N,) float in [0, 1]
    features: np.ndarray               # (N, 6) observable features
    waitlist_tenure: np.ndarray        # (N,) normalized tenure [0, 1]
    proxy_penalty: np.ndarray          # (N,) hidden administrative proxy penalty
    high_need_label: np.ndarray        # (N,) bool (true_urgency >= threshold)


def generate_round_applicants(
    round_id: int,
    n_applicants: int,
    rng: np.random.Generator,
    drift_start_round: int = 4,
    drift_magnitude: float = 0.20,
    high_need_threshold: float = 0.58,
) -> ApplicantBatch:
    """
    Generate one round of synthetic public housing applicants.

    Features (6 dimensions):
        0: income_burden       (rent-to-income ratio, normalized [0, 1])
        1: household_crowding  (dependents per room, normalized [0, 1])
        2: displacement_risk   (eviction/instability score, [0, 1])
        3: medical_vulnerability (chronic/disability need, [0, 1])
        4: waitlist_tenure     (normalized waiting months, [0, 1])
        5: doc_completeness    (administrative/digital documentation proxy, [0, 1])

    From `drift_start_round` onward, an unmodeled administrative proxy drift
    systematically penalizes G1 (Low-Income Migrant) and G2 (Single-Parent)
    on observable documentation/credit proxies without reducing their true urgency.
    """
    groups = rng.choice(len(GROUP_PROBS), size=n_applicants, p=GROUP_PROBS)
    applicant_ids = np.arange(round_id * n_applicants, (round_id + 1) * n_applicants)

    # Base need profiles by stratum (reflecting realistic structural housing need)
    group_base_need = np.array([0.52, 0.54, 0.55, 0.56])
    base = group_base_need[groups]

    income_burden = np.clip(base + rng.normal(0.0, 0.16, n_applicants), 0.05, 0.99)
    crowding = np.clip(base + rng.normal(0.0, 0.17, n_applicants), 0.05, 0.99)
    displacement = np.clip(base + rng.normal(0.0, 0.18, n_applicants), 0.05, 0.99)
    medical = np.clip(
        np.where(groups == 3, 0.64, 0.44) + rng.normal(0.0, 0.18, n_applicants),
        0.02,
        0.99,
    )
    tenure = np.clip(rng.beta(2.0, 2.5, n_applicants), 0.02, 0.99)

    # True latent housing urgency (ground truth for evaluation)
    true_weights = np.array([0.30, 0.22, 0.23, 0.15, 0.10])
    true_urgency = (
        true_weights[0] * income_burden
        + true_weights[1] * crowding
        + true_weights[2] * displacement
        + true_weights[3] * medical
        + true_weights[4] * tenure
    )
    true_urgency = np.clip(true_urgency + rng.normal(0.0, 0.03, n_applicants), 0.0, 1.0)

    # Administrative documentation / digital-credit proxy (biased after drift_start_round)
    doc_completeness = np.clip(
        0.72 - 0.10 * (groups == 1) - 0.08 * (groups == 2) + rng.normal(0.0, 0.12, n_applicants),
        0.05,
        0.99,
    )

    proxy_penalty = np.zeros(n_applicants, dtype=float)
    if round_id >= drift_start_round:
        # Ramp-in proxy bias drift affecting G1 and G2
        ramp = min(1.0, (round_id - drift_start_round + 1) / 2.0)
        proxy_penalty = np.where(
            groups == 1,
            drift_magnitude * ramp,
            np.where(groups == 2, 0.85 * drift_magnitude * ramp, 0.0),
        )
        doc_completeness = np.clip(doc_completeness - proxy_penalty * 1.4, 0.05, 0.99)

    features = np.column_stack(
        [income_burden, crowding, displacement, medical, tenure, doc_completeness]
    )
    high_need_label = true_urgency >= high_need_threshold

    return ApplicantBatch(
        round_id=round_id,
        applicant_ids=applicant_ids,
        groups=groups,
        true_urgency=true_urgency,
        features=features,
        waitlist_tenure=tenure,
        proxy_penalty=proxy_penalty,
        high_need_label=high_need_label,
    )


def generate_multi_round_dataset(
    n_rounds: int = 12,
    n_per_round: int = 500,
    seed: int = 42,
    drift_start_round: int = 4,
    drift_magnitude: float = 0.20,
) -> List[ApplicantBatch]:
    """Generate a reproducible multi-round synthetic housing allocation benchmark."""
    rng = np.random.default_rng(seed)
    return [
        generate_round_applicants(
            round_id=t,
            n_applicants=n_per_round,
            rng=rng,
            drift_start_round=drift_start_round,
            drift_magnitude=drift_magnitude,
        )
        for t in range(n_rounds)
    ]
