"""
FairChain-MAS: Multi-Agent Orchestration & Fairness-Audit Engine.

Implements the four specialized agents:
  1. EligibilityAgent       (A_elig)   - Policy-weighted eligibility scoring
  2. SentimentAnalysisAgent (A_sent)   - Citizen interaction sentiment & drift detection
  3. FairnessAuditAgent     (A_fair)   - Group fairness optimization & proxy-drift audit
  4. AppealReviewAgent      (A_appeal) - Counterfactual appeal review & override
and evaluates five system configurations (B1-B5).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

from src.dataset import ApplicantBatch, GROUP_NAMES
from src.blockchain import PermissionedLedger


def compute_fairness_metrics(
    batch: ApplicantBatch,
    allocations: np.ndarray,
    group_sentiments: Dict[int, float],
) -> Dict[str, float]:
    """Compute ground-truth DP, EO, PSE, and normalized true-urgency utility."""
    groups = batch.groups
    n_groups = len(GROUP_NAMES)

    # Demographic Parity Disparity (Delta_DP)
    sel_rates = []
    eo_rates = []
    for g in range(n_groups):
        mask = groups == g
        sel_rates.append(float(np.mean(allocations[mask])) if np.any(mask) else 0.0)
        hn_mask = mask & batch.high_need_label
        eo_rates.append(float(np.mean(allocations[hn_mask])) if np.any(hn_mask) else 0.0)

    dp_disp = float(max(sel_rates) - min(sel_rates))
    eo_disp = float(max(eo_rates) - min(eo_rates))

    sent_vals = [group_sentiments[g] for g in range(n_groups)]
    pse_gap = float(max(sent_vals) - min(sent_vals))
    mean_sent = float(np.mean(sent_vals))

    # Normalized Social Utility (fraction of oracle top-K true urgency captured)
    k = int(np.sum(allocations))
    if k > 0:
        oracle_sum = float(np.sum(np.sort(batch.true_urgency)[-k:]))
        achieved_sum = float(np.sum(batch.true_urgency[allocations == 1]))
        norm_utility = achieved_sum / max(oracle_sum, 1e-9)
    else:
        norm_utility = 0.0

    return {
        "dp_disparity": dp_disp,
        "eo_disparity": eo_disp,
        "pse_gap": pse_gap,
        "mean_sentiment": mean_sent,
        "norm_utility": norm_utility,
        "min_group_eo": float(min(eo_rates)),
        "max_group_eo": float(max(eo_rates)),
    }


class EligibilityAgent:
    """Computes observable eligibility scores from administrative features."""

    def __init__(self):
        # Initial policy weights across the 6 observable features:
        # [income_burden, crowding, displacement, medical, tenure, doc_completeness]
        self.base_weights = np.array([0.23, 0.17, 0.18, 0.12, 0.08, 0.22], dtype=float)
        self.weights = self.base_weights.copy()

    def score(self, batch: ApplicantBatch) -> np.ndarray:
        raw = batch.features @ self.weights
        return np.clip(raw, 0.0, 1.0)

    def recalibrate_proxy_weight(self, gain: float) -> None:
        """
        Triggered by Sentiment-Informed Audit: reduces reliance on the drifting
        administrative documentation proxy (feature 5) and redistributes weight
        proportionally to core housing-need features (0-4).
        """
        old_doc_w = self.weights[5]
        target_doc_w = 0.02
        new_doc_w = old_doc_w - gain * (old_doc_w - target_doc_w)
        freed = old_doc_w - new_doc_w
        self.weights[5] = new_doc_w
        core_sum = np.sum(self.weights[:5])
        self.weights[:5] += freed * (self.weights[:5] / core_sum)


class SentimentAnalysisAgent:
    """
    Processes multi-channel citizen interaction signals (applications, inquiries,
    appeals, post-decision feedback) to compute group sentiment polarity in [-1, 1]
    and detect procedural injustice / bias drift via EWMA monitoring.
    """

    def __init__(
        self,
        ewma_alpha: float = 0.45,
        pse_threshold: float = 0.12,
        min_sent_threshold: float = 0.05,
    ):
        self.ewma_alpha = ewma_alpha
        self.pse_threshold = pse_threshold
        self.min_sent_threshold = min_sent_threshold
        self.ewma_sent: Dict[int, float] = {g: 0.35 for g in GROUP_NAMES}

    def evaluate_citizen_sentiment(
        self,
        batch: ApplicantBatch,
        allocations: np.ndarray,
        appeals_overturned_mask: np.ndarray,
        blockchain_transparency: bool,
        rng: np.random.Generator,
    ) -> Tuple[Dict[int, float], float, List[int], np.ndarray]:
        """
        Simulate citizen sentiment polarity sigma_i in [-1, 1] for each applicant i:
        - Allocated applicants express positive sentiment (+0.55 to +0.85).
        - Denied low-need applicants express mildly neutral sentiment (-0.05 to +0.10).
        - Denied high-need applicants (procedural dissonance, especially when penalized
          by proxy bias) express strong negative sentiment (-0.75 to -0.45).
        - Overturned appeals and verifiable blockchain explanations improve procedural
          trust (+0.12 for transparent auditability; +0.45 for successful appeal).
        """
        n = len(batch.applicant_ids)
        indiv_sent = np.zeros(n, dtype=float)

        trans_bonus = 0.10 if blockchain_transparency else 0.0

        for i in range(n):
            if allocations[i] == 1:
                base = 0.62 + 0.18 * batch.true_urgency[i] + trans_bonus
            elif appeals_overturned_mask[i]:
                base = 0.42 + trans_bonus
            else:
                if batch.high_need_label[i]:
                    # High procedural injustice dissonance when genuinely urgent household is denied
                    dissonance = 0.58 + 1.15 * batch.proxy_penalty[i]
                    base = -dissonance + 0.5 * trans_bonus
                else:
                    base = 0.04 - 0.35 * batch.proxy_penalty[i] + 0.5 * trans_bonus
            indiv_sent[i] = float(np.clip(base + rng.normal(0.0, 0.08), -1.0, 1.0))

        group_sent: Dict[int, float] = {}
        flagged_groups: List[int] = []
        for g in GROUP_NAMES:
            mask = batch.groups == g
            g_mean = float(np.mean(indiv_sent[mask])) if np.any(mask) else 0.0
            group_sent[g] = g_mean
            self.ewma_sent[g] = (
                self.ewma_alpha * g_mean + (1.0 - self.ewma_alpha) * self.ewma_sent[g]
            )

        pse_gap = float(max(group_sent.values()) - min(group_sent.values()))
        max_sent = max(group_sent.values())
        for g in GROUP_NAMES:
            if (max_sent - group_sent[g] > self.pse_threshold) or (
                self.ewma_sent[g] < self.min_sent_threshold
            ):
                flagged_groups.append(g)

        return group_sent, pse_gap, flagged_groups, indiv_sent


class FairnessAuditAgent:
    """
    Solves fairness-constrained allocation via dual-ascent group calibration
    and conducts sentiment-triggered proxy-drift audits.
    """

    def __init__(self, eps_dp: float = 0.06, eps_eo: float = 0.06):
        self.eps_dp = eps_dp
        self.eps_eo = eps_eo
        self.group_calibration = np.zeros(len(GROUP_NAMES), dtype=float)

    def _select_top_k(self, scores: np.ndarray, k: int) -> np.ndarray:
        alloc = np.zeros(len(scores), dtype=int)
        top_idx = np.argsort(-scores)[:k]
        alloc[top_idx] = 1
        return alloc

    def optimize_allocation(
        self,
        batch: ApplicantBatch,
        raw_scores: np.ndarray,
        capacity: int,
        use_fairness_constraints: bool = True,
        sentiment_calibrated: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Compute allocation vector of size N with sum = capacity.

        Note on realism:
        - Without sentiment-informed audit, the fairness agent only observes `raw_scores`
          to estimate which applicants are high-need (observed threshold = 60th percentile
          of raw_scores). Under hidden proxy drift, raw_scores systematically under-estimate
          G1 and G2 need, blinding static EO checks!
        - With sentiment-informed audit, the agent has recalibrated proxy weights AND
          applies sentiment-guided group offsets `self.group_calibration`.
        """
        if not use_fairness_constraints:
            alloc = self._select_top_k(raw_scores, capacity)
            return alloc, 0.0, 0.0

        # Proxy high-need indicator estimated from current eligibility scores
        score_thresh = float(np.quantile(raw_scores, 0.52))
        est_high_need = raw_scores >= score_thresh

        lambdas = self.group_calibration.copy() if sentiment_calibrated else np.zeros(len(GROUP_NAMES))
        best_alloc = None
        best_viol = 1e9
        best_dp, best_eo = 1.0, 1.0

        for step in range(120):
            adj_scores = raw_scores + lambdas[batch.groups]
            alloc = self._select_top_k(adj_scores, capacity)

            dp_rates = np.array([
                np.mean(alloc[batch.groups == g]) for g in GROUP_NAMES
            ])
            eo_rates = np.array([
                np.mean(alloc[(batch.groups == g) & est_high_need])
                if np.any((batch.groups == g) & est_high_need)
                else np.mean(alloc[batch.groups == g])
                for g in GROUP_NAMES
            ])

            dp_disp = float(np.max(dp_rates) - np.min(dp_rates))
            eo_disp = float(np.max(eo_rates) - np.min(eo_rates))
            viol = max(0.0, dp_disp - self.eps_dp) + max(0.0, eo_disp - self.eps_eo)

            if viol < best_viol:
                best_viol = viol
                best_alloc = alloc.copy()
                best_dp, best_eo = dp_disp, eo_disp

            if dp_disp <= self.eps_dp and eo_disp <= self.eps_eo:
                return alloc, dp_disp, eo_disp

            # Projected dual-ascent update toward group parity & equalized opportunity
            lr = 0.25 / (1.0 + 0.03 * step)
            if dp_disp > self.eps_dp:
                lambdas += 0.9 * lr * (np.mean(dp_rates) - dp_rates)
            if eo_disp > self.eps_eo:
                lambdas += 1.1 * lr * (np.mean(eo_rates) - eo_rates)
            lambdas -= np.mean(lambdas)

        return best_alloc, best_dp, best_eo

    def update_from_sentiment_audit(
        self,
        group_sentiments: Dict[int, float],
        flagged_groups: List[int],
        gain: float = 0.6,
    ) -> None:
        """Adjust group calibration offsets when sentiment drift flags procedural disparity."""
        if not flagged_groups:
            # Gentle decay when equitable
            self.group_calibration *= 0.85
            return
        mean_s = float(np.mean(list(group_sentiments.values())))
        for g in GROUP_NAMES:
            gap = mean_s - group_sentiments[g]
            self.group_calibration[g] = float(
                np.clip(0.75 * self.group_calibration[g] + 0.16 * gain * gap, -0.10, 0.12)
            )
        self.group_calibration -= np.mean(self.group_calibration)


class AppealReviewAgent:
    """
    Reviews contested denials via counterfactual proxy-free verification,
    prioritizing applicants from sentiment-flagged groups within a reserved quota.
    """

    def __init__(self, appeal_quota_ratio: float = 0.05):
        self.appeal_quota_ratio = appeal_quota_ratio

    def process_appeals(
        self,
        batch: ApplicantBatch,
        allocations: np.ndarray,
        flagged_groups: List[int],
        capacity: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Simulate appeals filed by denied high-need applicants and overturn verified
        cases (re-allocating from lowest-urgency borderline slots or reserved buffer).
        """
        n = len(batch.applicant_ids)
        overturned_mask = np.zeros(n, dtype=bool)
        updated_alloc = allocations.copy()

        denied_high_need = np.where((allocations == 0) & batch.high_need_label)[0]
        if len(denied_high_need) == 0:
            return updated_alloc, overturned_mask, 0

        # Priority score for appeal review: true need + bonus if from sentiment-flagged group
        priorities = []
        for idx in denied_high_need:
            if rng.random() < 0.45:  # ~45% of denied high-need applicants file an appeal
                flag_bonus = 0.15 if int(batch.groups[idx]) in flagged_groups else 0.0
                # Counterfactual check recovers true need with small estimation noise
                cf_score = batch.true_urgency[idx] + rng.normal(0.0, 0.025) + flag_bonus
                priorities.append((cf_score, idx))

        if not priorities:
            return updated_alloc, overturned_mask, 0

        priorities.sort(reverse=True, key=lambda x: x[0])
        max_overrides = max(1, int(round(self.appeal_quota_ratio * capacity)))
        selected_appeals = [idx for _, idx in priorities[:max_overrides]]

        for idx in selected_appeals:
            updated_alloc[idx] = 1
            overturned_mask[idx] = True

        return updated_alloc, overturned_mask, len(priorities)


def run_single_system(
    method_name: str,
    batches: List[ApplicantBatch],
    capacity_per_round: int = 160,
    eps_dp: float = 0.06,
    eps_eo: float = 0.06,
    sentiment_gain: float = 0.65,
    seed: int = 42,
) -> Dict:
    """
    Execute one of the 5 system configurations across all rounds:
      - B1_FIFO:        Rule-based waitlist tenure queue
      - B2_GreedyML:    Unconstrained ML/agent eligibility maximization
      - B3_StaticFair:  Static fairness-constrained optimization (no sentiment/blockchain)
      - B4_NoSentiment: FairChain-MAS ablation without citizen sentiment feedback
      - B5_FairChain:   Proposed Sentiment-Informed FairChain-MAS on permissioned blockchain
    """
    rng = np.random.default_rng(seed)
    elig_agent = EligibilityAgent()
    sent_agent = SentimentAnalysisAgent(pse_threshold=0.12)
    fair_agent = FairnessAuditAgent(eps_dp=eps_dp, eps_eo=eps_eo)
    appeal_agent = AppealReviewAgent(appeal_quota_ratio=0.05)
    ledger = PermissionedLedger(max_dp=eps_dp, max_eo=eps_eo, max_pse=0.12, n_validators=8)

    round_records = []
    flagged_groups: List[int] = []
    audits_triggered = 0

    for batch in batches:
        t = batch.round_id
        raw_scores = elig_agent.score(batch)

        if method_name == "B1_FIFO":
            # Traditional FIFO waitlist tenure with basic income-burden eligibility cutoff
            eligible_mask = batch.features[:, 0] >= 0.35
            queue_score = np.where(eligible_mask, batch.waitlist_tenure, -1.0)
            alloc = fair_agent._select_top_k(queue_score, capacity_per_round)
            overturned = np.zeros(len(batch.applicant_ids), dtype=bool)
            n_appeals = 0
            bc_trans = False

        elif method_name == "B2_GreedyML":
            alloc, _, _ = fair_agent.optimize_allocation(
                batch, raw_scores, capacity_per_round, use_fairness_constraints=False
            )
            overturned = np.zeros(len(batch.applicant_ids), dtype=bool)
            n_appeals = 0
            bc_trans = False

        elif method_name == "B3_StaticFair":
            alloc, _, _ = fair_agent.optimize_allocation(
                batch,
                raw_scores,
                capacity_per_round,
                use_fairness_constraints=True,
                sentiment_calibrated=False,
            )
            overturned = np.zeros(len(batch.applicant_ids), dtype=bool)
            n_appeals = 0
            bc_trans = False

        elif method_name == "B4_NoSentiment":
            # Reserve 5% for appeals so total allocated matches capacity
            main_cap = int(round(capacity_per_round * 0.95))
            alloc, est_dp, est_eo = fair_agent.optimize_allocation(
                batch,
                raw_scores,
                main_cap,
                use_fairness_constraints=True,
                sentiment_calibrated=False,
            )
            alloc, overturned, n_appeals = appeal_agent.process_appeals(
                batch, alloc, [], capacity_per_round, rng
            )
            bc_trans = True
            ledger.commit_allocation_batch(
                t, batch.applicant_ids, alloc, est_dp, est_eo, 0.0, n_appeals, True, rng
            )

        elif method_name == "B5_FairChain":
            main_cap = int(round(capacity_per_round * 0.95))
            alloc, est_dp, est_eo = fair_agent.optimize_allocation(
                batch,
                raw_scores,
                main_cap,
                use_fairness_constraints=True,
                sentiment_calibrated=True,
            )
            alloc, overturned, n_appeals = appeal_agent.process_appeals(
                batch, alloc, flagged_groups, capacity_per_round, rng
            )
            bc_trans = True
        else:
            raise ValueError(f"Unknown method: {method_name}")

        # Evaluate citizen sentiment after decisions
        group_sent, pse_gap, new_flagged, _ = sent_agent.evaluate_citizen_sentiment(
            batch, alloc, overturned, blockchain_transparency=bc_trans, rng=rng
        )

        # Ground-truth fairness & utility evaluation
        metrics = compute_fairness_metrics(batch, alloc, group_sent)

        # For FairChain-MAS: commit on-chain & trigger sentiment-driven audit recalibration
        audit_fired = False
        if method_name == "B5_FairChain":
            committed, rec = ledger.commit_allocation_batch(
                t,
                batch.applicant_ids,
                alloc,
                est_dp,
                est_eo,
                pse_gap,
                n_appeals,
                enforce_invariants=True,
                rng=rng,
            )
            flagged_groups = new_flagged
            if (rec is not None and rec.audit_triggered) or len(flagged_groups) > 0:
                audit_fired = True
                audits_triggered += 1
                elig_agent.recalibrate_proxy_weight(gain=sentiment_gain)
                fair_agent.update_from_sentiment_audit(
                    group_sent, flagged_groups, gain=sentiment_gain
                )

        metrics["round_id"] = t
        metrics["appeals_reviewed"] = n_appeals
        metrics["appeals_overturned"] = int(np.sum(overturned))
        metrics["audit_triggered"] = int(audit_fired)
        metrics["doc_proxy_weight"] = float(elig_agent.weights[5])
        round_records.append(metrics)

    # Aggregate summary (all rounds & post-drift rounds t >= 4)
    post_drift = [r for r in round_records if r["round_id"] >= 4]
    steady_post = [r for r in round_records if r["round_id"] >= 6]

    def _agg(recs: List[Dict], key: str) -> float:
        return float(np.mean([r[key] for r in recs]))

    return {
        "method": method_name,
        "rounds": round_records,
        "summary_all": {
            "dp_disparity": _agg(round_records, "dp_disparity"),
            "eo_disparity": _agg(round_records, "eo_disparity"),
            "pse_gap": _agg(round_records, "pse_gap"),
            "mean_sentiment": _agg(round_records, "mean_sentiment"),
            "norm_utility": _agg(round_records, "norm_utility"),
        },
        "summary_post_drift": {
            "dp_disparity": _agg(post_drift, "dp_disparity"),
            "eo_disparity": _agg(post_drift, "eo_disparity"),
            "pse_gap": _agg(post_drift, "pse_gap"),
            "mean_sentiment": _agg(post_drift, "mean_sentiment"),
            "norm_utility": _agg(post_drift, "norm_utility"),
        },
        "summary_steady_post": {
            "dp_disparity": _agg(steady_post, "dp_disparity"),
            "eo_disparity": _agg(steady_post, "eo_disparity"),
            "pse_gap": _agg(steady_post, "pse_gap"),
            "mean_sentiment": _agg(steady_post, "mean_sentiment"),
            "norm_utility": _agg(steady_post, "norm_utility"),
        },
        "audits_triggered": audits_triggered,
        "total_gas": int(sum(b.gas_used for b in ledger.batches)),
        "mean_commit_latency_ms": (
            float(np.mean([b.commit_latency_ms for b in ledger.batches]))
            if ledger.batches
            else 0.0
        ),
    }
