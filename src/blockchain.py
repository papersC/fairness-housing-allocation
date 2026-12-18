"""
Permissioned Blockchain & Smart-Contract Invariant Simulator.

Models a Hyperledger Besu / QBFT permissioned consortium ledger enforcing
FairHousingGovernance.sol invariants, SHA-256 Merkle root batching, gas
consumption, and consensus latency across municipal validator nodes.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Tuple
import numpy as np


def sha256_hex(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_merkle_root(leaves: List[str]) -> str:
    """Compute a binary SHA-256 Merkle root over salted decision/applicant hashes."""
    if not leaves:
        return sha256_hex("EMPTY_MERKLE_TREE")
    layer = [sha256_hex(x) for x in leaves]
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        next_layer = []
        for i in range(0, len(layer), 2):
            next_layer.append(sha256_hex(layer[i] + layer[i + 1]))
        layer = next_layer
    return layer[0]


@dataclass
class OnChainBatchRecord:
    round_id: int
    applicants_merkle_root: str
    allocation_merkle_root: str
    policy_hash: str
    dp_disparity: float
    eo_disparity: float
    pse_gap: float
    allocated_count: int
    audit_triggered: bool
    gas_used: int
    commit_latency_ms: float


@dataclass
class PermissionedLedger:
    max_dp: float = 0.06
    max_eo: float = 0.06
    max_pse: float = 0.12
    n_validators: int = 8
    policy_hash: str = field(default_factory=lambda: sha256_hex("POLICY_V1_2026"))
    batches: List[OnChainBatchRecord] = field(default_factory=list)
    rejected_commits: int = 0
    appeals_logged: int = 0

    # EVM gas constants matching FairHousingGovernance.sol (Solidity 0.8.20)
    GAS_TX_BASE: int = 21_000
    GAS_BATCH_STRUCT_WRITE: int = 165_000   # 8 storage slots + array push + events
    GAS_APPEAL_WRITE: int = 68_500          # 3 storage slots + AppealRecorded event
    GAS_NAIVE_PER_APPLICANT: int = 44_200   # naive per-applicant SSTORE without Merkle batching

    def estimate_qbft_latency_ms(
        self,
        n_validators: int,
        batch_size: int,
        rng: np.random.Generator = None,
    ) -> float:
        """
        Analytical + stochastic QBFT permissioned consensus commit latency model:
        L(M, B) = L_exec(B) + L_prep(M) + L_commit(M) + L_net(M)
        where QBFT has 3-phase all-to-all BFT rounds with O(M^2) message overhead.
        """
        l_exec = 12.0 + 0.045 * batch_size                    # off-chain Merkle + EVM execution
        l_bft_rounds = 115.0 + 1.85 * (n_validators ** 1.65)  # Pre-Prepare, Prepare, Commit quorum
        l_net_jitter = float(rng.normal(0.0, 6.0)) if rng is not None else 0.0
        return max(40.0, l_exec + l_bft_rounds + l_net_jitter)

    def commit_allocation_batch(
        self,
        round_id: int,
        applicant_ids: np.ndarray,
        allocations: np.ndarray,
        dp_disparity: float,
        eo_disparity: float,
        pse_gap: float,
        n_appeals: int = 0,
        enforce_invariants: bool = True,
        rng: np.random.Generator = None,
    ) -> Tuple[bool, OnChainBatchRecord]:
        """Attempt to commit a round's allocation batch to the smart contract."""
        if enforce_invariants and (dp_disparity > self.max_dp + 1e-6 or eo_disparity > self.max_eo + 1e-6):
            self.rejected_commits += 1
            return False, None

        app_leaves = [f"APP:{int(aid)}:R{round_id}" for aid in applicant_ids]
        dec_leaves = [
            f"DEC:{int(aid)}:{int(a)}:R{round_id}"
            for aid, a in zip(applicant_ids, allocations)
        ]
        app_root = compute_merkle_root(app_leaves)
        dec_root = compute_merkle_root(dec_leaves)

        audit_triggered = pse_gap > self.max_pse
        gas_used = self.GAS_TX_BASE + self.GAS_BATCH_STRUCT_WRITE
        if audit_triggered:
            gas_used += 8_400  # SentimentAuditTriggered event emission
        gas_used += n_appeals * (self.GAS_TX_BASE + self.GAS_APPEAL_WRITE)
        self.appeals_logged += n_appeals

        latency_ms = self.estimate_qbft_latency_ms(
            n_validators=self.n_validators,
            batch_size=len(applicant_ids),
            rng=rng,
        )

        rec = OnChainBatchRecord(
            round_id=round_id,
            applicants_merkle_root=app_root,
            allocation_merkle_root=dec_root,
            policy_hash=self.policy_hash,
            dp_disparity=dp_disparity,
            eo_disparity=eo_disparity,
            pse_gap=pse_gap,
            allocated_count=int(np.sum(allocations)),
            audit_triggered=audit_triggered,
            gas_used=gas_used,
            commit_latency_ms=latency_ms,
        )
        self.batches.append(rec)
        return True, rec


def benchmark_blockchain_scalability(seed: int = 42) -> Dict[str, List[Dict]]:
    """Run controlled scalability and gas-overhead benchmarks for Section V."""
    rng = np.random.default_rng(seed)
    ledger = PermissionedLedger()

    validator_counts = [4, 8, 12, 16, 20]
    batch_sizes = [50, 100, 250, 500, 1000]

    # Benchmark 1: Consensus latency & effective throughput (applicants/sec) vs validators M
    latency_rows = []
    for m in validator_counts:
        for b in [100, 500, 1000]:
            samples = [ledger.estimate_qbft_latency_ms(m, b, rng) for _ in range(30)]
            mean_lat = float(np.mean(samples))
            std_lat = float(np.std(samples))
            eff_throughput = (b / (mean_lat / 1000.0))  # applicants certified per second
            latency_rows.append(
                {
                    "validators": m,
                    "batch_size": b,
                    "latency_ms_mean": round(mean_lat, 2),
                    "latency_ms_std": round(std_lat, 2),
                    "throughput_apps_per_sec": round(eff_throughput, 1),
                }
            )

    # Benchmark 2: Gas per applicant (Merkle-batched vs naive per-applicant storage)
    gas_rows = []
    for b in batch_sizes:
        n_appeals = max(1, int(0.03 * b))
        batched_total = (
            ledger.GAS_TX_BASE
            + ledger.GAS_BATCH_STRUCT_WRITE
            + 8_400
            + n_appeals * (ledger.GAS_TX_BASE + ledger.GAS_APPEAL_WRITE)
        )
        naive_total = b * (ledger.GAS_TX_BASE + ledger.GAS_NAIVE_PER_APPLICANT)
        gas_rows.append(
            {
                "batch_size": b,
                "batched_total_gas": batched_total,
                "batched_gas_per_applicant": round(batched_total / b, 1),
                "naive_total_gas": naive_total,
                "naive_gas_per_applicant": round(naive_total / b, 1),
                "gas_reduction_pct": round(100.0 * (1.0 - batched_total / naive_total), 2),
            }
        )

    return {"consensus_scalability": latency_rows, "gas_overhead": gas_rows}
