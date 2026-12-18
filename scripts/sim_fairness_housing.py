#!/usr/bin/env python3
"""
FairChain-MAS Reproducible Benchmark & Publication Figure Generator.

Runs multi-seed (10 seeds x 6,000 synthetic applicants = 60,000 applicant evaluations)
simulations comparing five allocation frameworks (B1-B5), Pareto/sensitivity ablations,
and permissioned blockchain (QBFT) scalability & gas benchmarks.
"""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.dataset import generate_multi_round_dataset
from src.agents import run_single_system
from src.blockchain import benchmark_blockchain_scalability

FIG_DIR = REPO_ROOT / "figures"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"
RES_DIR = REPO_ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# Global IEEE-friendly matplotlib styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

METHODS = [
    ("B1_FIFO", "B1: Rule-Based FIFO", "#7F7F7F", ":", "v"),
    ("B2_GreedyML", "B2: Unconstrained ML", "#D55E00", "--", "s"),
    ("B3_StaticFair", "B3: Static Fairness", "#E69F00", "-.", "^"),
    ("B4_NoSentiment", "B4: FairChain (No Sent.)", "#0072B2", "--", "D"),
    ("B5_FairChain", "B5: FairChain-MAS (Proposed)", "#009E73", "-", "o"),
]


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / f"{stem}.pdf")
    shutil.copy2(png_path, PAPER_FIG_DIR / f"{stem}.png")
    plt.close(fig)


def draw_architecture_diagram() -> None:
    """Generate Fig. 1: Clean 4-layer FairChain-MAS System Architecture."""
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.4):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top",
                fontsize=8.8, fontweight="bold", color=title_color)
        if body:
            ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center",
                    fontsize=7.6, color="#222222", linespacing=1.25)

    def arrow(x1, y1, x2, y2, label="", color="#333333", rad=0.0, ls="-", lw=1.3, lx_off=0, ly_off=0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.2,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))

    # Layer background bands
    layers = [
        (1.0, 48.0, 98.0, 12.5, "#F2F7FB", "#B5CDE0", "Layer 1: Citizen Interaction & Service Intake Layer"),
        (1.0, 25.5, 98.0, 20.5, "#F3FAF6", "#A7D7BE", "Layer 2: FairChain-MAS Multi-Agent Orchestration Layer"),
        (1.0, 9.5,  98.0, 14.0, "#FDF7EE", "#E6C79C", "Layer 3: Permissioned Blockchain & Smart-Contract Invariant Layer (QBFT)"),
        (1.0, 0.8,  98.0, 7.2,  "#F6F3FA", "#C8B8DF", "Layer 4: Public Oversight, Explainability & External Audit Layer"),
    ]
    for x, y, w, h, fc, ec, title in layers:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                              facecolor=fc, edgecolor=ec, linewidth=1.1, linestyle="--")
        ax.add_patch(rect)
        ax.text(x + 1.2, y + h - 0.8, title, ha="left", va="top",
                fontsize=8.2, fontweight="bold", color="#333333")

    # Layer 1 boxes
    box(3.0,  49.2, 29.0, 8.2, "Housing Applications & Intake",
        "Structured household features x_i\n(income, crowding, medical, tenure)", "#FFFFFF", "#3B7EA1")
    box(35.5, 49.2, 29.0, 8.2, "Multi-Channel Citizen Signals",
        "Portal feedback, service inquiries,\nsatisfaction surveys & appeal texts", "#FFFFFF", "#3B7EA1")
    box(68.0, 49.2, 29.0, 8.2, "Contested Decision Appeals",
        "Applicant appeal filings &\nsupporting evidence hashes", "#FFFFFF", "#3B7EA1")

    # Layer 2 boxes (4 Specialized Agents)
    box(3.0,  27.5, 21.5, 14.5, "Eligibility Agent\n(A_elig)",
        "Policy-weighted scoring\ns_i = f_theta(x_i)\nAdaptive proxy weights", "#FFFFFF", "#009E73")
    box(27.0, 27.5, 22.0, 14.5, "Fairness Audit Agent\n(A_fair)",
        "Dual-ascent optimization\nDP <= eps_DP, EO <= eps_EO\nProxy-drift recalibration", "#FFFFFF", "#009E73")
    box(51.5, 27.5, 22.0, 14.5, "Sentiment Agent\n(A_sent)",
        "Group polarity sigma_{g,t}\nPSE gap Delta_PSE(t)\nEWMA bias-drift detector", "#FFFFFF", "#0072B2")
    box(76.0, 27.5, 21.0, 14.5, "Appeal-Review Agent\n(A_appeal)",
        "Counterfactual review\nFlagged-group priority\nReserved 5% override quota", "#FFFFFF", "#009E73")

    # Layer 3 boxes
    box(3.0,  10.8, 30.0, 9.6, "FairHousingGovernance.sol",
        "commitAllocationBatch(): enforces\nDelta_DP <= eps_DP & Delta_EO <= eps_EO\nEmits SentimentAuditTriggered()", "#FFFDF9", "#D55E00")
    box(36.0, 10.8, 28.0, 9.6, "Privacy-Preserving Merkle Ledger",
        "Zero PII on-chain (GDPR/PDPL)\nSalted SHA-256 Merkle roots for\napplicants, decisions & appeals", "#FFFDF9", "#D55E00")
    box(67.0, 10.8, 30.0, 9.6, "Consortium QBFT Validators",
        "Housing Authority, Ombudsman,\nSocial Affairs, Audit Board\n3-phase BFT finality", "#FFFDF9", "#D55E00")

    # Layer 4 box
    box(3.0, 1.5, 94.0, 4.4, "Independent Regulatory Auditors, Municipal Ombudsman & Citizen Transparency Portal",
        "Merkle inclusion proofs  |  Immutable policy-version provenance  |  Public fairness & sentiment dashboards",
        "#FFFFFF", "#7B5EA7")

    # Inter-layer & intra-layer arrows
    arrow(13.5, 49.2, 13.5, 42.3, "x_i", "#3B7EA1")
    arrow(62.5, 49.2, 62.5, 42.3, "Feedback", "#0072B2")
    arrow(86.5, 49.2, 86.5, 42.3, "Appeals", "#3B7EA1")

    arrow(24.8, 34.8, 26.8, 34.8, "", "#009E73")
    arrow(51.3, 36.8, 49.2, 36.8, "Drift\nAlert", "#D55E00", ly_off=2.8)
    arrow(73.7, 34.8, 75.8, 34.8, "", "#0072B2")

    # Feedback arc from Sentiment to Eligibility (weight recalibration)
    arrow(62.5, 27.3, 13.5, 27.3, "Sentiment-Triggered Proxy Weight Recalibration", "#D55E00", rad=0.14, ls="--", ly_off=-2.3)

    # Layer 2 -> Layer 3
    arrow(38.0, 27.3, 24.0, 20.8, "Batch Proof", "#D55E00", lx_off=-3.5)
    arrow(86.5, 27.3, 55.0, 20.8, "Appeal Hashes", "#D55E00", lx_off=5.5)

    # Layer 3 internal
    arrow(33.3, 15.6, 35.8, 15.6, "", "#D55E00")
    arrow(64.3, 15.6, 66.8, 15.6, "", "#D55E00")

    # Layer 3 -> Layer 4
    arrow(50.0, 10.6, 50.0, 6.2, "Verified Audit Trail", "#7B5EA7", lx_off=9.5)

    save_fig(fig, "fig1_architecture")


def run_all_experiments() -> Dict:
    seeds = list(range(101, 111))  # 10 independent random seeds
    n_rounds = 12
    n_per_round = 500
    capacity = 160

    # 1. Main multi-seed comparison across B1-B5
    method_runs: Dict[str, List[Dict]] = {m[0]: [] for m in METHODS}
    for s in seeds:
        batches = generate_multi_round_dataset(
            n_rounds=n_rounds, n_per_round=n_per_round, seed=s,
            drift_start_round=4, drift_magnitude=0.20,
        )
        for m_key, _, _, _, _ in METHODS:
            res = run_single_system(
                method_name=m_key,
                batches=batches,
                capacity_per_round=capacity,
                eps_dp=0.06,
                eps_eo=0.06,
                sentiment_gain=0.65,
                seed=s + 1000,
            )
            method_runs[m_key].append(res)

    # Aggregate main table (All rounds & Post-drift steady state t >= 6)
    main_rows = []
    temporal_means: Dict[str, Dict[str, np.ndarray]] = {}
    temporal_stds: Dict[str, Dict[str, np.ndarray]] = {}

    for m_key, m_label, _, _, _ in METHODS:
        runs = method_runs[m_key]
        metrics_keys = ["dp_disparity", "eo_disparity", "pse_gap", "mean_sentiment", "norm_utility"]

        row = {"method_key": m_key, "method_label": m_label}
        for scope in ["summary_all", "summary_post_drift", "summary_steady_post"]:
            for mk in metrics_keys:
                vals = [r[scope][mk] for r in runs]
                row[f"{scope}_{mk}_mean"] = round(float(np.mean(vals)), 4)
                row[f"{scope}_{mk}_std"] = round(float(np.std(vals)), 4)
        row["audits_triggered_mean"] = round(float(np.mean([r["audits_triggered"] for r in runs])), 2)
        row["mean_commit_latency_ms"] = round(float(np.mean([r["mean_commit_latency_ms"] for r in runs])), 2)
        main_rows.append(row)

        # Temporal arrays (n_rounds,)
        temporal_means[m_key] = {}
        temporal_stds[m_key] = {}
        for mk in metrics_keys + ["doc_proxy_weight"]:
            mat = np.array([[r["rounds"][t][mk] for t in range(n_rounds)] for r in runs])
            temporal_means[m_key][mk] = np.mean(mat, axis=0)
            temporal_stds[m_key][mk] = np.std(mat, axis=0)

    pd.DataFrame(main_rows).to_csv(RES_DIR / "main_comparison.csv", index=False)

    # 2. Plot Fig. 2: 3-Panel Temporal Convergence across 12 Rounds
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), sharex=True)
    rounds_x = np.arange(1, n_rounds + 1)

    panel_specs = [
        ("eo_disparity", r"(a) Equalized Opportunity Disparity ($\Delta_{\mathrm{EO}}$)", r"$\Delta_{\mathrm{EO}}$ (lower is fairer)"),
        ("pse_gap", r"(b) Procedural Sentiment Equity Gap ($\Delta_{\mathrm{PSE}}$)", r"$\Delta_{\mathrm{PSE}}$ (lower is fairer)"),
        ("norm_utility", r"(c) Normalized True-Urgency Utility ($U_{\mathrm{norm}}$)", r"$U_{\mathrm{norm}}$ (higher is better)"),
    ]

    for ax, (mk, title, ylabel) in zip(axes, panel_specs):
        ax.axvline(4.5, color="#333333", linestyle=":", linewidth=1.2, alpha=0.85)
        ax.text(4.7, 0.94, "Proxy\ndrift", transform=ax.get_xaxis_transform(),
                fontsize=7.3, color="#333333", va="top")
        for m_key, m_label, color, ls, marker in METHODS:
            y = temporal_means[m_key][mk]
            s = temporal_stds[m_key][mk]
            lw = 2.2 if m_key == "B5_FairChain" else 1.4
            ax.plot(rounds_x, y, label=m_label, color=color, linestyle=ls,
                    marker=marker, markersize=4.2, linewidth=lw)
            ax.fill_between(rounds_x, y - s, y + s, color=color, alpha=0.10)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Allocation Round ($t$)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([1, 3, 5, 7, 9, 12])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09),
               ncol=5, frameon=True, edgecolor="#CCCCCC")
    fig.tight_layout()
    save_fig(fig, "fig2_temporal_convergence")

    # 3. Sensitivity Analysis: (a) EO tolerance Pareto frontier, (b) Sentiment gain eta
    eps_grid = [0.02, 0.04, 0.06, 0.08, 0.10, 0.14]
    pareto_rows = []
    for eps in eps_grid:
        for m_key in ["B3_StaticFair", "B4_NoSentiment", "B5_FairChain"]:
            eos, utils, pses = [], [], []
            for s in seeds[:5]:
                batches = generate_multi_round_dataset(n_rounds=n_rounds, n_per_round=n_per_round, seed=s)
                r = run_single_system(m_key, batches, capacity, eps_dp=eps, eps_eo=eps, sentiment_gain=0.65, seed=s + 2000)
                eos.append(r["summary_steady_post"]["eo_disparity"])
                utils.append(r["summary_steady_post"]["norm_utility"])
                pses.append(r["summary_steady_post"]["pse_gap"])
            pareto_rows.append({
                "method": m_key,
                "eps_target": eps,
                "steady_eo": round(float(np.mean(eos)), 4),
                "steady_utility": round(float(np.mean(utils)), 4),
                "steady_pse": round(float(np.mean(pses)), 4),
            })
    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto.to_csv(RES_DIR / "sensitivity_eo.csv", index=False)

    gain_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    gain_rows = []
    for g in gain_grid:
        eos, pses, utils, doc_ws = [], [], [], []
        for s in seeds[:5]:
            batches = generate_multi_round_dataset(n_rounds=n_rounds, n_per_round=n_per_round, seed=s)
            r = run_single_system("B5_FairChain", batches, capacity, eps_dp=0.06, eps_eo=0.06, sentiment_gain=g, seed=s + 3000)
            eos.append(r["summary_steady_post"]["eo_disparity"])
            pses.append(r["summary_steady_post"]["pse_gap"])
            utils.append(r["summary_steady_post"]["norm_utility"])
            doc_ws.append(r["rounds"][-1]["doc_proxy_weight"])
        gain_rows.append({
            "sentiment_gain": g,
            "steady_eo_mean": round(float(np.mean(eos)), 4),
            "steady_eo_std": round(float(np.std(eos)), 4),
            "steady_pse_mean": round(float(np.mean(pses)), 4),
            "steady_pse_std": round(float(np.std(pses)), 4),
            "steady_utility_mean": round(float(np.mean(utils)), 4),
            "final_proxy_weight": round(float(np.mean(doc_ws)), 4),
        })
    df_gain = pd.DataFrame(gain_rows)
    df_gain.to_csv(RES_DIR / "sensitivity_gain.csv", index=False)

    # Plot Fig. 3: Pareto Frontier & Sentiment Gain Sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))

    style_map = {
        "B3_StaticFair": ("B3: Static Fairness", "#E69F00", "-.", "^"),
        "B4_NoSentiment": ("B4: FairChain (No Sent.)", "#0072B2", "--", "D"),
        "B5_FairChain": ("B5: FairChain-MAS (Proposed)", "#009E73", "-", "o"),
    }
    for m_key, (lbl, col, ls, mk) in style_map.items():
        sub = df_pareto[df_pareto["method"] == m_key].sort_values("steady_eo")
        ax1.plot(sub["steady_eo"], sub["steady_utility"], label=lbl, color=col,
                 linestyle=ls, marker=mk, markersize=5.5, linewidth=1.8)
    ax1.set_title(r"(a) Fairness--Utility Trade-Off Across $\epsilon_{\mathrm{EO}}$")
    ax1.set_xlabel(r"Steady-State Post-Drift $\Delta_{\mathrm{EO}}$ (lower is fairer)")
    ax1.set_ylabel(r"Normalized True-Urgency Utility $U_{\mathrm{norm}}$")
    ax1.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    l1 = ax2.plot(df_gain["sentiment_gain"], df_gain["steady_eo_mean"], color="#009E73",
                  marker="o", linewidth=2.0, label=r"Post-Drift $\Delta_{\mathrm{EO}}$ (left)")
    ax2.fill_between(
        df_gain["sentiment_gain"],
        df_gain["steady_eo_mean"] - df_gain["steady_eo_std"],
        df_gain["steady_eo_mean"] + df_gain["steady_eo_std"],
        color="#009E73", alpha=0.12,
    )
    l2 = ax2.plot(df_gain["sentiment_gain"], df_gain["steady_pse_mean"], color="#0072B2",
                  marker="s", linestyle="--", linewidth=1.8, label=r"Post-Drift $\Delta_{\mathrm{PSE}}$ (left)")
    l3 = ax2_twin.plot(df_gain["sentiment_gain"], df_gain["steady_utility_mean"], color="#D55E00",
                       marker="^", linestyle="-.", linewidth=1.7, label=r"Utility $U_{\mathrm{norm}}$ (right)")
    ax2.set_title(r"(b) Sensitivity to Sentiment Feedback Gain $\eta_{\mathrm{sent}}$")
    ax2.set_xlabel(r"Sentiment Audit Recalibration Gain ($\eta_{\mathrm{sent}}$)")
    ax2.set_ylabel(r"Disparity ($\Delta_{\mathrm{EO}}$, $\Delta_{\mathrm{PSE}}$)")
    ax2_twin.set_ylabel(r"Normalized Utility ($U_{\mathrm{norm}}$)", color="#D55E00")
    ax2_twin.tick_params(axis="y", labelcolor="#D55E00")
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], loc="center right",
               frameon=True, edgecolor="#CCCCCC", fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig3_ablation_pareto")

    # 4. Blockchain Scalability & Gas Benchmark (Fig. 4)
    bc_bench = benchmark_blockchain_scalability(seed=42)
    df_lat = pd.DataFrame(bc_bench["consensus_scalability"])
    df_gas = pd.DataFrame(bc_bench["gas_overhead"])
    df_lat.to_csv(RES_DIR / "blockchain_scalability.csv", index=False)
    df_gas.to_csv(RES_DIR / "blockchain_gas.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    b_styles = {
        100: ("Batch $B=100$", "#E69F00", "-.", "^"),
        500: ("Batch $B=500$", "#0072B2", "--", "s"),
        1000: ("Batch $B=1000$", "#009E73", "-", "o"),
    }
    for b_sz, (lbl, col, ls, mk) in b_styles.items():
        sub = df_lat[df_lat["batch_size"] == b_sz]
        ax1.errorbar(
            sub["validators"], sub["latency_ms_mean"], yerr=sub["latency_ms_std"],
            label=lbl, color=col, linestyle=ls, marker=mk, markersize=5.0,
            linewidth=1.8, capsize=3,
        )
    ax1.set_title("(a) QBFT Consensus Commit Latency vs. Validators")
    ax1.set_xlabel("Consortium Validator Nodes ($M$)")
    ax1.set_ylabel("Commit Latency (ms)")
    ax1.set_xticks([4, 8, 12, 16, 20])
    ax1.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")

    x_pos = np.arange(len(df_gas))
    width = 0.36
    ax2.bar(x_pos - width / 2, df_gas["naive_gas_per_applicant"] / 1000.0, width,
            label="Naive Per-Applicant SSTORE", color="#D55E00", alpha=0.85)
    ax2.bar(x_pos + width / 2, df_gas["batched_gas_per_applicant"] / 1000.0, width,
            label="FairChain Merkle Batching", color="#009E73", alpha=0.90)
    ax2.set_yscale("log")
    ax2.set_title("(b) On-Chain Gas Cost per Applicant (Log Scale)")
    ax2.set_xlabel("Allocation Batch Size ($B$)")
    ax2.set_ylabel("Gas per Applicant ($\\times 10^3$ gas)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(b) for b in df_gas["batch_size"]])
    ax2.legend(loc="upper right", frameon=True, edgecolor="#CCCCCC")
    for idx, row in df_gas.iterrows():
        ax2.text(idx + width / 2, (row["batched_gas_per_applicant"] / 1000.0) * 1.18,
                 f"-{row['gas_reduction_pct']:.1f}%", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color="#00664B")

    fig.tight_layout()
    save_fig(fig, "fig4_blockchain_scalability")

    # 5. Architecture diagram
    draw_architecture_diagram()

    summary = {
        "n_seeds": len(seeds),
        "n_rounds": n_rounds,
        "n_per_round": n_per_round,
        "total_applicants_per_seed": n_rounds * n_per_round,
        "capacity_per_round": capacity,
        "main_comparison": main_rows,
        "blockchain_scalability": bc_bench["consensus_scalability"],
        "blockchain_gas": bc_bench["gas_overhead"],
        "sensitivity_gain": gain_rows,
    }
    with open(RES_DIR / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== FairChain-MAS Main Comparison (Steady-State Post-Drift, 10 seeds) ===")
    for r in main_rows:
        print(
            f"{r['method_label']:30s} | "
            f"DP={r['summary_steady_post_dp_disparity_mean']:.4f}+/-{r['summary_steady_post_dp_disparity_std']:.4f} | "
            f"EO={r['summary_steady_post_eo_disparity_mean']:.4f}+/-{r['summary_steady_post_eo_disparity_std']:.4f} | "
            f"PSE={r['summary_steady_post_pse_gap_mean']:.4f}+/-{r['summary_steady_post_pse_gap_std']:.4f} | "
            f"Sent={r['summary_steady_post_mean_sentiment_mean']:.4f} | "
            f"Util={r['summary_steady_post_norm_utility_mean']:.4f}"
        )
    print("\n=== Blockchain Gas Reduction ===")
    for g in bc_bench["gas_overhead"]:
        print(
            f"B={g['batch_size']:4d} | Naive={g['naive_gas_per_applicant']:8.1f} gas/app | "
            f"Batched={g['batched_gas_per_applicant']:7.1f} gas/app | Reduction={g['gas_reduction_pct']:.2f}%"
        )
    return summary


if __name__ == "__main__":
    run_all_experiments()
