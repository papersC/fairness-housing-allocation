#!/usr/bin/env python3
"""Polish fig1_architecture, fig3_ablation_pareto, and fig4_blockchain_scalability for zero overlap."""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"
RES_DIR = REPO_ROOT / "results"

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


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / f"{stem}.pdf")
    shutil.copy2(png_path, PAPER_FIG_DIR / f"{stem}.png")
    plt.close(fig)


def draw_architecture_diagram() -> None:
    """Crisp, zero-overlap 4-layer FairChain-MAS System Architecture."""
    fig, ax = plt.subplots(figsize=(11.0, 7.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 76)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.4, title_y_frac=0.78, body_y_frac=0.33):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=title_color)
        if body:
            ax.text(x + w / 2, y + h * body_y_frac, body, ha="center", va="center",
                    fontsize=7.5, color="#222222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, label="", color="#333333", rad=0.0, ls="-", lw=1.35, lx_off=0, ly_off=0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.3,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92))

    # Layer background bands with generous gaps between layers
    layers = [
        (1.0, 60.5, 98.0, 14.2, "#F2F7FB", "#8FB4D1", "Layer 1: Citizen Interaction & Service Intake Layer"),
        (1.0, 31.5, 98.0, 25.0, "#F3FAF6", "#86C7A5", "Layer 2: FairChain-MAS Multi-Agent Orchestration Layer"),
        (1.0, 12.5, 98.0, 15.0, "#FDF7EE", "#DFAF70", "Layer 3: Permissioned Blockchain & Smart-Contract Invariant Layer (QBFT)"),
        (1.0, 0.8,  98.0, 8.2,  "#F6F3FA", "#B49FD3", "Layer 4: Public Oversight, Explainability & External Audit Layer"),
    ]
    for x, y, w, h, fc, ec, title in layers:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                              facecolor=fc, edgecolor=ec, linewidth=1.1, linestyle="--")
        ax.add_patch(rect)
        ax.text(x + 1.3, y + h - 1.3, title, ha="left", va="top",
                fontsize=8.3, fontweight="bold", color="#2B2B2B")

    # Layer 1 boxes
    box(3.0,  61.8, 29.0, 9.2, "Housing Applications & Intake",
        "Structured household features x_i\n(income, crowding, medical, tenure)",
        "#FFFFFF", "#3B7EA1", title_y_frac=0.76, body_y_frac=0.33)
    box(35.5, 61.8, 29.0, 9.2, "Multi-Channel Citizen Signals",
        "Portal feedback, service inquiries,\nsatisfaction surveys & appeal texts",
        "#FFFFFF", "#3B7EA1", title_y_frac=0.76, body_y_frac=0.33)
    box(68.0, 61.8, 29.0, 9.2, "Contested Decision Appeals",
        "Applicant appeal filings &\nsupporting evidence hashes",
        "#FFFFFF", "#3B7EA1", title_y_frac=0.76, body_y_frac=0.33)

    # Layer 2 boxes (4 Specialized Agents) - elevated to leave dedicated feedback channel at y=32.5..37.5
    box(3.0,  38.0, 21.0, 14.5, "Eligibility Agent\n(A_elig)",
        "Policy-weighted scoring\ns_i = f_theta(x_i)\nAdaptive proxy weights",
        "#FFFFFF", "#009E73", title_y_frac=0.76, body_y_frac=0.30)
    box(27.0, 38.0, 21.5, 14.5, "Fairness Audit Agent\n(A_fair)",
        "Dual-ascent optimization\nDP <= eps_DP, EO <= eps_EO\nProxy-drift recalibration",
        "#FFFFFF", "#009E73", title_y_frac=0.76, body_y_frac=0.30)
    box(51.5, 38.0, 21.5, 14.5, "Sentiment Agent\n(A_sent)",
        "Group polarity sigma_{g,t}\nPSE gap Delta_PSE(t)\nEWMA bias-drift detector",
        "#FFFFFF", "#0072B2", title_y_frac=0.76, body_y_frac=0.30)
    box(76.0, 38.0, 21.0, 14.5, "Appeal-Review Agent\n(A_appeal)",
        "Counterfactual review\nFlagged-group priority\nReserved 5% override quota",
        "#FFFFFF", "#009E73", title_y_frac=0.76, body_y_frac=0.30)

    # Dedicated Sentiment Feedback Channel inside Layer 2 (y=34.2)
    ax.plot([62.2, 62.2, 13.5, 13.5], [37.7, 34.0, 34.0, 37.5],
            color="#D55E00", linestyle="--", linewidth=1.5)
    arrow(13.5, 35.5, 13.5, 37.7, "", "#D55E00", lw=1.5)
    ax.text(38.0, 34.0, "Sentiment-Triggered Proxy Weight Recalibration & Group Offset Update",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#B84A00",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8F0", ec="#D55E00", lw=0.8))

    # Layer 3 boxes
    box(3.0,  13.8, 29.5, 9.8, "FairHousingGovernance.sol",
        "commitAllocationBatch(): enforces\nDelta_DP <= eps_DP & Delta_EO <= eps_EO\nEmits SentimentAuditTriggered()",
        "#FFFDF9", "#D55E00", title_y_frac=0.80, body_y_frac=0.33)
    box(35.5, 13.8, 29.0, 9.8, "Privacy-Preserving Merkle Ledger",
        "Zero PII on-chain (GDPR/PDPL)\nSalted SHA-256 Merkle roots for\napplicants, decisions & appeals",
        "#FFFDF9", "#D55E00", title_y_frac=0.80, body_y_frac=0.33)
    box(67.5, 13.8, 29.5, 9.8, "Consortium QBFT Validators",
        "Housing Authority, Ombudsman,\nSocial Affairs, Audit Board\n3-phase BFT finality",
        "#FFFDF9", "#D55E00", title_y_frac=0.80, body_y_frac=0.33)

    # Layer 4 box (clean spacing)
    box(3.0, 1.6, 94.0, 4.6,
        "Independent Regulatory Auditors, Municipal Ombudsman & Citizen Transparency Portal",
        "Merkle inclusion proofs   |   Immutable policy-version provenance   |   Public fairness & sentiment dashboards",
        "#FFFFFF", "#7B5EA7", title_y_frac=0.70, body_y_frac=0.26)

    # Vertical inter-layer arrows (Layer 1 -> Layer 2)
    arrow(13.5, 61.5, 13.5, 52.8, "x_i", "#3B7EA1", lx_off=2.2)
    arrow(56.0, 61.5, 59.0, 52.8, "Feedback", "#0072B2", lx_off=4.5)
    arrow(86.5, 61.5, 86.5, 52.8, "Appeals", "#3B7EA1", lx_off=4.2)

    # Horizontal intra-layer arrows in Layer 2
    arrow(24.3, 45.2, 26.7, 45.2, "", "#009E73")
    arrow(51.2, 46.5, 48.8, 46.5, "Alert", "#D55E00", ly_off=2.4)
    arrow(73.3, 45.2, 75.7, 45.2, "", "#0072B2")

    # Layer 2 -> Layer 3 arrows (cleanly routed between y=31.5 and y=27.5)
    arrow(37.5, 37.7, 19.5, 24.0, "Batch Proof & Invariants", "#D55E00", lx_off=-5.5, ly_off=-1.2)
    arrow(86.5, 37.7, 56.0, 24.0, "Appeal Hashes", "#D55E00", lx_off=7.0, ly_off=-1.2)

    # Layer 3 internal arrows
    arrow(32.8, 18.7, 35.2, 18.7, "", "#D55E00")
    arrow(64.8, 18.7, 67.2, 18.7, "", "#D55E00")

    # Layer 3 -> Layer 4 arrow
    arrow(50.0, 13.5, 50.0, 6.6, "Verified Audit Trail & Proofs", "#7B5EA7", lx_off=12.5)

    save_fig(fig, "fig1_architecture")


def replot_fig3_and_fig4() -> None:
    df_pareto = pd.read_csv(RES_DIR / "sensitivity_eo.csv")
    df_gain = pd.read_csv(RES_DIR / "sensitivity_gain.csv")
    df_main = pd.read_csv(RES_DIR / "main_comparison.csv")
    df_lat = pd.read_csv(RES_DIR / "blockchain_scalability.csv")
    df_gas = pd.read_csv(RES_DIR / "blockchain_gas.csv")

    # --- Fig. 3 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))

    style_map = {
        "B3_StaticFair": ("B3: Static Fairness", "#E69F00", "-.", "^"),
        "B4_NoSentiment": ("B4: FairChain (No Sent.)", "#0072B2", "--", "D"),
        "B5_FairChain": ("B5: FairChain-MAS (Proposed)", "#009E73", "-", "o"),
    }
    for m_key, (lbl, col, ls, mk) in style_map.items():
        sub = df_pareto[df_pareto["method"] == m_key].sort_values("steady_eo")
        ax1.plot(sub["steady_eo"], sub["steady_utility"], label=lbl, color=col,
                 linestyle=ls, marker=mk, markersize=5.5, linewidth=1.8)

    # Add B2 reference point for full context
    b2 = df_main[df_main["method_key"] == "B2_GreedyML"].iloc[0]
    ax1.scatter([b2["summary_steady_post_eo_disparity_mean"]],
                [b2["summary_steady_post_norm_utility_mean"]],
                color="#D55E00", marker="s", s=55, zorder=5, label="B2: Unconstrained ML (Ref.)")

    ax1.annotate("Dominant frontier\n(lowest disparity &\nhighest utility)",
                 xy=(0.102, 0.9905), xytext=(0.19, 0.9855),
                 arrowprops=dict(arrowstyle="->", color="#00664B", lw=1.2),
                 fontsize=7.6, color="#00664B", fontweight="bold")
    ax1.set_title(r"(a) Fairness--Utility Frontier Across $\epsilon_{\mathrm{EO}}$")
    ax1.set_xlabel(r"Steady-State Post-Drift $\Delta_{\mathrm{EO}}$ (lower is fairer)")
    ax1.set_ylabel(r"Normalized True-Urgency Utility ($U_{\mathrm{norm}}$)")
    ax1.set_xlim(0.05, 0.66)
    ax1.set_ylim(0.958, 0.995)
    ax1.legend(loc="lower left", frameon=True, edgecolor="#CCCCCC", fontsize=7.6)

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

    # --- Fig. 4 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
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
    ax2.set_ylim(1.8, 180.0)
    ax2.set_title("(b) On-Chain Gas Cost per Applicant (Log Scale)")
    ax2.set_xlabel("Allocation Batch Size ($B$)")
    ax2.set_ylabel("Gas per Applicant ($\\times 10^3$ gas)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(b) for b in df_gas["batch_size"]])
    ax2.legend(loc="upper right", frameon=True, edgecolor="#CCCCCC", fontsize=7.6)
    for idx, row in df_gas.iterrows():
        ax2.text(idx + width / 2, (row["batched_gas_per_applicant"] / 1000.0) * 1.18,
                 f"-{row['gas_reduction_pct']:.1f}%", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color="#00664B")

    fig.tight_layout()
    save_fig(fig, "fig4_blockchain_scalability")


if __name__ == "__main__":
    draw_architecture_diagram()
    replot_fig3_and_fig4()
    print("Polished fig1, fig3, and fig4 cleanly.")
