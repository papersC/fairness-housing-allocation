# FairChain-MAS: Sentiment-Informed Fairness-Aware Multi-Agent Orchestration on Permissioned Blockchain for Equitable Public Housing Allocation

Official code, Solidity smart-contract reference implementation, reproducible synthetic benchmark, and Overleaf-ready LaTeX manuscript for:

> **K. A. Almiani**, *"FairChain-MAS: Sentiment-Informed Fairness-Aware Multi-Agent Orchestration on Permissioned Blockchain for Equitable Public Housing Allocation,"* prepared for submission to *IEEE Transactions on Computational Social Systems* (2026).

---

## Overview

**FairChain-MAS** is a four-layer socio-technical framework for equitable, auditable public housing allocation combining:
1. **Multi-Agent Orchestration (`src/agents.py`)**: Four specialized agents—Eligibility Assessment ($\mathcal{A}_{\text{elig}}$), Fairness Auditing ($\mathcal{A}_{\text{fair}}$), Citizen Sentiment Analysis ($\mathcal{A}_{\text{sent}}$), and Counterfactual Appeal-Review ($\mathcal{A}_{\text{appeal}}$).
2. **Closed-Loop Citizen Sentiment Integration**: Computes the *Procedural Sentiment Equity Gap* ($\Delta_{\text{PSE}}$) and EWMA drift statistics from citizen interactions to detect hidden administrative proxy bias drift and trigger autonomous proxy-weight recalibration.
3. **Permissioned Blockchain Invariant Enforcement (`contracts/FairHousingGovernance.sol`, `src/blockchain.py`)**: Enforces on-chain Demographic Parity ($\Delta_{\text{DP}}$) and Equalized Opportunity ($\Delta_{\text{EO}}$) invariants using zero-PII salted SHA-256 Merkle-root batching on a QBFT consortium EVM ledger.

> **Data Disclosure:** All benchmark experiments use a controlled, programmatically generated synthetic dataset (`src/dataset.py`) modeling 6,000 applicants across 12 rounds over 10 independent seeds (60,000 applicant evaluations). No real government records or citizen PII are used.

---

## Repository Structure

```text
fairness-housing-allocation/
├── contracts/
│   └── FairHousingGovernance.sol      # Reference Solidity 0.8.20 smart contract (QBFT EVM)
├── figures/                           # Generated vector PDF & 300-DPI PNG figures
├── paper/
│   ├── main.tex                       # Self-contained IEEEtran journal manuscript
│   ├── references.bib                 # 35 verified peer-reviewed BibTeX citations
│   ├── figures/                       # Self-contained figures for Overleaf compilation
│   ├── main.pdf                       # Compiled 10-page IEEE Transactions PDF
│   └── overleaf-bundle.zip            # Direct-upload Overleaf archive
├── results/                           # Exported CSV tables and benchmark_summary.json
├── scripts/
│   ├── sim_fairness_housing.py        # Multi-seed simulation & benchmark runner
│   ├── polish_figures.py              # Publication-grade figure layout script
│   └── run_experiments.py             # End-to-end reproduction entry point
├── src/
│   ├── dataset.py                     # Synthetic housing applicant & proxy-drift generator
│   ├── agents.py                      # Multi-agent orchestration & fairness engine
│   └── blockchain.py                  # Merkle ledger, gas & QBFT consensus simulator
├── cover_letter.md                    # Submission cover letter for IEEE TCSS EiC
├── requirements.txt                   # Python dependencies
└── .gitignore
```

---

## Reproducing All Experiments and Figures

```bash
pip install -r requirements.txt
python3 scripts/run_experiments.py
```

This regenerates all CSV/JSON tables in `results/` and all four publication figures in `figures/` and `paper/figures/`.

### Key Quantitative Findings (Steady-State Post-Drift, 10 Seeds)

| Framework | $\Delta_{\text{DP}} \downarrow$ | $\Delta_{\text{EO}} \downarrow$ | $\Delta_{\text{PSE}} \downarrow$ | Mean Sentiment $\bar{\sigma} \uparrow$ | True-Urgency Utility $U_{\text{norm}} \uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1: Rule-Based FIFO | **0.1032** | 0.2027 | **0.1238** | +0.1420 | 0.8960 |
| B2: Unconstrained ML | 0.5766 | 0.6173 | 0.5652 | +0.1881 | 0.9625 |
| B3: Static Fairness | 0.3417 | 0.4167 | 0.3466 | +0.1871 | 0.9686 |
| B4: FairChain (No Sent.) | 0.3144 | 0.3015 | 0.3216 | +0.2671 | 0.9745 |
| **B5: FairChain-MAS (Proposed)** | 0.1671 | **0.0903** | 0.1550 | **+0.3010** | **0.9905** |

- **Gas Reduction:** Merkle-root batching cuts per-applicant EVM gas by **91.3%–95.6%** (`65,200` $\rightarrow$ `2,879` gas/applicant at $B=1,000$).
- **QBFT Finality:** Sub-second consensus commit latency (**168–408 ms**) across 4–20 municipal validator nodes.

---

## Compiling the LaTeX Manuscript / Overleaf Upload

- **Overleaf:** Upload `paper/overleaf-bundle.zip` directly to Overleaf (New Project $\rightarrow$ Upload Project). It compiles cleanly with `pdfLaTeX` and zero path changes.
- **Local TeX Live:**
  ```bash
  cd paper
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```

## License

MIT License (code and synthetic benchmark). Manuscript text copyright © 2026 Khaled Adnan Almiani.
