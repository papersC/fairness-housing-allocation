# Cover Letter — Submission to *IEEE Transactions on Computational Social Systems*

**Date:** December 18, 2026

**To:** Editor-in-Chief  
*IEEE Transactions on Computational Social Systems* (IEEE TCSS)

**Subject:** Manuscript Submission — *"FairChain-MAS: Sentiment-Informed Fairness-Aware Multi-Agent Orchestration on Permissioned Blockchain for Equitable Public Housing Allocation"*

Dear Editor-in-Chief,

I am pleased to submit the original research manuscript titled **"FairChain-MAS: Sentiment-Informed Fairness-Aware Multi-Agent Orchestration on Permissioned Blockchain for Equitable Public Housing Allocation"** for consideration for publication in *IEEE Transactions on Computational Social Systems*.

### Motivation and Fit with IEEE TCSS
Allocating scarce public housing resources is a quintessential computational social systems challenge lying at the intersection of algorithmic fairness, multi-agent coordination, public-sector governance, and human perceptions of procedural justice. Although static fairness-constrained optimizers improve equity over unconstrained machine learning in one-shot settings, they remain blind to unmodeled administrative proxy drift (such as group-asymmetric digital documentation friction), lack verifiable multi-stakeholder accountability, and overlook citizen sentiment as an active diagnostic signal of procedural injustice.

### Core Contributions
This manuscript introduces **FairChain-MAS**, a closed-loop socio-technical framework uniting:
1. **Role-Specialized Multi-Agent Orchestration:** Four decoupled agents—Eligibility Assessment, Fairness Auditing, Citizen Sentiment Analysis, and Counterfactual Appeal-Review—cooperating under strict separation of duties.
2. **Closed-Loop Citizen Sentiment Integration:** Formalization of the *Procedural Sentiment Equity Gap* ($\Delta_{\text{PSE}}$) and an EWMA drift detector that converts multi-channel citizen interaction signals into autonomous bias-drift audits and proxy-weight recalibration.
3. **Permissioned Blockchain Invariant Enforcement:** A reference Solidity governance smart contract (`FairHousingGovernance.sol`) designed for consortium QBFT ledgers that atomically rejects batches violating Demographic Parity or Equalized Opportunity invariants, emits immutable sentiment-audit events, and preserves GDPR/UAE PDPL compliance via zero-PII salted SHA-256 Merkle roots.
4. **Reproducible Multi-Seed Synthetic Benchmark:** Comprehensive evaluation across 60,000 synthetic applicant evaluations (6,000 applicants $\times$ 12 rounds $\times$ 10 seeds) demonstrating a **70.0%–85.4% reduction** in post-drift Equalized Opportunity disparity alongside peak true-urgency utility ($0.9905$), highest citizen satisfaction ($+0.3010$), **91.3%–95.6% on-chain gas reduction** via Merkle batching, and sub-second QBFT finality ($168$–$408\text{ ms}$) across 4–20 municipal validator nodes.

### Declarations
- This manuscript is original, has not been published previously, and is not under consideration for publication elsewhere.
- All empirical evaluations are transparently disclosed as controlled synthetic benchmarks with full open-source code, smart-contract implementation, and figure-reproduction scripts provided to support reproducibility.
- The author declares no conflicts of interest.

Thank you for your time and consideration. I look forward to the opportunity to contribute to *IEEE Transactions on Computational Social Systems*.

Sincerely,

**Dr. Khaled Adnan Almiani**  
Department of Computer Information Science  
Higher Colleges of Technology, Fujairah, United Arab Emirates  
Email: `[kalmiani@hct.ac.ae]`  
ORCID: `[0000-0000-0000-0000]`
