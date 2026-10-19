# Research Decisions & Methodological Log: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Date:** October 2026  

---

## 1. Overview

This document records the foundational methodological decisions governing the TraceWeaver project. Every decision is grounded in empirical findings and recommendations from peer-reviewed literature, establishing defensible choices that prevent the methodological pitfalls outlined by Arp et al. [USENIX Security 2022] and Larroche [ESORICS 2024].

---

## 2. Formal Record of Research Decisions

### Decision 1: Primary Dataset Selection
* **Decision:** Adopt the **LANL Comprehensive Multi-Source Cybersecurity Events (Cyber1)** dataset, focusing on `auth.txt.gz` and `redteam.txt.gz`, paired with synthetic micro-graphs for CI testing.
* **Supporting Evidence & Literature:**
  - *Kent [IEEE Big Data 2015]:* Establishes LANL Cyber1 as the only large-scale, multi-week (58 days) operational enterprise dataset with verified, time-aligned adversarial red-team activities.
  - *Larroche [ESORICS 2024 / ESANN 2024]:* Validates that LANL Cyber1 is the de facto benchmark standard for enterprise lateral movement detection.
  - *Contrast with OpTC:* While DARPA OpTC is rich, its 500GB–1TB scale and ambiguous narrative-to-UUID mappings make it computationally prohibitive for CPU-first reproducibility.
* **Implications:** Enables direct historical comparability with published models (Euler, LARES, UltraLMD) while remaining feasible within a 24 GB RAM / 690 GB disk single-machine workstation environment.

---

### Decision 2: Ground-Truth Labeling Policy
* **Decision:** Enforce **strict 4-tuple matching** `(time, user, source_computer, dest_computer)` between `redteam.txt` and `auth.txt`. We explicitly reject the "broad labeling" heuristic (which labels all subsequent traffic from a compromised host as malicious).
* **Supporting Evidence & Literature:**
  - *Larroche [ESORICS 2024 / arXiv:2607.29390]:* Demonstrated that broad heuristic labeling artificially inflates AUROC and F1 metrics by up to 35% by labeling benign background system tasks as attacks. Strict 4-tuple alignment reflects actual malicious administrative traversals.
* **Implications:** Class imbalance remains severe (~749 malicious events out of ~1.05 billion), requiring specialized evaluation metrics.

---

### Decision 3: Splitting Strategy & Data Leakage Prevention
* **Decision:** Strictly enforce **chronological temporal splitting** for temporal evaluations (Train: Days 1–14, Validation: Days 15–21, Test: Days 22–58) and **entity-disjoint partitioning** for inductive tests (20% held-out computers). We strictly ban random $k$-fold cross-validation.
* **Supporting Evidence & Literature:**
  - *Arp et al. [USENIX Security 2022] ("Dos and Don'ts of Machine Learning in Computer Security"):* Highlights that random cross-validation on time-series security data causes severe temporal leakage, producing models that cannot perform in the real world.
  - *King & Huang [NDSS 2022]:* Successfully validated the 14-day / 7-day / 37-day temporal split cadence on LANL.
* **Implications:** Training graphs only aggregate edges up to timestamp $T_{\text{train}}$, ensuring zero topological or feature leakage into test predictions.

---

### Decision 4: Controlled Tabular Baselines Augmented with Graph Features
* **Decision:** In addition to evaluating tabular models (Random Forest, XGBoost) on raw event features, we evaluate them on **graph-derived topological features** (in-degree, out-degree, PageRank, hub/authority scores, and ego-network frequency metrics).
* **Supporting Evidence & Literature:**
  - *Grinsztajn et al. [NeurIPS 2022]:* Proved that tree ensembles consistently outperform deep networks on tabular matrices.
  - *Bowman et al. [RAID 2020]:* Showed that simple logistic regression on graph embeddings achieved 85% TPR at 0.9% FPR.
* **Implications:** Isolates the exact value of end-to-end GNN message passing: we can definitively answer whether deep GNNs are necessary, or if tabular tree models simply needed graph-engineered features.

---

### Decision 5: Metric Priority — Abandoning Unweighted AUROC
* **Decision:** Designate **AUPRC (Average Precision)**, **Precision@k** ($k \in \{10, 50, 100\}$), and **False Positive Rate at Target Recall** ($\text{FPR}@90\%$, $\text{FPR}@95\%$) as the primary evaluation metrics. AUROC is demoted to a secondary reporting metric.
* **Supporting Evidence & Literature:**
  - *Sommer & Paxson [IEEE S&P 2010]:* Formulates the base-rate fallacy in intrusion detection; high accuracy or AUROC is operationally meaningless if thousands of false alarms overwhelm security analysts.
  - *Larroche [ESORICS 2024]:* Demonstrates that lateral movement detectors with AUROC $> 0.98$ often fail when evaluated under AUPRC and low-FPR regimes.
* **Implications:** Models will be penalized heavily for false alarms in the high-recall regime required by enterprise SOCs.

---

### Decision 6: Graph Representation
* **Decision:** Implement an **edge-attributed host interaction multigraph** as the primary representation, with nodes as Computers and edges as directed authentications carrying user context and protocol one-hot vectors, following the E-GraphSAGE formulation.
* **Supporting Evidence & Literature:**
  - *Lo et al. [IEEE NOMS 2022] (E-GraphSAGE):* Demonstrated that edge-augmented message passing significantly outperforms node-only classification for network communications.
  - *King & Huang [NDSS 2022] (Euler):* Confirmed that host-to-host multi-edges preserve lateral movement traversal paths effectively while keeping graph diameter manageable.
* **Implications:** Allows direct comparison between edge-classification GNNs (GCN, GAT, GraphSAGE) and edge-level tabular classifiers.

---

### Decision 7: Robustness & Missing Telemetry Evaluation
* **Decision:** Introduce a dedicated **Graph Perturbation Protocol** that progressively drops 5%, 10%, 20%, and 50% of authentication edges and intermediate nodes at test time.
* **Supporting Evidence & Literature:**
  - *Zügner et al. [ACM SIGKDD 2018]:* Established that GNNs are sensitive to structural perturbations.
  - *Operational Security Reality:* Network drops, logging failures, and adversary log tampering make complete telemetry an unrealistic assumption.
* **Implications:** Generates empirical degradation curves, revealing whether GNNs break down faster than tabular models under incomplete graph observation.

---

### Decision 8: Quantitative Explanation Faithfulness
* **Decision:** Evaluate GNNExplainer using **formal quantitative metrics** (Fidelity+, Fidelity-, and Sparsity) measured against documented red-team attack paths from `redteam.txt`, rather than visual inspections.
* **Supporting Evidence & Literature:**
  - *Ying et al. [NeurIPS 2019] (GNNExplainer) & Yuan et al. [IEEE TPAMI 2022]:* Formalize Fidelity+ (probability drop when explanatory subgraph is masked) and Fidelity- (probability retention when only explanatory subgraph is kept) as the gold standard for explainability faithfulness.
* **Implications:** Replaces subjective "interpretability" claims with reproducible, mathematical validation.
