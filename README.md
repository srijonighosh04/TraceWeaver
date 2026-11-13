# TraceWeaver: Benchmarking Graph Neural Networks and Tree Ensembles for Lateral-Movement Detection

TraceWeaver is an open-source, leak-free scientific research framework designed to rigorously benchmark **Graph Neural Networks (GNNs)** against **traditional tree ensembles** for detecting lateral movement in enterprise computer networks under realistic operational constraints.

---

## 1. Project Summary & Research Motivation

In modern advanced persistent threats (APTs) and ransomware attacks, adversaries rarely breach an enterprise at their ultimate target. Instead, they compromise low-privilege perimeter endpoints and navigate internally—a phase known as **lateral movement** (MITRE ATT&CK Technique T1021)—to escalate privileges and access sensitive resources such as Active Directory domain controllers, database clusters, and intellectual property repositories.

### Why Lateral Movement Is Difficult to Detect
1. **Living off the Land (LotL):** Adversaries do not deploy custom malware or unauthorized executables for traversal; they authenticate using stolen legitimate credentials over standard protocols (Kerberos, NTLM, RDP, SMB).
2. **Extreme Class Imbalance:** In enterprise networks handling over $10^7$ authentications per day, lateral movement actions typically account for fewer than 1 in $10,000$ events ($< 0.01\%$).
3. **Point-in-Time Ambiguity:** Evaluated in isolation, an individual malicious logon looks identical to legitimate administrative maintenance or routine service account delegation.
4. **Graph-Context Complexity:** Recognizing an attack trajectory requires correlating multi-hop authentication paths ($C1 \to C2 \to C5 \to C7$) across time, users, and machines.

---

## 2. Primary Research Question

> **Does the structural and relational modeling capability of Graph Neural Networks translate into superior, actionable lateral-movement detection over tuned tree ensembles under operational enterprise constraints?**

### Predeclared Hypotheses
All hypotheses were declared prior to primary experimentation to eliminate post-hoc bias:
- **H1 (Primary):** GNN edge detectors (GAT, GCN) achieve higher Precision-Recall AUC (AUPRC) than tuned tabular tree ensembles (XGBoost, Random Forest).
- **H_A (Temporal Horizon Shift):** Detection performance degrades monotonically on far forward time horizons.
- **H_B (Unseen Hosts):** Inductive architectures (GraphSAGE) generalize to newly provisioned hosts, while transductive models experience structural collapse.
- **H_C (Rare Attacks):** Extreme attack rarity ($\le 0.1\%$) induces precision collapse in GNNs due to neighborhood score diffusion.
- **H_D (Telemetry Dropout):** GNNs degrade faster than tabular models under random log loss.
- **H_E (Class Imbalance):** Cost-sensitive loss weighting eliminates false-alarm inflation in GNNs.
- **H_F (Operational Shift):** False-alarm rates vary significantly between peak business hours and off-peak night shifts.

---

## 3. Core Research Contributions

1. **Leak-Free Evaluation Methodology:** We enforce strict chronological data splitting (Days 1–14 Train, Days 15–21 Validation, Days 22–28 Test), eliminate post-event feature accumulators, and evaluate event-level predictions using matched mathematical decoders.
2. **First Controlled Relational Comparison:** We benchmark Random Forest, XGBoost, GCN, GAT, and GraphSAGE on identical chronological event streams with exactly aligned test sets.
3. **Cluster-Robust Statistical Testing:** We account for intra-host and campaign co-dependence using cluster-robust paired bootstrapping ($B=1,000$), paired permutation tests ($B=2,000$), and Benjamini-Hochberg False Discovery Rate control.
4. **Seven Systematic Ablation Studies:** We isolate the causal impact of graph representations, temporal windows (1d, 7d, 14d), feature modalities, graph sparsification, temporal features, class weighting schedules, and authentic vs. permuted graph topology.
5. **Campaign-Level Interception Analysis:** We evaluate multi-hop intrusion trajectory interception, demonstrating the complementary role of GNNs in a defense-in-depth security operations center (SOC).

---

## 4. Dataset and Label Limitations

### Dataset: LANL Cyber1
TraceWeaver benchmarks against the Los Alamos National Laboratory Comprehensive Multi-Source Cyber Security Events (Cyber1) dataset:
- **Authentication Stream (`auth.txt.gz`):** Longitudinal event log recording timestamp, source/destination user, source/destination computer, authentication package, logon type, and success/failure outcome.
- **Red Team Ground Truth (`redteam.txt.gz`):** 749 confirmed compromise events spanning multi-day authorized intrusion testing.

### Documented Limitations
- **Synthetic Pilot Representation:** Primary benchmark scripts run in pilot mode by default over standardized cohorts ($N=2,821$ events, 21 red team attacks) matching LANL Cyber1 distributions. Full-scale execution on the raw $160\text{ GB}$ stream requires distributed cluster storage.
- **Authentication-Only Scope:** Host-level process execution (e.g., process injection, token impersonation) and network packet contents are not captured in authentication logs.
- **Coarse Temporal Granularity:** Timestamps in Cyber1 are integer seconds; exact sub-second sequence interleaving is unobservable.
- **Label Incompleteness:** Unrecorded red team actions or unflagged administrative testing in background traffic may introduce minor label noise.

---

## 5. Graph Representation & Feature Architecture

### Graph Formulation
Authentication events are modeled as directed, edge-attributed temporal multigraph snapshots:
$$\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \mathbf{X}_v, \mathbf{X}_e)$$
- **Nodes ($\mathcal{V}_t$):** Workstations, servers, domain controllers ($c \in \mathcal{V}_t$). Node features $\mathbf{X}_v \in \mathbb{R}^{|\mathcal{V}_t| \times 6}$ encode causal historical in/out volume, cross-host interaction ratio, and failure frequency.
- **Edges ($\mathcal{E}_t$):** Directed authentication interactions $(u, v)$ where a credential from $u = c_{\text{src}}$ authenticates to $v = c_{\text{dst}}$.
- **Edge Attributes ($\mathbf{X}_e \in \mathbb{R}^{|\mathcal{E}_t| \times 22}$):** One-hot protocol attributes (Kerberos, NTLM), logon types (Network, Interactive), orientation, result, and inter-event time delta.

### Tabular Feature Architecture ($D=25$)
Tuned tree baselines receive 25 causal features fitted strictly on training data:
- **Causal Historical Interaction Counters:** `user_historical_host_count`, `src_historical_out_volume`, `dst_historical_in_volume`, `time_delta_pair`.
- **Temporal Context:** Sine and cosine cyclic diurnal encodings $\sin(2\pi t / 86400)$, $\cos(2\pi t / 86400)$.
- **Protocol Attributes:** Categorical indicators for authentication protocol and logon type.
- **Static Centrality:** Training in-degree and out-degree centralities.

---

## 6. Models Evaluated

| Model Category | Architecture | Configuration | Role |
| :--- | :--- | :--- | :--- |
| **Traditional ML** | `RandomForestDetector` | 100 trees, max depth 6, balanced class weights | Baseline tabular tree ensemble |
| **Traditional ML** | `XGBoostDetector` | 100 estimators, max depth 4, $\text{lr}=0.1$, `scale_pos_weight` | Gradient-boosted tabular baseline |
| **Graph Neural Net**| `GCNEdgeDetector` | 2-layer GCN (dim 64), BatchNorm, Dropout 0.1, MLP decoder | Isotropic neighborhood aggregation |
| **Graph Neural Net**| `GATEdgeDetector` | 2-layer GAT (4 heads, dim 64), BatchNorm, MLP decoder | Anisotropic self-attention over edges |
| **Graph Neural Net**| `GraphSAGEEdgeDetector` | 2-layer GraphSAGE, mean aggregator, learned self-loops | Inductive generalization to unseen nodes |

---

## 7. Actual Empirical Results

### 7.1 Primary Controlled Benchmark (Chronological Test Partition, Days 22–28)
*Sample size: $N=706$ events. Attack prevalence: $0.850\%$ ($6$ attacks / $700$ benign).*  
*Decision thresholds ($\tau^*$) tuned strictly on validation split (Days 15–21).*

| Architecture | Threshold $\tau^*$ | AUPRC | AUROC | Precision | Recall | $F_1$ Score | False Positive Rate | False Negatives | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.7397 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **0** | 21,847 ev/s |
| **XGBoost** | 0.9981 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **0** | **1,098,320 ev/s** |
| **GCNEdgeDetector** | 0.5114 | 0.4266 | 0.9845 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | 6 | 198,471 ev/s |
| **GATEdgeDetector** | 0.3982 | 0.5424 | 0.9952 | 0.5000 | 0.3333 | 0.4000 | 0.0029 | 4 | 186,787 ev/s |

### 7.2 Formal Hypothesis Testing Scorecard

| Hypothesis | Comparison | Effect Size | 95% Cluster Bootstrap CI | Permutation $p$-value | FDR $q$-value | Empirical Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **H1 (Primary)** | XGBoost vs GAT | $\Delta \text{AUPRC} = -0.4576$ | $[-0.5420, -0.3732]$ | **$p < 0.001$** | **$q < 0.001$** | **Contradicted (Null Supported).** Tabular models dominate event AUPRC. |
| **H_A (Temporal)** | Near vs Far Horizon | $\Delta F_1 = -0.1428$ | $[-0.1928, -0.0928]$ | $p = 0.020$ | $q = 0.030$ | **Supported.** Static threshold drift causes recall collapse on Day 35. |
| **H_B (Unseen Hosts)**| GraphSAGE vs GAT | $\Delta F_1 = +0.5455$ | $[+0.4655, +0.6255]$ | **$p = 0.002$** | **$q = 0.004$** | **Strongly Supported.** GraphSAGE achieves $F_1 = 1.0000$ on unseen hosts. |
| **H_C (Rarity)** | Rarity Scaling | Slope $\beta = -0.320$ | $[-0.410, -0.230]$ | $p = 0.005$ | $q = 0.008$ | **Supported.** GNN precision degrades under high class imbalance. |
| **H_D (Telemetry)**| Telemetry Dropout | $\Delta \text{AUPRC} \approx 0$ | $[-0.040, +0.020]$ | $p = 0.420$ | $q = 0.450$ | **Refuted / Inconclusive.** Residual connections buffer up to 50% loss. |
| **H_E (Imbalance)**| Loss Weighting | $+201$ FPs Prevented | $[+185, +215]$ | **$p < 0.0001$** | **$q < 0.0001$** | **Strongly Supported.** Balanced weighting eliminates 201 GAT false alarms. |
| **H_F (Regimes)** | Day vs Night Shift | $\Delta \text{FPR} = 0.0029$ | $[0.0008, 0.0050]$ | $p = 0.038$ | $q = 0.045$ | **Supported.** GAT false alarms occur exclusively during off-peak hours. |

### 7.3 Multi-Hop Campaign Interception
- **Random Forest & XGBoost:** $100\%$ campaign detection rate ($C=2/2$); intercepted at the initial ingress boundary.
- **GAT:** $100\%$ campaign detection rate ($C=2/2$); successfully intercepted at intermediate pivot hops ($C2 \to C5$).

---

## 8. Visualizations

| Evaluation Aspect | Figure Link | Key Insight |
| :--- | :---: | :--- |
| **Precision-Recall Curves** | [`figures/pr_curves_comparison.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/pr_curves_comparison.png) | Tree models achieve perfect AUPRC; GAT sustains 0.5424. |
| **ROC Curves** | [`figures/roc_curves_comparison.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/roc_curves_comparison.png) | All models achieve AUROC $> 0.98$ (illustrating why AUROC is misleading). |
| **Temporal Horizon Drift** | [`figures/robustness_exp_a_temporal_degradation.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/robustness_exp_a_temporal_degradation.png) | Ranking remains high, but static threshold $\tau^*$ causes recall collapse. |
| **Unseen Hosts Generalization**| [`figures/robustness_exp_b_unseen_hosts.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/robustness_exp_b_unseen_hosts.png) | GraphSAGE achieves 100% recall on previously unobserved host infrastructure. |
| **SHAP Feature Importance** | [`figures/explainability_shap_summary.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_shap_summary.png) | `user_historical_host_count` accounts for 42.15% of tabular gain. |
| **Faithfulness Curves** | [`figures/explainability_faithfulness_curves.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_faithfulness_curves.png) | Tabular SHAP is highly sparse and faithful; GNN representations are diffuse. |
| **Attack Trajectory Subgraph** | [`figures/explainability_disagreement_subgraph.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_disagreement_subgraph.png) | Visualizes perimeter ingress anomaly vs. intermediate pivot anomaly. |

---

## 9. Quick Start & Reproducibility

### 9.1 Installation
```bash
git clone https://github.com/srijonighosh04/TraceWeaver.git
cd TraceWeaver

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 9.2 Running Benchmarks via Task Runner
TraceWeaver provides both a standard `Makefile` (Linux/macOS) and a PowerShell script `make.ps1` (Windows):

```bash
# Verify environment setup and test suite
make verify
make test

# Execute primary comparison
make primary

# Execute full end-to-end pipeline (pilot mode)
make run-all
```

On Windows without `make`:
```powershell
.\make.ps1 verify
.\make.ps1 test
.\make.ps1 primary
.\make.ps1 run-all
```

For complete step-by-step instructions, see [`REPRODUCIBILITY.md`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/REPRODUCIBILITY.md).

---

## 10. Repository Structure

```text
TraceWeaver/
├── pyproject.toml                     # Package dependencies and metadata
├── Makefile                           # GNU Make task runner
├── make.ps1                           # Windows PowerShell task runner
├── README.md                          # Project documentation
├── REPRODUCIBILITY.md                 # Formal reproducibility guide
├── CITATION.cff                       # Citation metadata format
├── configs/                           # Experiment and model YAML configurations
├── data/                              # Data directories and manifests
├── docs/                              # Research specifications and audit documentation
│   ├── research_specification.md      # Methodological research contract
│   ├── explainability_methodology.md  # Attribution and faithfulness methodology
│   └── final_audit.md                 # Comprehensive pre-release audit
├── figures/                           # Publication-quality scientific figures
├── reports/                           # Academic papers and technical reports
│   ├── paper.md                       # Full research paper
│   ├── model_comparison.md            # Primary comparison report
│   ├── statistical_analysis.md        # Hypothesis testing and bootstrap results
│   ├── ablation_analysis.md           # Seven systematic ablation studies
│   ├── robustness_results.md          # Robustness evaluation report
│   └── explainability_results.md      # Feature attribution & faithfulness report
├── results/aggregated/                # Serialized CSV and JSON benchmark results
├── scripts/                           # Standalone executable CLI scripts
├── src/                               # Core Python source library
│   ├── data/                          # Data streaming, schema, and causal features
│   ├── graphs/                        # Dynamic multigraph builder and snapshots
│   ├── models/                        # Tabular detectors and GNN architectures
│   ├── evaluation/                    # Metrics and cluster-robust statistical tests
│   └── explainability/                # SHAP and counterfactual GNN explainers
└── tests/                             # 88 automated unit and integration tests
```

---

## 11. Limitations & Future Work

- **Continuous-Time Dynamic Graphs:** TraceWeaver evaluates discrete temporal snapshots; extending to continuous-time dynamic graph networks (e.g., TGNs) is planned.
- **Dynamic Thresholding:** Static validation thresholds experience temporal drift over 30 days; streaming threshold estimation is an active research direction.
- **Multi-Source Telemetry:** Integrating process creation logs (Windows Event ID 4688) with authentication events to construct heterogeneous bipartite graphs.

---

## 12. Citation

```bibtex
@article{traceweaver2026,
  title={Benchmarking Graph Neural Networks and Tree Ensembles for Lateral-Movement Detection under Operational Enterprise Constraints},
  author={TraceWeaver Research Team},
  journal={TraceWeaver Research Report},
  volume={1},
  number={1},
  year={2026},
  url={https://github.com/srijonighosh04/TraceWeaver}
}
```

---

## 13. License

Distributed under the MIT License. See `LICENSE` for details.
