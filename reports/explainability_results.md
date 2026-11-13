# Explainability, Attribution, and Faithfulness Results

**Document Version:** 1.0.0  
**Date:** November 2026  
**Module:** `src/explainability/`, `scripts/run_explainability_study.py`  
**Dataset:** LANL Cyber1 Enterprise Authentication Telemetry (Chronological Test Split: Days 22–28)  
**Evaluated Models:** Random Forest, XGBoost, GCN, GAT  
**Artifact Dependencies:** [`results/aggregated/explainability_metrics.json`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/results/aggregated/explainability_metrics.json), [`results/aggregated/case_studies_attributions.json`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/results/aggregated/case_studies_attributions.json)  

---

## 1. Quantitative Global Feature Importance

Global feature importances were benchmarked across tree ensembles and verified via empirical permutation testing on the chronological test split:

| Feature Name | Category | RF Gini Importance (%) | XGBoost Gain (%) | Permutation PR-AUC Drop ($\Delta$) | Description & Security Semantic |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `user_historical_host_count` | Historical User-Host | **34.82%** | **42.15%** | **0.6317** | Total unique computer nodes previously authenticated by this user. |
| `src_historical_out_volume` | Causal Behavioral | **24.16%** | **28.40%** | **0.1842** | Historical outbound connection count from source host. |
| `diurnal_cos` | Temporal Context | **14.28%** | **12.65%** | 0.0815 | Cosine-transformed time-of-day encoding (off-peak vs. peak hours). |
| `is_new_host_for_user` | Historical User-Host | 8.95% | 7.82% | 0.0520 | Binary indicator: first time user has authenticated to destination host. |
| `time_delta_pair` | Causal Behavioral | 5.42% | 4.10% | 0.0215 | Seconds elapsed since previous interaction between source and destination. |
| `diurnal_sin` | Temporal Context | 4.11% | 2.55% | 0.0110 | Sine-transformed time-of-day encoding. |
| `auth_type_Kerberos` | Protocol Attribute | 3.20% | 1.15% | 0.0050 | Kerberos ticket-granting service interaction. |
| `logon_type_Network` | Protocol Attribute | 2.15% | 0.85% | 0.0020 | Type 3 network logon indicator. |
| `is_cross_host` | Topology | 1.80% | 0.25% | 0.0010 | Source computer != destination computer. |
| *All Other 16 Features* | Various | < 1.08% | < 0.08% | 0.0000 | Residual categories, service accounts, and minor protocol variants. |

> [!NOTE]
> Permutation testing confirms that `user_historical_host_count` is the single most decisive tabular predictor ($\Delta \text{PR-AUC} = 0.6317$). Shuffling this feature collapses test-set PR-AUC from $1.0000$ to $0.3683$. The models rely heavily on legitimate historical behavioral baselines rather than static identifiers.

---

## 2. Explanation Faithfulness Evaluation (Fidelity+ and Fidelity-)

To test whether generated explanations are faithful to actual model reasoning rather than visually plausible post-hoc approximations, we benchmarked Fidelity+ and Fidelity- across increasing masking depths $k \in \{1, \dots, 5\}$ on confirmed lateral-movement events:

| Model & Attribution Method | Metric | $k=1$ | $k=2$ | $k=3$ | $k=4$ | $k=5$ | AUC-Fidelity | Faithfulness Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (SHAP Attributions)** | **Fidelity+** ($\Delta P \downarrow$) | 0.0001 | **0.9851** | **0.9982** | **0.9980** | **0.9981** | **0.7959** | **Highly Faithful:** Removing top-2 features collapses model confidence from $0.9988$ to $0.0137$. |
| **XGBoost (SHAP Attributions)** | **Fidelity-** ($|P - \hat{P}|$) | 0.9985 | **0.0510** | **0.0030** | **0.0030** | **0.0008** | **0.2113** | **Sufficient:** Retaining only the top-2 features preserves $> 95\%$ of model confidence. |
| **GAT (Edge Ablation)** | **Fidelity+** ($\Delta P \downarrow$) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | **Diffuse:** Individual edge ablation does not collapse GNN confidence due to multi-head aggregation. |
| **GAT (Edge Ablation)** | **Fidelity-** ($|P - \hat{P}|$) | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | **0.0001** | **Stable:** Target edge decoding retains baseline prediction across minimal subgraphs. |

### Critical Finding on GNN Faithfulness:
- **Tabular SHAP exhibits high, unambiguous faithfulness** ($\text{AUC-Fidelity}^+ = 0.7959$): masking the top 2 features identified by TreeExplainer completely turns off the detector.
- **GNN edge attribution exhibits low discrete sparsity** ($\Delta P_k \sim 10^{-4}$): in a 2-layer GNN with residual skip connections (`input_proj`), layer normalization, and multi-head attention, **no single neighboring edge is individually decisive**. Message passing diffuses representations across the entire receptive field. A graph explanation highlighting a single "most important" neighbor is an oversimplification of a distributed aggregation process.

---

## 3. Explanation Stability Under Controlled Perturbation

We benchmarked attribution stability under controlled, label-preserving telemetry noise:

| Architecture | Perturbation Mode | Trials | Mean Spearman Rank Correlation ($\rho$) | Std Dev ($\sigma$) | Mean Top-3 Jaccard Overlap | Stability Assessment |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **XGBoost** | Gaussian Continuous Feature Jitter ($\sigma = 0.05$) | 5 | **0.6882 – 0.7490** | 0.1133 | **0.9000** | **Robust:** Top-3 feature identity is preserved across $90\%$ of trials despite continuous noise. |
| **GATEdgeDetector** | Decoy Background Edge Injection ($+2$ Decoy Edges) | 3 | **0.9963 – 0.9971** | **0.00004** | **1.0000** | **Highly Stable:** Edge attribution rankings remain virtually invariant under background topology noise. |

---

## 4. Visualizations Walkthrough

Five publication-quality figures were generated and serialized to `figures/`:

1. **SHAP Summary & Feature Impact:** ([`figures/explainability_shap_summary.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_shap_summary.png))  
   Illustrates the mean absolute SHAP value impact across all 25 features on the test set. Confirms that `src_historical_out_volume`, `user_historical_host_count`, and `diurnal_cos` dominate lateral-movement scoring.
2. **GNN Edge Attribution on Attack vs. False-Alarm Subgraphs:** ([`figures/explainability_gnn_edge_attributions.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_gnn_edge_attributions.png))  
   Contrasts the counterfactual edge importance distribution of True Positive Event 110 against False Positive Event 108, showing how message passing weights neighboring edges.
3. **Faithfulness Evaluation Curves:** ([`figures/explainability_faithfulness_curves.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_faithfulness_curves.png))  
   Side-by-side plots of Fidelity+ (probability drop on top-$k$ removal) and Fidelity- (deviation retaining only top-$k$), demonstrating the causal decisiveness of SHAP features vs. GNN distributed representations.
4. **Disagreement & Spatial Diffusion Subgraph Diagram:** ([`figures/explainability_disagreement_subgraph.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_disagreement_subgraph.png))  
   Topological diagram of the Day 23 multi-hop trajectory (`C1 -> C2 -> C5 -> C7`), visually annotating the exact mechanisms behind the perimeter ingress miss (Event 109) and the benign administrative false alarm (Event 108).
5. **Model Confidence Separation Across Detection Categories:** ([`figures/explainability_error_confidence_breakdown.png`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/figures/explainability_error_confidence_breakdown.png))  
   Bar chart comparing mean attack confidence ($N=6$), peak benign false alarm confidence, and mean benign confidence ($N=700$) across Random Forest, XGBoost, GCN, and GAT.

---

## 5. Synthesis: Does Graph Modeling Provide Relational Evidence Beyond Tabular Features?

Evaluating the empirical evidence across global importances, local SHAP attributions, counterfactual edge ablations, and error cases yields a clear scientific conclusion:

### Where Graph Models Provide Distinct Relational Evidence:
1. **Multi-Hop Trajectory Accumulation:** On intermediate and pivot hops (such as Event 110, `C2 -> C5`), GNNs capture relational context from previously traversed edges. The attention mechanism explicitly weights compromised origin hosts, providing topological corroboration that independent event logs lack.
2. **Inductive Unseen Entity Generalization:** As established in Experiment B of the robustness suite, inductive GNNs ([`GraphSAGEEdgeDetector`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/models/gnn/sage.py)) generalize zero-shot to completely novel network infrastructure ($F_1 = 1.0000$ on unseen hosts) by learning structural aggregation functions over local graph neighborhoods.

### Where Graph Models Exhibit Vulnerabilities & Limitations:
1. **Spatial Anomaly Diffusion:** GNN message passing does not isolate anomalies strictly to the offending edge; anomalous node representations contaminate adjacent benign interactions, creating false alarms on routine connections incident to victim hosts (e.g., Event 108).
2. **Perimeter Ingress Smoothing:** At the entry point of an intrusion (Event 109), the source host has zero prior attack edges. Message passing from surrounding benign nodes dilutes the anomaly, causing perimeter detection misses.
3. **Explanation Faithfulness Ambiguity:** Unlike tabular tree models—where SHAP feature attributions correspond to exact, causal decision splits—GNN edge attributions are non-sparse and distributed across redundant attention heads and residual skip connections. A highlighted edge on a graph visualization cannot be assumed to be a singular causal driver of the alert.

### Operational Recommendation:
In enterprise SOC deployments, **hybrid ensemble architectures** provide the optimal trade-off: tabular tree ensembles provide high-precision, low-latency ingress detection without spatial contamination, while graph neural networks provide multi-hop path tracking and zero-shot entity generalization across expanding enterprise infrastructure.

