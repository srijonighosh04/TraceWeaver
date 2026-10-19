# Research Specification: TraceWeaver

**Project Title:** TraceWeaver: Graph Neural Networks for Lateral-Movement Detection  
**Document Version:** 1.1.0  
**Status:** Literature-Updated Research Specification  
**Lead Research Engineer:** TraceWeaver Research Team  
**Last Updated:** October 2026 (Post-Literature Review Revisions)  

---

## 1. Problem Statement and Literature Motivation

Enterprise cybersecurity operations face severe challenges in detecting **lateral movement**—the phase of an intrusion wherein an adversary, having gained an initial foothold, traverses internal networks using compromised credentials and legitimate remote-administration protocols (e.g., Kerberos, NTLM, RDP, SMB, WMI) to expand access toward high-value assets [Al-Eroud & Karabatis, 2020].

Traditional enterprise intrusion detection systems (IDS) and Security Information and Event Management (SIEM) rules rely predominantly on:
1. **Signature and heuristic matching:** Easily bypassed by living-off-the-land (LotL) techniques that leverage native administrative utilities.
2. **Tabular machine learning:** Models (such as Random Forest, Logistic Regression, and XGBoost) that treat authentication events as independent and identically distributed ($i.i.d.$) tabular records.

The fundamental flaw of the $i.i.d.$ tabular assumption in lateral-movement detection is that **lateral movement is intrinsically relational, sequential, and contextual**. An authentication event from host $A$ to host $B$ cannot be deemed anomalous solely by inspecting its point-in-time attributes (such as authentication type or logon time); its malicious nature emerges from its position in an evolving topological path (e.g., $C_1 \to C_2 \to C_3$), the sudden bridging of network communities, and the context of historical multi-hop credential usage [Bowman et al., 2020; King & Huang, 2022].

Graph Neural Networks (GNNs) offer a natural representational paradigm for this problem by operating over dynamic, heterogeneous enterprise interaction graphs. However, recent critical audits of cybersecurity machine learning [Arp et al., USENIX Security 2022; Larroche, ESORICS 2024 / arXiv:2607.29390] have revealed major flaws in the existing literature:
- **Overly optimistic claims:** Many prior studies claim near-perfect detection (e.g., AUROC $> 0.99$) by relying on arbitrary data filtering, broad heuristic labeling, or random cross-validation that leaks future edges into training sets.
- **The Tabular Baseline Deficit:** Established machine learning research [Grinsztajn et al., NeurIPS 2022] proves that tuned gradient-boosted decision trees (XGBoost) routinely outperform deep neural networks on tabular datasets. Yet, existing graph security papers rarely evaluate whether an XGBoost model *augmented with graph topological features* can match or exceed GNN performance with a fraction of the computational cost.
- **Unexamined Operational Fragility:** No prior study has systematically mapped the performance breakdown of GNNs under **incomplete telemetry** (e.g., 5% to 50% dropped authentication logs), nor quantitatively evaluated whether graph explanations (GNNExplainer) faithfully highlight true multi-hop red-team attack trajectories rather than noisy background infrastructure.

**TraceWeaver** is designed as a rigorous empirical investigation to determine whether graph-based machine learning offers genuine, reproducible advantages over tabular baselines, and to delineate the exact operational boundaries under which these advantages persist.

---

## 2. Research Questions

### Primary Research Question (Refined)
> **Under what operational conditions (extreme class imbalance, missing telemetry, unseen hosts, and explainability constraints) does graph-based machine learning offer a measurable advantage over tree-based ensembles augmented with graph features for detecting lateral movement in enterprise networks?**

### Secondary Research Questions
1. **RQ1 (Model Comparison with Graph-Feature Augmentation):** Do Graph Convolutional Networks (GCN) and Graph Attention Networks (GAT) outperform tuned Random Forest and XGBoost models when the tree-based ensembles are also provided with graph-derived topological features (in-degree, out-degree, PageRank, ego-network counts)?
2. **RQ2 (Extreme Class Imbalance & Base-Rate Fallacy):** Under realistic enterprise class imbalance ($\le 10^{-4}$), do graph models achieve higher Recall@k and lower False Positive Rates at 95% target recall ($\text{FPR}@95\%$) than tabular baselines, or do they suffer from alert fatigue due to neighborhood score diffusion?
3. **RQ3 (Inductive Generalization to Unseen Hosts):** How does the performance degradation of inductive GNNs (GraphSAGE) compare to tabular models when evaluated on previously unseen enterprise hosts?
4. **RQ4 (Temporal Distribution Shift):** How does model performance degrade across progressive future chronological periods (e.g., Days 22–58 on LANL Cyber1) after training on historical baselines (Days 1–14)?
5. **RQ5 (Missing Telemetry & Edge Perturbation):** How sensitive are GNNs vs. tabular models to progressive edge and node dropout (5%, 10%, 20%, 50% missing authentication telemetry)?
6. **RQ6 (Faithfulness of Graph Explanations):** Do explanatory subgraphs generated by GNNExplainer satisfy quantitative faithfulness metrics (Fidelity+, Fidelity-, Sparsity) when evaluated against verified ground-truth red-team traversal paths?
7. **RQ7 (Representation Formulation):** How significantly does graph construction (edge-attributed host multigraph vs. bipartite user-host interaction graph) affect detection efficacy?

---

## 3. Testable Hypotheses

All hypotheses in TraceWeaver are **provisional scientific hypotheses** subject to empirical verification, falsification, and null-hypothesis testing. They must not be treated as established findings.

* **Provisional Hypothesis 1 (H1 — Representation & Message-Passing Advantage):**  
  *End-to-end Graph Neural Networks (GCN, GAT, GraphSAGE) achieve higher Area Under the Precision-Recall Curve (AUPRC) than tuned tabular baselines (XGBoost, Random Forest), even when tabular baselines are augmented with graph centrality and degree features.*
  * **Null Hypothesis ($H_{1,0}$):** XGBoost augmented with graph topological features achieves equal or higher AUPRC compared to GCN and GAT on chronological test sets ($\Delta \text{AUPRC} \le 0$).

* **Provisional Hypothesis 2 (H2 — Rare Event Alert Burden & Score Diffusion):**  
  *Graph models may improve recall on rare lateral-movement events, but will generate higher false-positive rates at target recall levels ($\text{FPR}@95\%$) compared to tree ensembles due to score diffusion across dense graph neighborhoods.*
  * **Null Hypothesis ($H_{2,0}$):** GNNs achieve an equal or lower $\text{FPR}@95\%$ recall compared to tabular baselines under operational imbalance ($\le 10^{-4}$).

* **Provisional Hypothesis 3 (H3 — Inductive Generalization Robustness):**  
  *Inductive GraphSAGE models maintain higher relative detection performance than tabular baselines when evaluated on subgraphs containing previously unseen hosts (held-out inductive partition).*
  * **Null Hypothesis ($H_{3,0}$):** The relative performance degradation ($\Delta \text{AUPRC}_{\text{inductive}}$) of GraphSAGE is greater than or equal to that of XGBoost when evaluated on unseen hosts.

* **Provisional Hypothesis 4 (H4 — Fragility to Missing Telemetry):**  
  *GNN performance degrades monotonically and at a faster rate than tabular baselines as authentication edges are progressively dropped (5% to 50% missingness), due to multi-hop message passing disruption.*
  * **Null Hypothesis ($H_{4,0}$):** The rate of performance degradation ($\frac{d\text{AUPRC}}{d\text{dropout}}$) for GNNs is less than or equal to the rate of degradation for tabular models under missing telemetry.

* **Provisional Hypothesis 5 (H5 — Explanation Faithfulness vs. Spurious Attribution):**  
  *GNNExplainer produces explanatory subgraphs that exhibit statistically significant overlap with verified red-team attack paths (Jaccard similarity $> \text{random baseline}$) and high Fidelity+, but suffers from fidelity degradation on high-degree server nodes.*
  * **Null Hypothesis ($H_{5,0}$):** Explanatory subgraphs selected by GNNExplainer show no higher overlap with ground-truth red-team paths than random degree-matched subgraphs.

---

## 4. Scope and Non-Goals

### In-Scope
- Enterprise authentication telemetry (Kerberos, NTLM, Network, Interactive, Batch logons).
- Bipartite and directed edge-attributed multigraph construction from operational enterprise audit logs (LANL Cyber1).
- Controlled three-tier model comparison:
  - **Tier 1:** Raw Tabular ML (Logistic Regression, Random Forest, XGBoost).
  - **Tier 2:** Graph-Feature-Augmented Tabular ML (XGBoost + In/Out Degree, PageRank, Clustering Coefficients).
  - **Tier 3:** End-to-End Graph Neural Networks (GCN, GAT, GraphSAGE).
- Strict chronological time-series evaluation splits preventing temporal and topological leakage.
- Inductive splits isolating unseen hosts.
- Systematic perturbation testing (5%–50% edge and node dropout).
- Quantitative mathematical faithfulness metrics for graph explainability (Fidelity+, Fidelity-, Sparsity).

### Non-Goals (Explicitly Out of Scope)
- **Deep Packet Inspection (DPI):** TraceWeaver does not analyze raw PCAP payloads.
- **Kernel-Level Syscall Provenance:** Does not track intra-host OS system call DAGs (`read()` / `write()` / `clone()`).
- **Automated Active Remediation:** TraceWeaver evaluates detection and ranking algorithms; it does not implement automated firewall blocking or host isolation.
- **Production 24/7 Deployment:** Focus is on offline scientific benchmarking and evaluation methodology, not industrial engineering.

---

## 5. Proposed Models and Controlled Baseline Tiers

```mermaid
graph TD
    Data[Raw Authentication Logs] --> Feat[Feature Extraction & Graph Construction]
    
    Feat --> T1[Tier 1: Raw Tabular Baselines]
    Feat --> T2[Tier 2: Graph-Feature-Augmented Tabular]
    Feat --> T3[Tier 3: End-to-End Graph Neural Networks]
    
    T1 --> RF1[Random Forest (Raw Features)]
    T1 --> XGB1[XGBoost (Raw Features)]
    
    T2 --> RF2[Random Forest + Graph Centrality Features]
    T2 --> XGB2[XGBoost + Graph Centrality Features]
    
    T3 --> GCN[GCN (Edge-Attributed)]
    T3 --> GAT[GAT (Multi-Head Attention)]
    T3 --> SAGE[GraphSAGE (Inductive Neighborhood Aggregation)]
    
    T1 --> Bench[Evaluation Suite: AUPRC, P@k, FPR@95%, Perturbations, Fidelity]
    T2 --> Bench
    T3 --> Bench
```

### 5.1 Baseline Tiers
1. **Tier 1 (Raw Tabular):** Models trained strictly on per-event tabular features (auth type, logon type, orientation, outcome, time-of-day, cross-host flag).
2. **Tier 2 (Graph-Augmented Tabular):** Models trained on per-event tabular features *plus* graph topological attributes computed on the training graph snapshot (source and destination in-degree, out-degree, degree ratios, PageRank, hub/authority scores).
3. **Tier 3 (End-to-End GNNs):**
   - **GCN [Kipf & Welling, 2017]:** First-order localized spectral convolutions with edge-attribute projection.
   - **GAT [Veličković et al., 2018]:** Multi-head self-attention over local neighborhoods to dynamically weight anomalous edges.
   - **GraphSAGE [Hamilton et al., 2017]:** Inductive neighborhood sampling and aggregation, enabling generalization to unseen hosts.

---

## 6. Proposed Metrics

Standard accuracy and unweighted ROC curves are fundamentally misleading in enterprise cybersecurity where benign authentications exceed $10^8$ and malicious events number in the hundreds [Sommer & Paxson, 2010; Larroche, 2024]. TraceWeaver enforces metrics tailored for extreme class imbalance and operational SOC triage:

1. **Area Under the Precision-Recall Curve (AUPRC / Average Precision):**  
   The primary comparative metric. Directly penalizes false positive inflation in sparse positive regimes.
2. **Area Under the ROC Curve (AUROC):**  
   Retained as a secondary metric for historical comparability, interpreted with caution.
3. **Precision@k ($P@k$) for $k \in \{10, 50, 100\}$:**  
   Simulates operational SOC triage capacity. Represents the precision achieved when an analyst reviews only the top-$k$ highest risk alerts per day.
4. **Recall@k ($R@k$) for $k \in \{10, 50, 100\}$:**  
   Proportion of all true lateral movement events captured within the top-$k$ alerts.
5. **False Positive Rate at Target Recall ($\text{FPR}@90\%$, $\text{FPR}@95\%$):**  
   The rate of false alarms generated when the detection threshold is adjusted to capture 90% or 95% of attacks.
6. **Explanation Fidelity & Sparsity:**  
   - $\text{Fidelity}+ = y_i - \hat{y}_i^{G \setminus G_{\text{exp}}}$ (Probability drop when explanatory subgraph is removed).
   - $\text{Fidelity}- = y_i - \hat{y}_i^{G_{\text{exp}}}$ (Probability difference when only explanatory subgraph is preserved).
   - $\text{Sparsity} = 1 - \frac{|\mathcal{E}_{\text{exp}}|}{|\mathcal{E}|}$ (Compactness of the identified path).

---

## 7. Experimental Protocols

TraceWeaver executes five distinct evaluation protocols to answer the primary and secondary research questions:

| Protocol | Purpose | Split Strategy | Primary Metric |
| :--- | :--- | :--- | :--- |
| **Protocol 1: Chronological Temporal Benchmark** | Controlled comparison of Tier 1, 2, and 3 models without future leakage | Train: Days 1–14<br>Val: Days 15–21<br>Test: Days 22–58 | AUPRC, $P@50$, $\text{FPR}@95\%$ |
| **Protocol 2: Inductive Host Generalization** | Evaluates generalization to previously unseen computers | Mask 20% of hosts from training graph; evaluate on test subgraphs with unseen hosts | Inductive AUPRC, $R@50$ |
| **Protocol 3: Rarity Stress-Testing** | Tests model stability across varying imbalance levels | Subsample benign background at ratios ($10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}$) | AUPRC vs. Base-Rate Curve |
| **Protocol 4: Missing Telemetry & Perturbation** | Tests robustness to dropped event logs | Progressively drop 5%, 10%, 20%, 50% of test edges and nodes | $\Delta \text{AUPRC}$, $\frac{d\text{AUPRC}}{d\text{dropout}}$ |
| **Protocol 5: Explainability Faithfulness** | Evaluates mathematical fidelity on verified red-team paths | Generate subgraphs via GNNExplainer; compare against `redteam.txt` trajectories | Fidelity+, Fidelity-, Path Jaccard |

---

## 8. Threats to Validity and Mitigation

1. **Construct Validity (Label Alignment):**  
   *Risk:* Broad heuristic labeling artificially inflates metrics by labeling benign tasks as attacks.  
   *Mitigation:* Strict adherence to verified 4-tuple matching `(time, user, source_computer, dest_computer)` from `redteam.txt`, following Larroche [ESORICS 2024].
2. **Internal Validity (Temporal and Topological Leakage):**  
   *Risk:* Random cross-validation or including test edges in GNN message passing leaks structural information.  
   *Mitigation:* Strict chronological temporal splitting. Graph snapshots at time $t$ only contain edges from $t' \le t$.
3. **External Validity:**  
   *Risk:* Findings on LANL Cyber1 may reflect Los Alamos-specific network topology.  
   *Mitigation:* Explicitly document topology characteristics (degree distributions, diurnal cycles) and validate core modules against synthetic and Mordor ATT&CK scenarios.
4. **Statistical Conclusion Validity:**  
   *Risk:* Small positive sample sizes causing high metric variance.  
   *Mitigation:* Repeated experimental runs across 5 fixed random seeds with bootstrapped 95% confidence intervals.

---

## 9. Expected Contributions

1. **The First Controlled Tabular-vs-GNN Benchmark for Lateral Movement:** Establishing whether GNN message passing provides a real advantage over tuned XGBoost models augmented with graph features.
2. **First Empirical Mapping of GNN Breakdown Under Incomplete Telemetry:** Quantifying how dropped logs (5%–50% missingness) degrade GNN vs. tabular detection performance.
3. **Quantitative Benchmark of GNN Explanation Faithfulness:** Replacing subjective subgraph visualizations with rigorous Fidelity+, Fidelity-, and ground-truth red-team path Jaccard evaluations.
4. **Reproducible, CPU-Verified Research Framework:** An open-source, config-driven framework ensuring complete experimental reproducibility.
