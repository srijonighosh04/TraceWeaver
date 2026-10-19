# Research Specification: TraceWeaver

**Project Title:** TraceWeaver: Graph Neural Networks for Lateral-Movement Detection  
**Document Version:** 1.0.0  
**Status:** Approved Research Protocol / Pre-Experimental Specification  
**Lead Research Engineer:** TraceWeaver Research Team  

---

## 1. Problem Statement and Motivation

Enterprise cybersecurity operations face severe challenges in detecting **lateral movement**—the phase of an intrusion wherein an adversary, having gained an initial foothold, traverses internal networks using compromised credentials and legitimate remote-administration protocols (e.g., Kerberos, NTLM, RDP, SMB, WMI, SSH) to expand access toward high-value assets.

Traditional enterprise intrusion detection systems (IDS) and Security Information and Event Management (SIEM) rules rely predominantly on:
1. **Signature and heuristic matching:** Easily bypassed by living-off-the-land techniques (e.g., legitimate admin tools used by unauthorized accounts).
2. **Tabular machine learning:** Models (such as Random Forest, Logistic Regression, and Gradient Boosted Decision Trees) that treat authentication events as independent and identically distributed ($i.i.d.$) tabular records.

The fundamental flaw of the tabular assumption in lateral-movement detection is that **lateral movement is intrinsically relational and sequential**. An authentication event from host $A$ to host $B$ cannot be deemed anomalous solely by inspecting its point-in-time attributes (such as authentication type or logon time); its malicious nature emerges from its position in an evolving topological path (e.g., $C_1 \to C_2 \to C_3$), the sudden bridging of network communities, and the context of historical multi-hop credential usage.

Graph Neural Networks (GNNs) offer a natural representational paradigm for this problem by operating over dynamic, heterogeneous enterprise interaction graphs. However, current academic literature exhibits several critical gaps:
- **Overly optimistic claims:** Many studies claim near-perfect detection (e.g., AUROC > 0.99) on synthetic or unrepresentative subsets without accounting for severe class imbalance.
- **Inconsistent evaluation protocols:** Differing preprocessing choices, broad labeling heuristics, and random cross-validation leak topological information between train and test splits (as highlighted by Larroche et al., 2024).
- **Unknown sensitivity to distribution shifts:** Little is known about how GNNs degrade under temporal shifts, previously unseen hosts/users (inductive generalization), and missing telemetry.

**TraceWeaver** is designed as a rigorous empirical investigation to determine whether graph-based machine learning offers genuine, reproducible advantages over tabular baselines, and to delineate the exact operational boundaries under which these advantages persist.

---

## 2. Research Questions

### Primary Research Question
> **Can graph-based machine learning detect lateral movement more effectively than traditional tabular machine learning, and under which evaluation conditions does any advantage persist?**

### Secondary Research Questions
1. **Model Architecture Comparison:** Do Graph Convolutional Networks (GCN) and Graph Attention Networks (GAT) outperform tuned Random Forest and XGBoost classifiers when evaluated under identical feature availability?
2. **Extreme Class Imbalance & Rarity:** Are graph models more effective at detecting rare lateral-movement events when the malicious-to-benign ratio is representative of realistic enterprise environments ($\le 10^{-4}$)?
3. **Inductive Generalization:** How well do graph models generalize to previously unseen hosts or users compared to tabular baselines?
4. **Temporal Robustness & Distribution Shifts:** How does model performance change when trained on historical time windows and evaluated on future operational periods?
5. **Robustness to Incomplete Telemetry:** How sensitive are graph models to missing nodes, dropped authentication edges, or incomplete event telemetry?
6. **Interpretability & Path Attribution:** Can graph explanation methods (e.g., GNNExplainer, SubgraphX) reliably identify authentic multi-hop attack paths and suspicious relationships without high false-attribution rates?
7. **Graph Construction Sensitivity:** How significantly does the choice of graph representation (e.g., bipartite user-host graphs vs. host-to-host interaction graphs with edge attributes) affect detection efficacy?

---

## 3. Testable Hypotheses

All hypotheses in TraceWeaver are **provisional scientific hypotheses** subject to empirical verification, falsification, and null-hypothesis testing. They must not be treated as established findings.

* **Provisional Hypothesis 1 (H1 — Representation Advantage):**  
  *Graph models improve detection performance over tabular baselines under at least some evaluation conditions (specifically when multi-hop relational structure and neighborhood context provide distinguishing signal).*
  * **Null Hypothesis ($H_{1,0}$):** GNNs achieve equal or lower Area Under the Precision-Recall Curve (AUPRC) compared to tuned tabular baselines across all evaluation regimes.

* **Provisional Hypothesis 2 (H2 — Rare Event Sensitivity & Alert Burden):**  
  *Graph models may improve recall on rare lateral-movement events, potentially at the cost of increased false positives due to neighborhood score diffusion.*
  * **Null Hypothesis ($H_{2,0}$):** GNNs exhibit identical or lower recall at fixed low false-positive rates (e.g., $\text{FPR} \le 10^{-3}$) compared to tabular baselines.

* **Provisional Hypothesis 3 (H3 — Inductive & Temporal Degradation):**  
  *Graph models trained on earlier periods behave differently on future periods or unseen entities, experiencing performance degradation when structural graph patterns shift.*
  * **Null Hypothesis ($H_{3,0}$):** GNN detection metrics remain statistically invariant across chronological future splits and inductive held-out host partitions.

* **Provisional Hypothesis 4 (H4 — Relational Information Sensitivity):**  
  *Graph-model performance degrades monotonically when relevant relational information (edges or intermediate nodes) is removed or missing from event telemetry.*
  * **Null Hypothesis ($H_{4,0}$):** GNN performance is invariant to edge dropout rates up to 50% in the test interaction graph.

* **Provisional Hypothesis 5 (H5 — Explanation Faithfulness):**  
  *Graph explanations identify useful attack-related relationships, but their faithfulness must be evaluated through rigorous perturbation tests rather than visual plausibility alone.*
  * **Null Hypothesis ($H_{5,0}$):** Explanatory subgraphs selected by GNNExplainer show no higher overlap with ground-truth red-team paths than randomly selected incident subgraphs.

---

## 4. Scope and Non-Goals

### In-Scope
- Host authentication logs and remote logon events (Kerberos, NTLM, Network, Interactive).
- Bipartite and directed multigraph construction from operational enterprise audit logs.
- Comparative evaluation between tabular classifiers (Random Forest, XGBoost, MLP) and graph neural networks (GCN, GAT, GraphSAGE).
- Chronological time-series evaluation splits preventing temporal leakage.
- Inductive splits isolating unseen hosts and users.
- Systematic perturbation testing (edge dropping, node removal, attribute masking).
- Quantitative faithfulness metrics for graph explainability.

### Non-Goals (Explicitly Out of Scope)
- **Deep Packet Inspection (DPI):** TraceWeaver does not analyze raw PCAP payloads or packet content.
- **Kernel-Level Provenance Tracing:** Does not track fine-grained intra-host syscall provenance DAGs (e.g., `read()` / `write()` / `clone()` system calls within a single OS).
- **Automated Active Remediation:** TraceWeaver evaluates detection and ranking algorithms; it does not implement automated firewall blocking or host isolation mechanisms.
- **Real-Time Streaming Production Deployment:** The focus is on offline scientific benchmarking and evaluation methodology, not a 24/7 industrial production service.

---

## 5. Proposed Models and Baselines

To ensure fair and rigorous benchmarking, all models will be evaluated under identical information constraints. Tabular models will be evaluated on both raw event features and graph-derived centrality features (to test whether tabular models simply need graph features or if end-to-end GNN message passing is necessary).

```mermaid
graph TD
    Data[Raw Authentication Logs] --> Feat[Feature Extraction & Graph Construction]
    Feat --> Tab[Tabular Baselines]
    Feat --> Graph[Graph Neural Networks]
    
    Tab --> LR[Logistic Regression]
    Tab --> RF[Random Forest]
    Tab --> XGB[XGBoost / LightGBM]
    Tab --> TMLP[Tabular MLP]
    
    Graph --> GCN[Graph Convolutional Network]
    Graph --> GAT[Graph Attention Network]
    Graph --> SAGE[GraphSAGE Inductive]
    Graph --> DynGNN[Temporal Edge GNN]
    
    Tab --> Bench[Evaluation Suite: AUPRC, P@k, FPR@Recall, Shifts]
    Graph --> Bench
```

### 5.1 Tabular Baselines
1. **Logistic Regression (Class-Weighted):** Linear baseline serving as a calibrated reference.
2. **Random Forest (Balanced):** Ensemble of decision trees with cost-sensitive bagging to address class imbalance.
3. **XGBoost / LightGBM:** State-of-the-art gradient boosted decision trees with `scale_pos_weight` tuning.
4. **Tabular Multi-Layer Perceptron (MLP):** Feed-forward deep architecture trained on normalized event features.

### 5.2 Graph Neural Networks
1. **Graph Convolutional Network (GCN):** Spectral-approximation graph convolutions (Kipf & Welling) over host interaction graphs.
2. **Graph Attention Network (GAT):** Multi-head self-attention over local neighborhoods (Veličković et al.) allowing anisotropic message passing.
3. **GraphSAGE (Sample and Aggregate):** Inductive neighborhood sampling and aggregation (Hamilton et al.), essential for scaling and generalizing to unseen hosts.
4. **Dynamic / Temporal Edge Predictor:** Temporal snapshot GNN or continuous-time link predictor mapping evolving credential usage.

---

## 6. Proposed Metrics

Standard accuracy and unweighted ROC curves are fundamentally misleading in enterprise cybersecurity where benign authentications exceed $10^8$ and malicious events number in the hundreds. TraceWeaver adopts metrics tailored for extreme class imbalance and operational SOC utility:

1. **Area Under the Precision-Recall Curve (AUPRC / Average Precision):**  
   The primary comparative metric. Unlike AUROC, AUPRC directly penalizes false positive inflation in sparse positive regimes.
2. **Area Under the ROC Curve (AUROC):**  
   Retained for historical comparability with existing literature, but interpreted cautiously.
3. **Precision@k ($P@k$) for $k \in \{10, 50, 100, 500\}$:**  
   Simulates operational SOC triage capacity. Represents the precision achieved when an analyst reviews only the top-$k$ highest risk alerts per day.
4. **Recall@k ($R@k$) for $k \in \{10, 50, 100, 500\}$:**  
   Proportion of all true lateral movement events captured within the top-$k$ alerts.
5. **False Positive Rate at Target Recall ($\text{FPR}@90\%$, $\text{FPR}@95\%$):**  
   The rate of false alarms generated when the detection threshold is adjusted to capture 90% or 95% of attacks.
6. **F1-Score (Optimal and Threshold-Agnostic):**  
   Calculated at best threshold on validation set and evaluated on test set.

---

## 7. Data Requirements and Graph Representation

### 7.1 Graph Formulation
Enterprise authentication telemetry naturally forms a **time-attributed, heterogeneous multigraph**:
$$\mathcal{G}(t) = (\mathcal{V}_U, \mathcal{V}_C, \mathcal{E}(t), \mathcal{X}_V, \mathcal{X}_E)$$
- **Node sets:**
  - $\mathcal{V}_U$: User accounts (e.g., `U147@DOM1`).
  - $\mathcal{V}_C$: Computers / Endpoints (e.g., `C625`).
- **Edge set $\mathcal{E}(t)$:** Directed authentication events $(u, c_{\text{src}}, c_{\text{dst}}, t)$ indicating user $u$ authenticated from computer $c_{\text{src}}$ to computer $c_{\text{dst}}$ at time $t$.
- **Edge attributes $\mathcal{X}_E$:** Authentication package (Kerberos, NTLM, Negotiate), logon type (Network, Interactive, Batch), orientation (LogOn, LogOff), and outcome (Success, Failure).

TraceWeaver supports both:
1. **Bipartite Heterogeneous Formulation:** Explicit nodes for Users and Computers with heterogeneous message passing.
2. **Projected Host Interaction Multigraph:** Nodes represent Computers; edges represent authentication flows with user identity embedded as edge attributes.

---

## 8. Experimental Design

TraceWeaver executes five distinct evaluation protocols to answer the primary and secondary research questions:

| Protocol | Purpose | Split Strategy | Target Metric |
| :--- | :--- | :--- | :--- |
| **Protocol 1: Temporal Holdout** | Standard benchmark; prevents future leakage | Train: Days $1 \dots T_1$<br>Val: Days $T_1+1 \dots T_2$<br>Test: Days $T_2+1 \dots T_3$ | AUPRC, $P@k$, AUROC |
| **Protocol 2: Inductive Generalization** | Evaluates unseen hosts / users | Mask $20\%$ of hosts during training; evaluate only on subgraphs involving unseen entities | Inductive AUPRC, $R@50$ |
| **Protocol 3: Rarity Stress-Testing** | Tests model stability across imbalance levels | Subsample benign background at varying ratios ($10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}$) | AUPRC vs. Pos-to-Neg Curve |
| **Protocol 4: Graph Perturbation** | Tests robustness to missing telemetry | Randomly drop $5\%, 10\%, 20\%, 50\%$ of edges/nodes in test graph | Performance degradation $\Delta$ |
| **Protocol 5: Explainability Fidelity** | Evaluates explanation faithfulness | Generate subgraphs via GNNExplainer; compute fidelity and intersection with red team paths | Fidelity+, Fidelity-, Path Jaccard |

---

## 9. Threats to Validity

1. **Construct Validity:**  
   *Risk:* Ground truth labels from red-team logs may not capture 100% of adversarial actions, or may label background noise incorrectly.  
   *Mitigation:* Strict adherence to documented red-team events matching exact 4-tuples `(time, user, source_computer, dest_computer)` as formalized by Larroche et al. (2024).
2. **Internal Validity (Data Leakage):**  
   *Risk:* Random $k$-fold cross-validation in graph datasets creates topological leakage between train and test sets.  
   *Mitigation:* Strict chronological temporal splitting. Transductive training strictly limits edge visibility to past timestamps.
3. **External Validity:**  
   *Risk:* Findings on a single enterprise dataset (e.g., LANL) may not generalize to different enterprise architectures or cloud-native networks.  
   *Mitigation:* Explicitly document environment assumptions and benchmark across multiple temporal epochs.
4. **Statistical Conclusion Validity:**  
   *Risk:* High variance due to low positive counts (e.g., hundreds of attack events).  
   *Mitigation:* Repeated experimental runs across multiple random seeds with 95% bootstrapped confidence intervals.

---

## 10. Reproducibility Requirements

- **Deterministic Seeds:** Fixed random seeds for Python, NumPy, PyTorch, and scikit-learn across all scripts.
- **Config-Driven Architecture:** All hyperparameters, data paths, and evaluation flags stored in declarative YAML files.
- **Raw vs. Derived Separation:** Raw data files are treated as read-only. All intermediate graphs and features written to `data/interim/` or `data/processed/`.
- **Environment Pinning:** Dependencies tracked in `pyproject.toml`.
- **Test-Driven Verification:** Core modules must pass automated unit tests (`pytest`) before experiment execution.

---

## 11. Ethical Considerations

- **Dual-Use Assessment:** TraceWeaver develops defensive detection and explanation mechanisms. It does not publish new exploit primitives or weaponized lateral movement tools.
- **Data Privacy & Redaction:** All datasets evaluated (LANL, OpTC) are publicly released and fully anonymized by their respective research institutions. TraceWeaver preserves anonymization throughout analysis.
- **Responsible Disclosure:** Any unexpected vulnerabilities uncovered in benchmark tools or public pipelines will follow standard responsible disclosure practices.

---

## 12. Expected Contributions

1. A standardized, reproducible benchmark comparing tabular ML and GNNs on enterprise lateral movement under strict temporal and inductive constraints.
2. Empirical quantification of the performance degradation suffered by graph models under missing telemetry and temporal distribution shifts.
3. Quantitative evaluation of GNN explanation faithfulness on true red-team attack paths.
4. An open-source, modular research framework with CPU-first testing support and deterministic configuration tracking.
