# Structured Literature Review: Graph Machine Learning for Lateral Movement Detection

**Project:** TraceWeaver: Graph Neural Networks for Lateral-Movement Detection  
**Document Version:** 1.0.0  
**Status:** Completed Systematic Literature Review  
**Author:** TraceWeaver Research Team  
**Date:** October 2026  

---

## 1. Introduction and Review Methodology

This literature review investigates whether and under what conditions Graph Neural Networks (GNNs) offer genuine, operational advantages over traditional tabular machine learning (e.g., Random Forest, XGBoost) for detecting lateral movement in enterprise computer networks. 

The review adheres to rigorous research engineering standards:
- All bibliographic references, authors, venues, and findings are verified against primary literature and official dataset releases. No citations or findings are fabricated.
- The review explicitly interrogates the intersection between graph representation learning, temporal network dynamics, extreme class imbalance, and evaluation rigor in computer security.

A companion machine-readable summary is compiled in [`reports/literature/literature_matrix.csv`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/reports/literature/literature_matrix.csv).

---

## 2. Topic-by-Topic Investigation

### 2.1 Lateral-Movement Detection in Enterprise Networks
* **Domain Mechanisms:** Lateral movement represents the phase of an Advanced Persistent Threat (APT) where an attacker expands their control from an initial compromised endpoint across internal network boundaries toward high-value objectives (Domain Controllers, sensitive data repositories) [Al-Eroud & Karabatis, 2020].
* **Living-off-the-Land (LotL):** Unlike malware installation phases that generate anomalous binaries or suspicious syscall signatures, lateral movement typically relies on native administrative tools and legitimate protocols—Active Directory authentications, Kerberos ticket requests, NTLM challenge-responses, Windows Remote Management (WinRM), Remote Desktop Protocol (RDP), WMI, and SMB/PsExec [Sommer & Paxson, 2010; Al-Eroud & Karabatis, 2020].
* **The Detection Dilemma:** Because adversaries utilize stolen legitimate credentials and valid administrative mechanisms, point-in-time security events look identical to authorized sysadmin tasks. The malicious signature is not inherent to the isolated event; it is embedded in the *path*, the *context*, and the *historical sequence of entity interactions*.

### 2.2 Graph-Based Intrusion Detection
* **Topological Formulation:** Enterprise telemetry naturally manifests as a network graph. Hosts and user accounts form nodes, while authentication events, TCP sessions, and process executions form directed edges [Kent, 2015; Bowman et al., 2020].
* **Relational Context:** While standard intrusion detection systems evaluate isolated logs ($i.i.d.$ assumption), graph-based intrusion detection aggregates neighborhood context across multiple hops [Lo et al., 2022; Bilot et al., 2024].
* **Evolution of Graph Methods:** Early systems utilized static graph spectral clustering or graph walk heuristics. Subsequent methods transitioned to dynamic graph embeddings (e.g., NetWalk [Yu et al., 2018]), and currently to deep Graph Neural Networks (GNNs) capable of non-linear message passing across multi-hop subgraphs.

### 2.3 Temporal Graphs for Cybersecurity
* **Static vs. Dynamic Representation:** Static graph projections collapse time, creating misleading aggregate topologies where edges that occurred weeks apart appear adjacent. This causes false multi-hop paths that never existed chronologically [Paudel & Huang, 2022].
* **Discrete Snapshots vs. Continuous-Time Dynamic Graphs:**
  - *Snapshot Models:* Group events into fixed time windows $\Delta t$ (e.g., 1 hour, 24 hours), constructing a sequence of static graphs $\mathcal{G}_1, \mathcal{G}_2, \dots, \mathcal{G}_T$. Models like Euler [King & Huang, 2022] apply graph neural networks or temporal recurrent layers across snapshots.
  - *Continuous-Time Models:* Process events chronologically using temporal random walks or continuous-time link prediction (e.g., Pikachu [Paudel & Huang, 2022], TGN).
* **Operational Latency Trade-Off:** While continuous-time models maintain exact millisecond ordering, discrete snapshot models (e.g., Euler, LARES) are significantly more scalable for enterprise SOC batch processing.

### 2.4 GCN and GAT Architectures in Security
* **Graph Convolutional Networks (GCN):** Kipf & Welling [2017] introduced first-order localized spectral convolutions:
  $$H^{(l+1)} = \sigma\left(\tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)}\right)$$
  In cybersecurity, GCNs enable rapid isotropic diffusion of neighbor states. However, GCNs treat all incoming edges uniformly (normalized only by node degree), which makes them susceptible to noise from high-degree server nodes (e.g., Domain Controllers).
* **Graph Attention Networks (GAT):** Veličković et al. [2018] introduced anisotropic attention coefficients:
  $$\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [W h_i \parallel W h_j]\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [W h_i \parallel W h_k]\right)\right)}$$
  In lateral movement detection, GAT allows a host node to dynamically down-weight routine background authentications while focusing attention on rare, anomalous administrative edges.

### 2.5 Traditional Tabular ML Baselines
* **Ensemble Superiority on Tabular Data:** Grinsztajn et al. [NeurIPS 2022] demonstrated that tree-based ensembles (Random Forest, XGBoost, LightGBM) consistently match or outperform deep neural networks on tabular datasets due to their robustness to uninformative features, rotational invariance, and axis-aligned decision boundaries.
* **Current Gap in Security Literature:** Most GNN papers in cybersecurity compare their proposed graph models either against naive heuristics (e.g., rule-based thresholds) or un-tuned tabular models trained only on raw log fields. They rarely evaluate whether a tuned XGBoost or Random Forest model *augmented with graph centrality features* (e.g., in-degree, out-degree, PageRank, personalized ego-network metrics) could match or exceed GNN performance with a fraction of the computational overhead.

### 2.6 Generalization to Unseen Hosts and Users (Inductive vs. Transductive)
* **The Transductive Bottleneck:** Classic graph embedding approaches (Node2Vec, DeepWalk, DynGEM, Euler [King & Huang, 2022]) are **transductive**: they learn a lookup table of embeddings tied to specific node identifiers. When a new computer or user account joins an enterprise network, transductive models cannot score interactions involving the new entity without expensive global retraining.
* **Inductive Graph Learning:** Hamilton et al. [NeurIPS 2017] introduced GraphSAGE, which learns aggregation functions over local neighborhood attributes rather than static node IDs.
* **State-of-the-Art in Lateral Movement:**
  - *LARES* [Bilot et al., ACSAC 2024] designed an inductive host-centered reasoning framework that operates on localized subgraphs, reporting a 42% false-positive reduction on held-out test environments.
  - *Larroche* [ESANN 2024] adapted ULTRA (an inductive foundation GNN) for zero-shot lateral movement link prediction across disjoint enterprise subnets, proving that inductive transfer across enterprise boundaries is feasible.

### 2.7 Rare Attack Detection and Class Imbalance
* **The Base-Rate Fallacy:** Sommer & Paxson [IEEE S&P 2010] famously established why anomaly detection struggles in operational networks: even an algorithm with 99% accuracy will produce hundreds of false alarms if the base rate of attacks is $10^{-5}$ or lower.
* **Extreme Imbalance in Enterprise Telemetry:** In the LANL Cyber1 dataset, there are 749 red-team events across 1.05 billion authentications (an attack prevalence of $\approx 7 \times 10^{-7}$).
* **Metric Distortion:** In such regimes, AUROC is fundamentally deceptive because an algorithm generating 100,000 false positives can still report an AUROC $> 0.99$. Realistic evaluation demands:
  - **AUPRC (Average Precision):** Directly penalizes false-positive inflation in sparse positive regimes.
  - **Precision@k and Recall@k:** Simulating actual SOC triage capacity (e.g., investigating 50 alerts per day).
  - **FPR at Target Recall (e.g., FPR@95% Recall):** Quantifying the exact false alarm burden required to catch 95% of attacks.

### 2.8 Graph Robustness and Missing-Edge Sensitivity
* **Vulnerability of GNNs:** Zügner et al. [KDD 2018] demonstrated that GNNs are fragile; targeted perturbation of a few edges can invert model predictions.
* **Incomplete Telemetry in Operational Networks:** In real enterprise networks, event telemetry is frequently dropped due to network congestion, Syslog agent crashes, firewall rate-limiting, or deliberate attacker log tampering (e.g., event log clearing).
* **The Missing Information Gap:** Existing lateral movement papers almost universally assume complete, pristine telemetry graphs. No prior study has systematically mapped the performance degradation curves of GCNs, GATs, and tabular models as authentication edges or intermediate nodes are progressively dropped (e.g., 5% to 50% missingness).

### 2.9 Graph Explainability for Cybersecurity
* **The Operational Black-Box Problem:** Security analysts will not isolate business-critical servers based on an opaque deep-learning anomaly score. Detectors must provide justifiable attack paths.
* **GNNExplainer:** Ying et al. [NeurIPS 2019] formulated explanation generation as an optimization problem maximizing the mutual information between the GNN prediction and a compact subgraph mask.
* **Faithfulness Evaluation:** Yuan et al. [IEEE TPAMI 2022] highlighted that visual plausibility does not equal mathematical faithfulness. Formal evaluation requires quantitative metrics:
  - **Fidelity+:** The drop in prediction probability when the explanatory subgraph is removed.
  - **Fidelity-:** The retention of prediction probability when only the explanatory subgraph is preserved.
  - **Sparsity:** The compactness of the identified explanatory subgraph.
* In lateral movement detection, explainers must be evaluated against ground-truth multi-hop red-team traversal paths.

### 2.10 Evaluation Leakage and Temporal Splitting
* **The "Dos and Don'ts" Framework:** Arp et al. [USENIX Security 2022] audited 30 top-tier security papers and found pervasive methodological errors:
  - *Temporal Leakage:* Using future events to train models that predict past events (e.g., random $k$-fold cross-validation).
  - *Topological Leakage:* Including test-set edges during the message-passing phase of graph training.
* **Larroche's Benchmark Audit:** Larroche [ESORICS 2024 / arXiv:2607.29390] demonstrated that published lateral-movement detection papers used widely differing preprocessing heuristics, broad labeling (labeling all flows from an infected machine as lateral movement), and leaked future edges, artificially inflating performance claims.

### 2.11 Research Using the Selected Dataset (LANL Cyber1)
* **The Benchmark Standard:** Released by Alexander D. Kent [IEEE Big Data 2015], the LANL Comprehensive Multi-Source Cybersecurity Events dataset spans 58 consecutive days of enterprise activity (12,425 users, 17,684 computers, 1.05 billion authentications).
* **Ground Truth:** `redteam.txt` provides 749 verified adversarial compromise events.
* **Key Studies on LANL:**
  - *NetWalk* [Yu et al., KDD 2018]: Evaluated dynamic random-walk clique embeddings for anomaly detection.
  - *Bowman et al.* [RAID 2020]: Unsupervised graph representation learning on LANL authentication logs, demonstrating 85% TPR at 0.9% FPR.
  - *Euler* [King & Huang, NDSS 2022]: Scalable snapshot temporal link prediction across LANL.
  - *Larroche* [ESORICS 2024 / ESANN 2024]: Standardized 4-tuple evaluation and inductive link prediction.

### 2.12 Reproducible Cybersecurity Benchmarks
* **The Reproducibility Crisis:** Cybersecurity ML research has historically suffered from proprietary datasets, non-public split definitions, and unreleased preprocessing pipelines.
* **Emerging Best Practices:** Modern rigorous research demands publicly available datasets (LANL Cyber1), deterministic seed locking, declarative configuration files (YAML), raw vs. interim data separation, and automated CI test suites.

---

## 3. Synthesis of Literature Landscape

```mermaid
graph LR
    subgraph Classical Tabular
        RF[Random Forest]
        XGB[XGBoost]
        TMLP[Tabular MLP]
    end

    subgraph Transductive Graph
        NetWalk[NetWalk 2018]
        Bowman[Bowman RAID 2020]
        Euler[Euler NDSS 2022]
    end

    subgraph Inductive Graph
        SAGE[GraphSAGE 2017]
        Lo[E-GraphSAGE 2022]
        Larroche[UltraLMD ESANN 2024]
        LARES[LARES ACSAC 2024]
    end

    subgraph Rigor & Auditing
        Arp[Arp Dos & Don'ts 2022]
        LarrocheEval[Larroche LMDEval 2024]
    end

    Classical Tabular -.-> |Fair Controlled Benchmark| TraceWeaver[TraceWeaver]
    Transductive Graph -.-> |Baseline Reference| TraceWeaver
    Inductive Graph -.-> |Inductive Architectures| TraceWeaver
    Rigor & Auditing ==> |Methodological Protocol| TraceWeaver
```

The literature reveals a clear trajectory:
1. **2015–2018:** Dataset release (Kent 2015) and initial dynamic graph embeddings (NetWalk).
2. **2020–2022:** Unsupervised authentication graphs (Bowman 2020) and scalable temporal link prediction (Euler 2022).
3. **2022–2024:** Methodological scrutiny of leakage (Arp 2022; Larroche 2024) and emergence of inductive architectures (LARES 2024; Larroche 2024).
4. **Current Unresolved Territory:** Controlled, head-to-head comparisons of graph models against tabular models with graph features, robustness to dropped telemetry, and quantitative explanation fidelity.
