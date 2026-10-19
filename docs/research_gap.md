# Research Gap Analysis: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** October 2026  

---

## 1. Executive Summary: Is TraceWeaver Already Covered by Prior Work?

To maintain absolute scientific integrity, we must answer the fundamental question:  
**Has the proposed research already been executed in published literature?**

### The Short Answer
**Partially covered, but critical empirical gaps remain open.**

Several recent landmark studies (notably **Euler** [King & Huang, NDSS 2022], **LARES** [Bilot et al., ACSAC 2024], **LMDEval** [Larroche, ESORICS 2024], and **UltraLMD** [Larroche, ESANN 2024]) have addressed pieces of graph-based lateral movement detection on the LANL Cyber1 dataset. 

However, a systematic audit of these closest prior works reveals that **no prior study has conducted a controlled, apples-to-apples comparison between modern Graph Neural Networks and tuned tabular gradient-boosted decision trees (XGBoost/Random Forest)** under identical feature constraints, nor has any study evaluated **robustness to missing telemetry** or **explanation faithfulness on multi-hop red-team paths**.

---

## 2. Deep-Dive Comparison with Closest Prior Studies

| Study | Core Focus | Graph Models Evaluated | Tabular Baselines | Inductive Evaluation? | Missing Telemetry Evaluated? | Explanation Evaluated? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Euler**<br>*(King & Huang, NDSS 2022)* | Temporal snapshot link prediction | Euler, DynGEM, Node2Vec | Heuristic frequency counting only (No RF/XGBoost) | ❌ Transductive only (fails on new hosts) | ❌ Assumes 100% complete logs | ❌ None |
| **Bowman et al.**<br>*(RAID 2020)* | Unsupervised graph embeddings on auth logs | Random walk embeddings + Logistic link predictor | Heuristic rule-based filters only | ❌ Transductive only | ❌ None | ❌ None |
| **LARES**<br>*(Bilot et al., ACSAC 2024)* | Host-centered inductive graph reasoning | LARES, GraphSAGE | Isolation Forest only (No tuned XGBoost / RF) | ✅ Yes (Held-out subnets) | ❌ None | ❌ None |
| **UltraLMD / LMDEval**<br>*(Larroche, ESANN & ESORICS 2024)* | Inductive foundation GNN & evaluation policy audit | ULTRA, Euler, LARES | Simple MLP / Heuristic rules (No RF/XGBoost) | ✅ Yes (Zero-shot network transfer) | ❌ None | ❌ None |
| **E-GraphSAGE**<br>*(Lo et al., NOMS 2022)* | Edge-augmented GraphSAGE for IoT flow classification | E-GraphSAGE, GCN | Random Forest, XGBoost (on flat NetFlows) | ⚠️ Partial (Random split cross-val) | ❌ None | ❌ None |
| **TraceWeaver (Ours)** | **Controlled Advantage Delineation Under Adverse Regimes** | **GCN, GAT, GraphSAGE** | **Tuned Random Forest, XGBoost (Raw + Graph-Feature Augmented)** | **✅ Strict Inductive Host Split** | **✅ Progressive Edge & Node Dropout (5%–50%)** | **✅ Quantitative Faithfulness (Fidelity+, Sparsity) on Red-Team Paths** |

---

## 3. The Four Defensible Research Gaps

Through this literature audit, we isolate four distinct, feasible, and defensible research gaps:

### Gap 1: The "Tabular + Graph Feature" Controlled Baseline Deficit
* **Literature Status:** Recent graph papers (Euler, LARES, UltraLMD) claim that graph models are superior to non-graph approaches. However, their baselines are almost exclusively heuristic rules, Isolation Forests, or simple logistic regression. Concurrently, machine learning benchmarks [Grinsztajn et al., NeurIPS 2022] have proven that tuned gradient-boosted decision trees (XGBoost) routinely outperform deep neural networks on tabular datasets.
* **The Open Question:** Does a GNN outperform an XGBoost model when XGBoost is provided with *graph-derived topological features* (e.g., node in-degree, out-degree, PageRank, local clustering coefficients)? Or is end-to-end differentiable message passing strictly required to detect lateral movement?
* **TraceWeaver Contribution:** Perform the first rigorous, controlled comparison evaluating:
  1. Tabular models with raw event features.
  2. Tabular models with raw features + graph topological features.
  3. End-to-end GNNs (GCN, GAT, GraphSAGE).

### Gap 2: Fragility Under Incomplete and Dropped Telemetry
* **Literature Status:** All existing lateral-movement benchmarks assume that security logs arrive uncorrupted and complete. In operational SOCs, however, event telemetry is frequently dropped due to network buffer overflows, agent crashes, or intentional log clearing by adversaries (e.g., `wevtutil cl`).
* **The Open Question:** How steep is the performance degradation curve of GNNs vs. tabular models when 5%, 10%, 20%, or 50% of authentication edges or intermediate nodes are missing? Because GNNs rely on multi-hop message passing, does dropping an intermediate edge collapse GNN detection faster than tabular models?
* **TraceWeaver Contribution:** Execute systematic edge-dropout and node-dropout stress tests, empirically mapping the breakdown thresholds of GNN architectures under missing telemetry.

### Gap 3: Quantitative Faithfulness of Graph Explanations on Multi-Hop Attack Trajectories
* **Literature Status:** Security papers frequently claim that GNNs provide "interpretable attack paths" by visualizing subgraphs. However, explainability surveys [Yuan et al., IEEE TPAMI 2022] caution that visual plausibility does not guarantee mathematical faithfulness.
* **The Open Question:** When GNNExplainer extracts a suspicious subgraph for an alert, does that subgraph faithfully isolate the ground-truth red-team lateral movement path, or does it merely highlight high-degree background nodes (Domain Controllers)?
* **TraceWeaver Contribution:** Quantitatively benchmark GNN explanation fidelity (Fidelity+, Fidelity-, Sparsity) directly against verified red-team ground-truth paths (`redteam.txt`).

### Gap 4: True Operational Alert Burden Under Extreme Class Imbalance
* **Literature Status:** Several earlier papers report AUROC $> 0.99$. As demonstrated by Sommer & Paxson [2010] and Larroche [2024], an AUROC of 0.99 in an environment with $10^9$ benign events and 749 attacks still generates tens of thousands of false alarms per day.
* **The Open Question:** What is the exact False Positive Rate of GNNs vs. tabular models at fixed operational recall levels (e.g., $\text{FPR}@90\%\text{ Recall}$, $\text{FPR}@95\%\text{ Recall}$), and what is the precision among the top-50 alerts ($P@50$) that a human analyst can triage daily?
* **TraceWeaver Contribution:** Ditch misleading AUROC claims and evaluate all models under strict operational triage budgets ($P@k$, $R@k$, and $\text{FPR}@95\%$).

---

## 4. What Is NOT Defensible as a Novel Contribution (Acknowledged Prior Art)

To prevent ungrounded claims, TraceWeaver explicitly acknowledges what prior work has already accomplished:
1. **Introducing dynamic graphs for LANL Cyber1:** Done by Kent [2015], Yu et al. [2018], and Bowman et al. [2020]. We do not claim novelty for constructing an authentication graph on LANL.
2. **Temporal link prediction on LANL:** Done by King & Huang [Euler, NDSS 2022]. We do not claim to be the first to formulate lateral movement as dynamic link prediction.
3. **Auditing evaluation leakage on LANL:** Done extensively by Corentin Larroche [ESORICS 2024 / LMDEval]. We adopt Larroche's 4-tuple evaluation policy as a standardized protocol rather than claiming it as our original invention.
4. **Inductive zero-shot transfer:** Done by Larroche [ESANN 2024] and Bilot et al. [LARES, ACSAC 2024]. We do not claim to invent inductive lateral movement detection, but rather benchmark GraphSAGE against tabular models in an inductive setting.

---

## 5. Scope Refinement and Strategic Positioning

By recognizing prior work, TraceWeaver sharpens its focus from a generic *"Can GNNs detect lateral movement?"* into a rigorous, nuanced investigation:

> **"Under what operational conditions (extreme class imbalance, missing telemetry, unseen hosts, and explainability constraints) do Graph Neural Networks offer a measurable advantage over tree-based ensembles augmented with graph features for enterprise lateral movement detection?"**

This positioning is scientifically robust, directly answers community calls for rigorous evaluation, and establishes clear, falsifiable hypotheses.
