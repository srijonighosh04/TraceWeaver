# Data Partitioning and Leakage-Prevention Specification: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** November 2026  
**Status:** Approved Splitting Protocol & Leakage-Prevention Standards  

---

## 1. Methodological Principles and Leakage Prevention

A primary vulnerability in published cybersecurity machine learning benchmarks is **data leakage** [Arp et al., USENIX Security 2022; Larroche, ESORICS 2024]. In network intrusion detection, models evaluated via random $k$-fold cross-validation frequently achieve near-perfect metrics (e.g., AUROC $> 0.99$), yet fail completely in real Security Operations Centers (SOCs). 

Random cross-validation violates the foundational causal arrow of time:
1. **Temporal Lookahead Leakage:** A model trained on a random partition uses events from Wednesday to predict an authentication on Monday. The model learns future artifacts that would be unavailable during real-time deployment.
2. **Topological Graph Leakage:** If test authentications are present in a transductive graph during training, GNN message passing aggregates test-period edge embeddings into training node representations, leaking the structure of future attack paths.
3. **Entity Leakage:** Evaluating a model on the same entity it memorized during training conceals how the detector behaves when an adversary compromises an unfamiliar workstation.

> [!IMPORTANT]
> **TraceWeaver Data Partitioning Rule:**  
> Random cross-validation is strictly banned. All benchmark evaluations must use either **Chronological Temporal Splitting** (Protocol 1) or **Entity-Disjoint Inductive Partitioning** (Protocol 2).

---

## 2. Benchmark Splitting Protocols

```mermaid
graph TD
    subgraph Protocol1["Protocol 1: Chronological Temporal Benchmark"]
        P1_Train["Training Partition: Days 1–14 (Historical Baseline)"] --> P1_Val["Validation Partition: Days 15–21 (Hyperparameter Tuning)"]
        P1_Val --> P1_Test["Test Partition: Days 22–58 (Future Operational Evaluation)"]
    end

    subgraph Protocol2["Protocol 2: Inductive Unseen-Host Benchmark"]
        P2_All["All Computers V"] --> P2_Seen["Seen Hosts (80%): V_seen"]
        P2_All --> P2_Unseen["Held-Out Unseen Hosts (20%): V_unseen"]
        P2_Seen --> P2_Train["Training: Interactions among V_seen (Days 1–21)"]
        P2_Unseen --> P2_Test["Inductive Test: Interactions involving V_unseen (Days 22–58)"]
    end
```

### 2.1 Protocol 1: Chronological Temporal Splitting (Primary Deployment Setting)
This protocol models the authentic operational deployment setting: a security model is trained on two weeks of historical network activity, tuned on a third week, and deployed over the subsequent five weeks without retraining.

* **Training Window (Days 1–14):**  
  $t \in [1, 1,209,600\text{ s}]$. Captures baseline benign diurnal patterns and early adversarial footholds.
* **Validation Window (Days 15–21):**  
  $t \in [1,209,601, 1,814,400\text{ s}]$. Dedicated strictly to hyperparameter selection, decision threshold tuning, and early stopping.
* **Test Window (Days 22–58):**  
  $t \in [1,814,401, 5,011,252\text{ s}]$. Evaluates model robustness against temporal distribution shift over 37 future operational days.

### 2.2 Protocol 2: Entity-Disjoint Inductive Partitioning (Generalization to Unseen Hosts)
This protocol isolates the model's ability to generalize to new, previously unobserved workstations and servers.

* **Seen Hosts ($80\%$ of $\mathcal{V}$):** Deterministically selected using pseudo-random seed `seed = 42`.
* **Held-out Unseen Hosts ($20\%$ of $\mathcal{V}$):** Completely excluded from training graphs and feature scalers.
* **Evaluation Partitions:**
  - *Transductive Test Partition:* Test events $(u, v)$ where both $u, v \in \mathcal{V}_{\text{seen}}$.
  - *Inductive Test Partition:* Test events $(u, v)$ where $u \in \mathcal{V}_{\text{unseen}}$ or $v \in \mathcal{V}_{\text{unseen}}$.

---

## 3. Inductive vs. Transductive Modeling Boundaries

To prevent false scientific claims regarding unseen-entity generalization:

1. **Transductive Models (Standard Spectral GCN, Full-Adjacency GAT):**  
   - Require access to the complete adjacency matrix during training.
   - Evaluated strictly under Protocol 1 (Temporal Splitting) where node identities are known in advance.
   - **Prohibited Claim:** Transductive models must never claim generalization to unseen hosts.
2. **Inductive Models (GraphSAGE, E-GraphSAGE, Tabular Tree Ensembles):**  
   - Compute representations via localized neighborhood sampling and edge-feature aggregation rather than global matrix inversions.
   - Evaluated under both Protocol 1 and Protocol 2.
   - Evaluated on genuinely held-out subgraphs to substantiate inductive generalization claims.

---

## 4. Class-Imbalance Handling Across Partitions

Because confirmed lateral movement occurs at a base rate of $\approx 6.5 \times 10^{-7}$ in the full dataset and $\approx 4.6 \times 10^{-4}$ in the development cohort, class-imbalance handling is applied rigorously:

1. **Loss Function Reweighting (PyTorch GNNs):**  
   Positive samples are weighted in binary cross-entropy loss:
   $$\text{pos\_weight} = \frac{N_{\text{train, neg}}}{N_{\text{train, pos}}}$$
   Computed strictly from the **training partition**; validation or test label counts must never influence `pos_weight`.
2. **Balanced Sample Weights (Tabular XGBoost / Random Forest):**  
   $$\text{weight}_i = \frac{N_{\text{train}}}{2 \cdot N_{\text{train}, y_i}}$$
3. **No Synthetic Over-sampling on Graphs:**  
   Techniques such as SMOTE or random edge duplication are **strictly prohibited** on network graphs because fabricating synthetic edges alters graph connectivity, creates spurious shortest paths, and distorts degree distributions.

---

## 5. Split Manifest & Metadata Verification

Every data partition is serialized into a machine-readable manifest: [`data/manifests/split_manifest.json`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/data/manifests/split_manifest.json).

Each manifest records:
- Protocol identifier (`chronological_temporal` or `inductive_host`).
- Deterministic pseudo-random seed (`random_seed: 42`).
- Boundary timestamps and day indices.
- Exact event counts, benign counts, and malicious lateral-movement counts per partition.
- List of held-out inductive entity IDs.
- SHA-256 verification hash of the partition record IDs.

