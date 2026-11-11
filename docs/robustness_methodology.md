# Generalization and Robustness Evaluation Methodology: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Module:** `scripts/run_robustness_experiments.py`, `docs/robustness_methodology.md`  
**Status:** Approved Formal Experimental Protocol for Generalization & Stress-Testing  

---

## 1. Executive Summary & Research Motivation

Standard machine learning evaluation protocols typically report test performance on static, independent and identically distributed ($i.i.d.$) test partitions drawn from the same temporal distribution as the training data. In enterprise cybersecurity operations, however, systems operate in adversarial, non-stationary, and imperfect environments [Sommer & Paxson, 2010; Arp et al., USENIX Security 2022; Larroche, ESORICS 2024].

A lateral-movement detector must be evaluated across six critical dimensions of operational stress:
1. **Experiment A (Temporal Generalization):** Evaluating performance degradation as detection horizons move farther forward in chronological time.
2. **Experiment B (Unseen Hosts / Inductive Generalization):** Assessing whether models can legitimately predict on held-out computers never observed during training.
3. **Experiment C (Rare Attack Sensitivity):** Evaluating model behavior under extreme class rarity ($\le 0.1\%$) and quantifying the base-rate fallacy.
4. **Experiment D (Graph Information Loss & Telemetry Degradation):** Measuring model resilience to missing authentication telemetry (10% to 50% dropped edges).
5. **Experiment E (Class Imbalance Mitigation):** Comparing defensible training-time imbalance strategies without artificially rebalancing test sets.
6. **Experiment F (Distribution Shift across Activity Regimes):** Quantifying performance shifts between peak business hours and off-peak night/weekend hours.

---

## 2. Formal Specification of Robustness Experiments

```mermaid
graph TD
    subgraph Suite["TraceWeaver Robustness & Generalization Suite"]
        EA["Exp A: Temporal Generalization (Forward Horizons)"]
        EB["Exp B: Unseen Hosts (Inductive vs Transductive)"]
        EC["Exp C: Rare Attacks (Base-Rate Sensitivity)"]
        ED["Exp D: Information Loss (Telemetry Dropout)"]
        EE["Exp E: Imbalance Mitigation (Loss Weighting vs Undersampling)"]
        EF["Exp F: Distribution Shift (Business vs Off-Peak Regimes)"]
    end

    subgraph Evaluation["Unified Evaluation Protocol"]
        ZeroLeak["Zero Temporal Leakage Policy"]
        Metric["Consistent Metrics: AUPRC, P@k, FPR@95%"]
        Frozen["Validation-Selected Frozen Thresholds"]
    end

    EA & EB & EC & ED & EE & EF --> ZeroLeak
    ZeroLeak --> Metric
    Metric --> Frozen
```

---

### 2.1 Experiment A: Temporal Generalization (Forward Time Horizons)

- **Pre-Experiment Hypothesis (H_A):**  
  *Detection performance degrades monotonically ($\Delta \text{AUPRC} < 0$) as the evaluation horizon moves farther forward in chronological time relative to the training period, driven by feature drift in inter-event deltas and evolving background authentication topology.*
- **Controlled Variable:**  
  Evaluation temporal window:
  - **Horizon 1 (Near Test Horizon):** Days 22–28 ($t \in [22 \times 86400, 28 \times 86400]$).
  - **Horizon 2 (Far Test Horizon):** Days 29–35 ($t \in [29 \times 86400, 35 \times 86400]$).
- **What Remains Fixed:**  
  Training partition (Days 1–14), validation partition (Days 15–21), model architectures, hyperparameter selections, and feature transformations (fitted strictly on Days 1–14).
- **Baseline:**  
  In-distribution performance on Horizon 1 (Days 22–28).
- **Evaluation Metrics:**  
  AUPRC, AUROC, Precision, Recall, $F_1$, FPR, False Negatives, Kolmogorov-Smirnov feature shift statistics on `time_delta_pair` and `src_historical_out_volume`.
- **Methodological Limitations:**  
  Temporal shift in synthetic and benchmark environments is bounded by available log duration.

---

### 2.2 Experiment B: Unseen Hosts (Inductive Generalization)

- **Pre-Experiment Hypothesis (H_B):**  
  *Inductive architectures (GraphSAGE, GAT) and tabular models with entity-agnostic behavioral features maintain predictive capability on previously unseen computers, whereas transductive architectures (standard GCN without inductive sampling) experience sharp performance degradation due to unobserved adjacency structures.*
- **Controlled Variable:**  
  Host entity presence in training data:
  - **Seen Host Partition:** Interactions where both $C_{\text{src}}$ and $C_{\text{dst}}$ appeared in the training graph.
  - **Unseen Held-out Host Partition:** Interactions where at least one host was masked from the training graph ($20\%$ holdout using `InductiveHostSplitter`).
- **What Remains Fixed:**  
  Prediction target (binary edge classification), feature extraction rules, validation thresholding method, and test set events.
- **Models Compared:**  
  Random Forest, XGBoost, GCN, GAT, and GraphSAGE (`GraphSAGEEdgeDetector`).
- **Evaluation Metrics:**  
  Inductive AUPRC, Inductive Recall, Inductive Precision, Relative Degradation:
  $$\Delta \text{AUPRC}_{\text{ind}} = \frac{\text{AUPRC}_{\text{unseen}} - \text{AUPRC}_{\text{seen}}}{\text{AUPRC}_{\text{seen}}}$$
- **Methodological Limitations:**  
  Unseen nodes possess zero historical event volume at initialization, testing structural transfer rather than historical anomaly scoring.

---

### 2.3 Experiment C: Rare Attack Evaluation & Base-Rate Sensitivity

- **Pre-Experiment Hypothesis (H_C):**  
  *Under extreme attack rarity ($\le 0.1\%$), models with near-perfect AUROC produce elevated false-positive rates due to base-rate sensitivity; GNNs and tree models exhibit varying precision-recall cliffs as background traffic increases.*
- **Controlled Variable:**  
  Positive attack prevalence in test evaluation sets:
  $$\pi \in \{0.10\%, 0.50\%, 1.00\%, 2.00\%\}$$
  controlled via deterministic background subsampling while preserving all true attack events.
- **What Remains Fixed:**  
  Trained model weights and validation-selected decision thresholds $\tau^*$.
- **Baseline:**  
  Operational baseline prevalence ($\pi_0 = 0.85\%$).
- **Evaluation Metrics:**  
  Precision, Recall, $F_1$, AUPRC, False Positive counts, Precision@10, Precision@50, FPR@90% Recall, FPR@95% Recall.
- **Methodological Limitations:**  
  Subsampling benign background may perturb localized graph density.

---

### 2.4 Experiment D: Graph Information Loss & Telemetry Degradation

- **Pre-Experiment Hypothesis (H_D):**  
  *GNN detection performance degrades monotonically and faster than tabular models as authentication telemetry is dropped (edge dropout: 10% to 50%), because multi-hop message-passing pathways between compromised nodes are severed.*
- **Controlled Variable:**  
  Edge retention rate $p \in \{1.00, 0.90, 0.75, 0.50\}$ applied to benign background edges in evaluation graph snapshots.
- **What Remains Fixed:**  
  Node features, verified attack edges, model weights, and decision thresholds.
- **Baseline:**  
  Undropped, full-telemetry evaluation ($p = 1.00$).
- **Evaluation Metrics:**  
  $\text{AUPRC}(p)$, $\Delta \text{AUPRC}(p) = \text{AUPRC}(p) - \text{AUPRC}(1.0)$, and Degradation Slope:
  $$\beta_{\text{drop}} = \frac{\Delta \text{AUPRC}}{1.0 - p}$$
- **Methodological Limitations:**  
  Uniform random edge dropping assumes independent sensor dropouts; real sensor failures often exhibit spatial or temporal burstiness.

---

### 2.5 Experiment E: Class Imbalance Mitigation Strategies

- **Pre-Experiment Hypothesis (H_E):**  
  *Cost-sensitive loss weighting (`scale_pos_weight` / `balanced`) improves minority class recall over standard empirical risk minimization (ERM) without requiring topological resampling, which risks creating distorted synthetic graph structures.*
- **Controlled Variable:**  
  Training-time imbalance strategy:
  1. **Unweighted ERM:** Standard cross-entropy loss without class weighting ($w_{\text{pos}} = 1.0$).
  2. **Cost-Sensitive Weighting:** Inverse-frequency class weighting ($w_{\text{pos}} = \frac{N_{\text{neg}}}{N_{\text{pos}}}$).
  3. **Majority Undersampling:** Randomly subsampling benign training interactions to achieve a 1:10 attack-to-benign ratio.
  4. **Focal Loss Formulation:** Focusing parameter $\gamma = 2.0$ downweighting easy negative examples.
- **What Remains Fixed:**  
  **The test set is NEVER altered, rebalanced, or resampled** to maintain true operational prevalence.
- **Baseline:**  
  Unweighted ERM.
- **Evaluation Metrics:**  
  Precision, Recall, $F_1$, AUPRC, False Negatives, False Positives.
- **Methodological Limitations:**  
  Majority undersampling discards legitimate operational log context.

---

### 2.6 Experiment F: Distribution Shift across Operational Activity Regimes

- **Pre-Experiment Hypothesis (H_F):**  
  *Models exhibit significant detection variance between Peak Business Hours (08:00–18:00) and Off-Peak Night/Weekend Hours due to strong diurnal shifts in background authentication volume and differing baseline protocols.*
- **Controlled Variable:**  
  Operational activity regime in the test set:
  - **Business Hours:** Events occurring between 08:00 and 18:00 local time ($t_{\text{second\_of\_day}} \in [28800, 64800]$).
  - **Off-Peak Hours:** Events occurring outside business hours (nights and weekends).
- **What Remains Fixed:**  
  Trained model parameters, feature extractors, and decision thresholds.
- **Baseline:**  
  Full 24-hour aggregate test evaluation.
- **Evaluation Metrics:**  
  AUPRC, AUROC, Precision, Recall, $F_1$, FPR, event volume, attack prevalence.
- **Methodological Limitations:**  
  Diurnal partitioning assumes a standard 08:00–18:00 schedule, which may vary across international distributed organizations.

---

## 3. Threats to Validity and Scientific Guardrails

1. **Test Set Purity:**  
   Under no circumstances is the test set rebalanced, subsampled to inflate positive rates, or used to tune hyperparameter decisions.
2. **Deterministic Reproducibility:**  
   All perturbation, masking, and subsampling procedures utilize fixed random seeds ($42, 43, 44$) documented in configurations.
3. **Task Equivalence:**  
   All experiments evaluate event-level binary classification via directed interaction edges, ensuring direct mathematical comparability across tabular and graph models.
