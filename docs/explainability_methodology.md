# TraceWeaver Explainability and Error-Analysis Methodology

**Document Version:** 1.0.0  
**Date:** November 2026  
**Module:** `src/explainability/`, `scripts/run_explainability_study.py`  
**Datasets:** LANL Enterprise Authentication Telemetry (Pilot & Production Stream)  
**Evaluated Paradigms:** Tree Ensembles (Random Forest, XGBoost) & Graph Neural Networks (GCN, GAT, GraphSAGE)  

---

## 1. Research Objectives & Scope

In high-stakes enterprise cybersecurity environments, machine-learning models cannot operate as opaque black boxes. A lateral-movement detection system that generates uninterpretable alerts imposes severe triaging overhead on Security Operations Center (SOC) analysts and risks alert fatigue.

This methodology establishes a rigorous, scientifically grounded framework to investigate:
1. **Security Semantic Grounding:** Do trained tabular and graph models learn meaningful security signals (e.g., unusual user-host relationships, off-peak timing, credential pivoting) or merely spurious artifacts?
2. **Relational vs. Tabular Attribution:** How do instance-level explanations differ between independent tabular feature vectors and dynamic graph neighborhood topologies?
3. **Explanation Faithfulness:** Are the generated explanations faithful to the actual decision mechanisms of the model, or are they merely visually plausible post-hoc rationalizations?
4. **Explanation Stability:** Do attributions remain consistent under controlled, non-adversarial telemetry perturbations?
5. **Systematic Error Taxonomy:** Why do specific false alarms and detection misses occur across different network environments?

---

## 2. Tabular Model Explainability

For traditional machine-learning baselines ([`RandomForestDetector`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/models/baselines/random_forest.py) and [`XGBoostDetector`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/models/baselines/xgboost_detector.py)), we implement three complementary attribution layers within [`TabularExplainer`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/explainability/tabular_explainer.py):

### 2.1 Global Feature Importance
1. **Mean Decrease in Impurity (MDI / Gini Importance):** Measures the total normalized reduction in node impurity brought by each feature across all decision trees in the Random Forest:
   $$\text{MDI}(f_j) = \frac{1}{T} \sum_{t=1}^T \sum_{n \in t: v(n)=j} \Delta i(n)$$
2. **Split Gain (XGBoost):** Measures the relative contribution of each feature to the gradient-boosted objective across all tree splits.
3. **Permutation Feature Importance:** Measures the empirical drop in test-set PR-AUC and ROC-AUC when feature $f_j$ is randomly permuted across instances, breaking its causal link with the target without re-training:
   $$\Delta \text{Metric}(f_j) = \text{Metric}(X, y) - \text{Metric}(X^{\text{perm } j}, y)$$

### 2.2 Local Instance-Level SHAP Attributions
To attribute the prediction of an individual authentication event $x \in \mathbb{R}^D$, we compute exact Shapley values via `TreeExplainer` [Lundberg et al., *Nature Machine Intelligence* 2020]:
$$f(x) = \phi_0 + \sum_{j=1}^D \phi_j(x)$$
where $\phi_0 = \mathbb{E}[f(X)]$ is the background base expectation, and $\phi_j(x)$ represents the additive contribution of feature $j$ pushing the model output toward lateral movement ($\phi_j > 0$) or toward benign behavior ($\phi_j < 0$).

---

## 3. Graph Neural Network Explainability

Explaining edge-level Graph Neural Networks ([`BaseEdgeGNN`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/models/gnn/base.py)) requires inspecting both node feature inputs and the computational graph topology. We implement [`EdgeGNNExplainer`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/explainability/gnn_explainer.py) supporting four complementary mechanisms:

```mermaid
flowchart LR
    TargetEdge["Target Edge e* = (u, v)"] --> Subgraph["2-Hop Computational Subgraph G_comp"]
    Subgraph --> EdgeAblation["Counterfactual Edge Ablation (Delta P_k)"]
    Subgraph --> ContinuousMask["GNNExplainer Soft Mask (M_E in [0,1])"]
    Subgraph --> AttentionWeights["GAT Multi-Head Attention (alpha_uv)"]
    Subgraph --> FeatGrad["Feature Gradient x Input"]
```

### 3.1 2-Hop Computational Subgraph Extraction
Because our GNN architectures employ a 2-layer message-passing receptive field, any edge prediction $e^* = (u, v)$ evaluated via `EdgeMLPDecoder(h_u, h_v, e_attr)` depends strictly on the 2-hop topological neighborhood of $u$ and $v$:
$$\mathcal{G}_{\text{comp}}(e^*) = k\text{-hop\_subgraph}(\{u, v\}, k=2, \mathcal{E})$$
We mathematically proved that evaluating the target edge over $\mathcal{G}_{\text{comp}}(e^*)$ produces the exact, bit-identical prediction as evaluating the entire multigraph ($|P_{\text{full}} - P_{\text{sub}}| = 0.0000 \times 10^0$).

### 3.2 Exact Counterfactual Edge Ablation
For every neighboring edge $e_k \in \mathcal{E}_{\text{comp}}$, we compute the exact causal impact on the target prediction if $e_k$ is withheld from message passing:
$$\Delta P_k = P(e^* \mid \mathcal{G}_{\text{comp}}) - P(e^* \mid \mathcal{G}_{\text{comp}} \setminus \{e_k\})$$
- $\Delta P_k > 0$: Presence of edge $e_k$ propagated anomalous embedding signals that increased the target's attack probability.
- $\Delta P_k < 0$: Presence of edge $e_k$ diluted anomalous signals (neighborhood smoothing), reducing the attack probability.

### 3.3 Continuous Mask Optimization (GNNExplainer Formulation)
In addition to discrete ablation, we optimize a continuous edge mask $M_E \in [0, 1]^{|\mathcal{E}_{\text{comp}}|}$ following the GNNExplainer objective [Ying et al., NeurIPS 2019]:
$$\min_{z} -\sum \Big(y^* \log \sigma(f(M_E(z))) + (1-y^*)\log(1-\sigma(f(M_E(z))))\Big) + \alpha_1 \|M_E(z)\|_1 + \alpha_2 H(M_E(z))$$
where $M_E(z) = \sigma(z)$ and $H(M) = - \sum (m \log m + (1-m)\log(1-m))$ enforces mask binarization.

### 3.4 Dynamic Attention Weight Inspection
For [`GATEdgeDetector`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/models/gnn/gat.py), we extract the learned multi-head self-attention coefficients $\alpha_{ij}^{(l)}$ from layer 1 and layer 2 to determine which neighboring hosts the model explicitly attended to during representation aggregation.

---

## 4. Explanation Faithfulness and Stability Framework

Explanations that appear visually compelling can be unfaithful to the model's internal computational mechanism. We implement formal quantitative tests within [`src/explainability/faithfulness.py`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/explainability/faithfulness.py):

### 4.1 Fidelity+ (Sufficiency / Sparsity Drop)
Measures the degradation in model confidence when the top-$k$ most important explanatory elements $S_k$ (features for tabular, edges for graph) are ablated:
$$\text{Fidelity}^+(k) = P(\hat{y} \mid \mathcal{G}) - P(\hat{y} \mid \mathcal{G} \setminus S_k)$$
A faithful explanation must exhibit high $\text{Fidelity}^+$, demonstrating that the identified elements are causal drivers of the prediction.

### 4.2 Fidelity- (Necessity / Preservation)
Measures whether retaining *only* the top-$k$ explanatory elements $S_k$ (masking all background features/edges) preserves the original prediction:
$$\text{Fidelity}^-(k) = |P(\hat{y} \mid \mathcal{G}) - P(\hat{y} \mid S_k)|$$
A faithful explanation must exhibit low $\text{Fidelity}^-$, confirming that the top-$k$ elements suffice to reconstruct the model's confidence without reliance on background noise.

### 4.3 Perturbation Stability
Evaluates attribution consistency under non-adversarial, label-preserving perturbations:
1. **Tabular Models:** Add Gaussian jitter $\epsilon \sim \mathcal{N}(0, 0.05^2)$ to continuous features and measure attribution rank correlation (Spearman $\rho$) and top-3 Jaccard similarity.
2. **Graph Models:** Inject 2 random decoy background edges away from target endpoints and measure the rank correlation (Spearman $\rho$) of neighboring edge attributions.

---

## 5. Error Taxonomy & Forensic Selection Protocol

We analyze instances across five distinct operational categories:

| Error Category | Definition | Security Question |
| :--- | :--- | :--- |
| **1. True Positives (TP)** | Actual attack correctly detected by both paradigms ($\hat{y}_{\text{tab}} = 1, \hat{y}_{\text{gnn}} = 1$). | What features and edges corroborate the attack? |
| **2. Disagreement (Tabular Only)** | Actual attack detected by tree models but missed by GNN at decision threshold ($\hat{y}_{\text{tab}} = 1, \hat{y}_{\text{gnn}} = 0$). | Why did neighborhood message passing dilute the detection signal? |
| **3. False Positives (FP)** | Benign event falsely flagged as lateral movement ($\hat{y}_{\text{model}} = 1, y = 0$). | Did spatial diffusion propagate anomaly scores to adjacent benign hosts? |
| **4. False Negatives (FN)** | Actual attack missed by the model ($\hat{y}_{\text{model}} = 0, y = 1$). | Was the hop disguised by routine credentials or off-peak noise? |
| **5. High-Confidence Benign** | Baseline routine traffic correctly identified with high certainty ($P \approx 0$). | Does the model exhibit proper negative calibration? |

---

## 6. Privacy & Entity Redaction Standards

To prevent disclosure of sensitive infrastructure information:
1. All usernames are tokenized into standard research aliases (`U<id>@DOM1`).
2. All computer and server identities are mapped to neutral identifiers (`C<id>`).
3. Timestamps are reported as relative offsets in seconds and days from experiment inception.
4. No proprietary credential formats, password hashes, or domain controller IP addresses are exposed.

