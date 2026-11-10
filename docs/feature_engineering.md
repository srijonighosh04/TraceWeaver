# Feature Engineering Specification: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** November 2026  
**Status:** Approved Feature Taxonomy & Transformation Protocol  

---

## 1. Feature Engineering Philosophy & Leakage Controls

The primary research question evaluates whether graph topological modeling outperforms tabular tree ensembles. For this comparison to be scientifically defensible, **both model families must evaluate identical feature context without information leakage**:

1. **Only Supported Features:** Features are constructed strictly from attributes present in operational Windows Active Directory logs (LANL Cyber1).
2. **Prohibition of Direct Identifiers:** Entity strings (`U1234@DOM1`, `C1065`, `C2240`) are **strictly prohibited** as raw tabular predictors. Tree models that split on raw node IDs simply memorize which specific machines were attacked during the training window, artificially inflating training scores while failing completely on new hosts.
3. **No Post-Event Information:** All rolling statistics, degree counts, and interaction intervals are **strictly causal**. When computing features for an authentication event at time $t$, statistics aggregate events strictly prior to $t$ ($t' < t$).
4. **Fitting Transformers on Training Data Only:** All scalers (means $\mu_{\text{train}}$, standard deviations $\sigma_{\text{train}}$, quantiles) are fitted strictly on the training partition (Days 1–14). Validation and test sets are transformed using the fixed training parameters.
5. **Categorical Isolation:** Any categorical protocol or logon type not observed during training is mapped to a dedicated `UNKNOWN` category rather than leaking new categories into the training dictionary.

---

## 2. Complete Tabular Feature Taxonomy (25 Dimensions)

```mermaid
graph TD
    Raw[Preprocessed Authentication Event] --> Point[Point-in-Time Protocol & Diurnal Features (15 dims)]
    Raw --> Causal[Causal Behavioral & Interaction Features (6 dims)]
    Raw --> Rel[Historical User-Host Relational Features (2 dims)]
    Raw --> GraphFeat[Graph-Derived Topological Features (2 dims)]
    
    Point --> Vector[Standardized 25-Dimensional Feature Vector]
    Causal --> Vector
    Rel --> Vector
    GraphFeat --> Vector
    
    Vector --> Fit[Fit Standardizer on Train Only (Days 1-14)]
    Fit --> Transform[Transform Val & Test using Train Parameters]
```

### 2.1 Category 1: Point-in-Time Protocol & Diurnal Features (15 Dimensions)
* `auth_type_onehot` (6 dims): One-hot encoding of (`Kerberos`, `NTLM`, `Negotiate`, `MICROSOFT_AUTHENTICATION_PACKAGE_V1_0`, `Other`, `UNKNOWN`).
* `logon_type_onehot` (6 dims): One-hot encoding of (`Network`, `Interactive`, `RemoteInteractive`, `Batch`, `Service`, `UNKNOWN`).
* `orientation_onehot` (1 dim): 1.0 for `LogOn`, 0.0 for `LogOff` / other.
* `is_success` (1 dim): 1.0 if authentication succeeded, 0.0 for Failure.
* `is_cross_host` (1 dim): 1.0 if $C_{\text{src}} \ne C_{\text{dst}}$, 0.0 for local self-logon.

### 2.2 Category 2: Causal Behavioral & Interaction Features (6 Dimensions)
* `diurnal_sin` (1 dim): $\sin\left(\frac{2\pi \cdot \text{second\_of\_day}}{86400}\right)$ preserving circular time-of-day.
* `diurnal_cos` (1 dim): $\cos\left(\frac{2\pi \cdot \text{second\_of\_day}}{86400}\right)$.
* `time_delta_pair` (1 dim): $\log(1 + \Delta t)$ seconds since the previous authentication between host pair $(C_{\text{src}}, C_{\text{dst}})$.
* `is_first_contact_pair` (1 dim): 1.0 if host $C_{\text{src}}$ has never previously communicated with $C_{\text{dst}}$ in historical logs, 0.0 otherwise. (Key indicator of lateral movement exploratory hops).
* `src_historical_out_volume` (1 dim): $\log(1 + N_{\text{out}}(C_{\text{src}}))$ historical outgoing authentications from source host.
* `dst_historical_in_volume` (1 dim): $\log(1 + N_{\text{in}}(C_{\text{dst}}))$ historical incoming authentications to destination host.

### 2.3 Category 3: Historical User-Host Relational Features (2 Dimensions)
* `is_new_host_for_user` (1 dim): 1.0 if user $U$ has never previously authenticated to destination host $C_{\text{dst}}$, 0.0 otherwise. (Detects credential theft and abnormal access).
* `user_historical_host_count` (1 dim): $\log(1 + |\{C \mid U \text{ accessed } C\}|)$ count of distinct hosts accessed by this user.

### 2.4 Category 4: Graph-Derived Topological Features (2 Dimensions)
* `src_training_out_degree` (1 dim): Standardized out-degree of source computer computed from the training graph snapshot.
* `dst_training_in_degree` (1 dim): Standardized in-degree of destination computer computed from the training graph snapshot.

---

## 3. Standardization and Normalization Rules

Continuous numerical features (time deltas, volumes, degrees) are normalized via z-score standardization:

$$x_{\text{norm}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}} + 10^{-7}}$$

Where $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ are computed strictly on the training partition ($t \in [\text{Day } 1, \text{Day } 14]$).

### Metadata Persistence
Learned normalization parameters are exported to [`data/manifests/feature_metadata.json`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/data/manifests/feature_metadata.json) to guarantee that all downstream models (Random Forest, XGBoost, GCN, GAT, GraphSAGE) consume identical, reproducible input matrices.

