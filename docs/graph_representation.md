# Graph Representation Specification: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** November 2026  
**Status:** Approved Graph Formalism & Temporal Leakage Prevention Protocol  

---

## 1. Research Motivation and Problem Formulation

The fundamental research question of TraceWeaver is:
> **Does representing relational and topological dependencies between enterprise network entities improve the detection of lateral movement compared to treating authentication events as independent, identically distributed ($i.i.d.$) tabular records?**

In enterprise cybersecurity, lateral movement is inherently relational, sequential, and contextual [Bowman et al., 2020; King & Huang, 2022]. An authentication record $e = (t, u, c_{\text{src}}, c_{\text{dst}}, \text{protocol})$ cannot be judged anomalous solely by its point-in-time attributes (such as whether Kerberos was used at 14:00). Its malicious character emerges from:
1. **Topological position:** Traversing an unusual path between network communities (e.g., from a compromised user workstation $C_1$ to an internal file server $C_2$, then onward to a Domain Controller $C_3$).
2. **Neighborhood context:** Whether the initiating host historically authenticates to the target host.
3. **Temporal succession:** Rapid multi-hop credential hops occurring in short chronological sequence.

We do not construct arbitrary graphs merely to apply Graph Neural Networks. Every node, edge, attribute, and temporal window is grounded in the operational semantics of Windows Active Directory audit logs (LANL Cyber1).

---

## 2. Comparative Evaluation of Candidate Graph Representations

We evaluated four graph formalisms supported by operational enterprise authentication telemetry:

```mermaid
graph TD
    subgraph RepA["Representation A: Host-to-Host Multigraph (PRIMARY)"]
        CA1["Host C1"] -->|e1: User U99, Kerberos| CA2["Host C2"]
        CA2 -->|e2: User U99, NTLM| CA3["Host C3"]
        CA1 -->|e3: User U99, Kerberos| CA2
    end

    subgraph RepB["Representation B: User-to-Host Bipartite Graph"]
        UB1["User U1"] --- CB1["Host C1"]
        UB1 --- CB2["Host C2"]
        UB2["User U2"] --- CB2
    end

    subgraph RepC["Representation C: Heterogeneous User-Host Graph (ABLATION)"]
        UC1["User U99"] -->|logs_on_from| HC1["Host C1"]
        UC1 -->|targets| HC2["Host C2"]
        HC1 -->|connects_to| HC2
    end
```

### 2.1 Comparative Trade-Off Matrix

| Dimension | A. Host-to-Host Multigraph (Primary) | B. User-to-Host Bipartite | C. Heterogeneous User-Host (Ablation) | D. Continuous-Time Dynamic Graph (CTDG) |
| :--- | :--- | :--- | :--- | :--- |
| **Node Types** | Homogeneous Computers ($\mathcal{V}_C$) | Bipartite Users ($\mathcal{V}_U$) & Hosts ($\mathcal{V}_C$) | Heterogeneous Users ($\mathcal{V}_U$) & Hosts ($\mathcal{V}_C$) | Homogeneous or Heterogeneous |
| **Edge Semantics** | Directed authentication $(C_{\text{src}} \to C_{\text{dst}})$ | Undirected/Directed access $(U \leftrightarrow C)$ | Multi-relational: `logs_on_from`, `targets`, `connects_to` | Timestamped event stream |
| **Lateral Movement Alignment** | **Direct:** Multi-hop attack paths ($C_1 \to C_2 \to C_3$) form explicit graph walks. | **Indirect:** Must traverse $C_1 \to U \to C_2$; loses physical directionality of remote hops. | **High:** Explicitly captures both account sharing and host traversal. | **High:** Fine-grained event sequence. |
| **Label Alignment** | **Exact 1:1:** Edge labels map directly to individual authentication events. | **Ambiguous:** Hard to assign edge labels when an event involves two hosts and a user. | **Direct:** Labels attach to `connects_to` interaction edges. | **Direct:** Dynamic event labels. |
| **Computational Footprint** | Low/Moderate (Runs efficiently on standard CPU / PyTorch). | Moderate. | High (Requires relational GNN kernels like RGCN / HGT). | Very High (Requires specialized continuous-time decoders). |
| **Suitability for Controlled Baselines** | **Optimal:** Edge features match tabular baseline features identically. | Poor (Edge features split across bipartite relations). | Moderate. | Poor for tabular comparison. |

---

## 3. Selected Graph Representations

### 3.1 Primary Representation: Directed Edge-Attributed Host Interaction Multigraph
We designate the **Directed, Edge-Attributed Host Interaction Multigraph with Temporal Snapshots** as the primary representation for all TraceWeaver benchmark protocols.

* **Scientific Justification:**  
  1. Lateral movement is physically defined as an adversary hopping from host to host. A directed edge $(C_{\text{src}} \to C_{\text{dst}})$ directly mirrors the adversarial pivot.
  2. Every edge corresponds 1:1 to an authentication event record in `auth.txt.gz`, enabling rigorous, controlled comparison between edge-classification GNNs (GCN, GAT, GraphSAGE) and tabular classifiers (XGBoost, Random Forest) evaluated on the exact same records.
  3. Preserving multiple edges (multigraph) between identical host pairs prevents loss of frequency, burst, and temporal delta information.

### 3.2 Alternative Representation for Ablation Study: Heterogeneous User-Host Graph
We designate the **Heterogeneous User-Host Graph** as the formal alternative representation for an ablation study addressing Research Question 7 (RQ7).

* **Scientific Justification:**  
  Compressing user identities into host edge attributes avoids bipartite complexity, but may limit the model's ability to discover credential compromise (e.g., an adversary using the same compromised credential across 10 disjoint host pairs). The heterogeneous representation models user nodes explicitly, enabling empirical validation of whether explicit user nodes provide a statistically significant detection advantage.

---

## 4. Formal Representation Specification

### 4.1 Primary Representation: Dynamic Host Interaction Multigraph ($\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$)

#### 1. Node Types & Identifiers
* **Node Set $\mathcal{V}_t$:** Unique computers active up to window $t$, identified by normalized uppercase names (e.g., `C1065`, `C2240`).
* **Node Features ($\mathbf{x}_v \in \mathbb{R}^{F_v}$):**  
  To prevent temporal leakage, node features are **strictly causal**, computed using only events occurring prior to or within the designated training window:
  - `causal_in_degree`: Count of incoming authentication edges to host $v$.
  - `causal_out_degree`: Count of outgoing authentication edges from host $v$.
  - `degree_ratio`: $\frac{\text{out\_degree} + 1}{\text{in\_degree} + 1}$ (separates client workstations from centralized server hubs).
  - `cross_host_ratio`: Fraction of host interactions that are cross-host ($C_{\text{src}} \ne C_{\text{dst}}$).
  - `auth_failure_ratio`: Fraction of historical authentications on host $v$ resulting in failure.
  - `active_window_flag`: Binary indicator (1 if host was active in the current evaluation window).

#### 2. Edge Types & Directionality
* **Edge Set $\mathcal{E}_t$:** Directed edges $(u, v)$ where $u = C_{\text{src}}$ (origin computer initiating request) and $v = C_{\text{dst}}$ (target computer receiving request).
* **Self-Loops (Local Logons):** Loop edges where $C_{\text{src}} == C_{\text{dst}}$ represent local console or batch authentications. They are retained with feature `is_cross_host = 0.0`.

#### 3. Edge Features ($\mathbf{e}_{uv} \in \mathbb{R}^{F_e}$)
Every edge carries a 19-dimensional feature vector:
1. `auth_type_onehot` (6 dims): `Kerberos`, `NTLM`, `Negotiate`, `MicrosoftAuthPkg`, `Other`, `UNKNOWN`.
2. `logon_type_onehot` (7 dims): `Network`, `Interactive`, `RemoteInteractive`, `Batch`, `Service`, `Unlock`, `UNKNOWN`.
3. `orientation_onehot` (4 dims): `LogOn`, `LogOff`, `TGS`, `UNKNOWN`.
4. `is_success` (1 dim): 1.0 if logon outcome was Success, 0.0 otherwise.
5. `is_cross_host` (1 dim): 1.0 if $C_{\text{src}} \ne C_{\text{dst}}$, 0.0 for local loopback.
6. `time_of_day_normalized` (1 dim): Normalized diurnal position $\frac{\text{second\_of\_day}}{86400} \in [0, 1]$.
7. `time_delta_to_prev` (1 dim): Log-scaled time in seconds since the previous authentication between this exact host pair.

#### 4. Timestamp Semantics
* Each edge stores its integer timestamp $t_e \in [1, 5,011,252]$.
* Edges within a window are sorted chronologically.

#### 5. Ground-Truth Label Attachment
* Binary edge label $y_e \in \{0, 1\}$:
  $$y_e = \begin{cases} 1 & \text{if } (t_e, u_e, c_{\text{src}}, c_{\text{dst}}) \in \mathcal{S}_{\text{redteam}} \land c_{\text{src}} \ne c_{\text{dst}} \\ 0 & \text{otherwise} \end{cases}$$
* Label category (`confirmed_lateral_movement`, `other_malicious`, `ambiguous`, `benign`) is preserved in metadata.

#### 6. Graph-Window Definitions
* **Discrete Daily Window:** Non-overlapping windows of $\Delta t = 86,400\text{ s}$ ($\text{Day } 1, \text{Day } 2, \dots, \text{Day } 58$).
* **Cumulative Historical Window:** Snapshot at Day $K$ accumulates all historical edges from Day $1$ to Day $K-1$, evaluating on Day $K$.

#### 7. Repeated Interactions (Multigraph Policy)
* We **strictly preserve multi-edges**. If $C_1$ authenticates to $C_2$ 5 times in an hour, all 5 edges are preserved with their distinct timestamps and attributes. We reject edge aggregation because collapsing multiple edges into a single weighted edge destroys burst timing, protocol heterogeneity, and the 1:1 mapping with event-level ground truth.

#### 8. Missing-Value Handling
* Categorical missingness (`?`) is explicitly encoded as an active `UNKNOWN` category in one-hot vectors, preventing imputation bias or arbitrary feature zeroing.

---

## 5. Temporal Leakage Prevention Protocol

A foundational threat to validity in cybersecurity graph learning is **temporal leakage** [Arp et al., USENIX Security 2022]. If a graph constructed at time $t$ contains edges, nodes, or summary statistics calculated from events at $t' > t$, the model achieves artificially inflated performance that fails catastrophically in production.

```text
               HISTORICAL CONTEXT            EVALUATION WINDOW           FUTURE (PROHIBITED)
Timeline: [=============================) [----------------------] (=============================>
          0                             T_start                  T_end
Edges:    Allowed for historical priors  Evaluated for anomaly     STRICTLY EXCLUDED
Degrees:  Causal accumulation only      Causal accumulation only   STRICTLY EXCLUDED
```

### 5.1 Formal Rules Enforced by TraceWeaver

1. **Rule 1 (Window Boundary Invariance):**  
   For any evaluation window $[T_{\text{start}}, T_{\text{end}}]$, no edge with timestamp $t_e > T_{\text{end}}$ may exist in the graph tensor $\mathcal{E}$.
2. **Rule 2 (Strict Causal Node Aggregation):**  
   Node features (such as historical in-degree, out-degree, and failure rates) at timestamp $t$ must only aggregate events strictly preceding $t$ ($t' < t$).
3. **Rule 3 (Entity Masking for Inductive Splits):**  
   In inductive evaluation protocols (evaluating on unseen hosts), all edges incident to the 20% held-out test hosts are completely masked from the training graph.
4. **Rule 4 (Static Graph Assumption Transparency):**  
   If a static graph representation is used for baseline analysis, its temporal boundary $T_{\text{max}}$ must be explicitly documented. Evaluating a static graph on historical events occurring before $T_{\text{max}}$ constitutes topological leakage; therefore, static graphs in TraceWeaver are strictly restricted to **historical lookback graphs** ($t \le T_{\text{train}}$) tested inductively on forward time slices ($t > T_{\text{train}}$).

---

## 6. Limitations of the Chosen Graph Representation

While the directed host interaction multigraph fits the physical mechanics of lateral movement, it carries three inherent limitations:

1. **Edge-Level User Context Compression:**  
   Because user accounts are embedded as edge attributes rather than distinct graph nodes, structural relationships between users (e.g., two users sharing the same workstation) must be learned indirectly through edge-feature attention rather than explicit graph walks. (Addressed by the Heterogeneous ablation study).
2. **High Multigraph Edge Density:**  
   High-frequency background authentications between core infrastructure (e.g. workstations checking in with Domain Controllers) produce thousands of parallel edges, increasing memory footprint. This is mitigated by our machine-account filtering policy (`filter_machine_accounts = True`).
3. **Absence of Intra-Host Process Edges:**  
   The host graph captures network hops between computers, but does not capture intra-host process lineage (e.g., `cmd.exe` spawning `powershell.exe`). It is designed specifically for enterprise network lateral movement, not endpoint kernel provenance.

