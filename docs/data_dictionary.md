# Data Dictionary: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** November 2026  
**Status:** Approved Reference Schema & Data Dictionary  

---

## 1. Overview and Anonymization Conventions

The Los Alamos National Laboratory Comprehensive Multi-Source Cybersecurity Events (Cyber1) dataset provides unified audit logs from enterprise computers and Active Directory domains.

All entity identifiers in the dataset are consistently de-identified:
* **Users:** Anonymized as `U<integer>@<domain>` (e.g., `U1234@DOM1`). Automated computer/machine service accounts end with a `$` symbol (e.g., `C5678$@DOM1`).
* **Computers:** Anonymized as `C<integer>` (e.g., `C1065`, `C2240`).
* **Domains:** Anonymized as `DOM<integer>` (e.g., `DOM1`).
* **Missing Values:** Represented as a question mark (`?`) indicating unspecified or unavailable telemetry.

---

## 2. Primary Telemetry Schema: `auth.txt.gz`

`auth.txt.gz` is a comma-delimited text file containing $1,051,430,459$ authentication events collected across 58 consecutive days.

### 2.1 Attribute Definitions

| Index | Field Name | Data Type | Nullable | Example Values | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | `time` | Integer | No | `1`, `86400`, `1234567` | Epoch offset in seconds from the start of the collection window ($t = 1$ to $t = 5,011,252$). |
| **1** | `source_user@domain` | String | No | `U1234@DOM1`, `C554$@DOM1` | The user account initiating the authentication request. Accounts ending in `$` denote machine/service accounts. |
| **2** | `dest_user@domain` | String | No | `U1234@DOM1`, `SYSTEM@C101` | The target user identity authenticated into on the destination host. |
| **3** | `source_computer` | String | No | `C1065`, `C2240` | The origin computer hostname where the authentication request was generated. |
| **4** | `dest_computer` | String | No | `C554`, `C1065` | The target computer receiving the authentication request. |
| **5** | `auth_type` | Categorical | Yes (`?`) | `Kerberos`, `NTLM`, `Negotiate` | The cryptographic authentication protocol utilized. |
| **6** | `logon_type` | Categorical | Yes (`?`) | `Network`, `Interactive`, `Batch` | The Windows logon method indicating physical vs. remote interaction. |
| **7** | `auth_orientation` | Categorical | Yes (`?`) | `LogOn`, `LogOff`, `TGS`, `AuthMap` | The directional lifecycle phase of the authentication token. |
| **8** | `logon_result` | Categorical | Yes (`?`) | `Success`, `Failure` | The outcome of the authentication attempt. |

### 2.2 Categorical Value Dictionaries

#### `auth_type` (Authentication Protocol)
* `Kerberos`: Ticket-based authentication standard in Active Directory domains (Ticket Granting Service / Session requests).
* `NTLM`: NT LAN Manager challenge-response protocol, frequently targeted by adversaries for pass-the-hash attacks.
* `Negotiate`: Simple and Protected GSSAPI Negotiation (SPNEGO), dynamically selects Kerberos or NTLM.
* `MICROSOFT_AUTHENTICATION_PACKAGE_V1_0`: Legacy Windows authentication package.
* `?`: Protocol unrecorded or not captured by local Windows Security Log Event ID.

#### `logon_type` (Windows Logon Type)
* `Network` (Logon Type 3): Authentication over the network (e.g., accessing shared folders, RPC, SMB, WMI, or WinRM). **Primary channel for lateral movement.**
* `Interactive` (Logon Type 2): Local physical console logon at the workstation keyboard.
* `RemoteInteractive` (Logon Type 10): Terminal Services / Remote Desktop Protocol (RDP) session.
* `Batch` (Logon Type 4): Scheduled task or automated batch process execution.
* `Service` (Logon Type 5): Service startup logon by the Windows Service Control Manager.
* `Unlock` (Logon Type 7): Screen unlock by a physically present user.
* `NetworkCleartext` (Logon Type 8): Network logon sending credentials in cleartext (e.g., basic IIS authentication).
* `NewCredentials` (Logon Type 9): RunAs with `/netonly` switch; used to clone credentials for remote resources.
* `CachedInteractive` (Logon Type 11): Interactive logon using cached domain credentials when disconnected from DC.
* `?`: Logon type unrecorded or omitted in event record.

#### `auth_orientation` (Authentication Lifecycle)
* `LogOn`: Successful establishment of an authentication session.
* `LogOff`: Termination and token revocation of an existing session.
* `TGS`: Ticket Granting Service ticket request issued to the Active Directory Key Distribution Center (KDC).
* `AuthMap`: Authentication credential mapping.
* `?`: Unrecorded orientation.

#### `logon_result` (Authentication Status)
* `Success`: Credentials validated and access granted.
* `Failure`: Authentication failed (invalid credentials, account locked, expired ticket, or network access denied).
* `?`: Unrecorded outcome.

---

## 3. Ground-Truth Schema: `redteam.txt.gz`

`redteam.txt.gz` contains 749 verified ground-truth lateral-movement and compromise events executed by an authorized red-team penetration test team during the 58-day collection period.

### 3.1 Attribute Definitions

| Index | Field Name | Data Type | Nullable | Example Values | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | `time` | Integer | No | `150885`, `229777` | Epoch offset in seconds matching the timestamp in `auth.txt.gz`. |
| **1** | `user@domain` | String | No | `U748@DOM1` | The compromised user account utilized by the adversary during the traversal. |
| **2** | `source_computer` | String | No | `C17693`, `C2240` | The origin computer compromised and used as a pivot point. |
| **3** | `dest_computer` | String | No | `C2240`, `C398` | The targeted destination computer accessed via lateral movement. |

### 3.2 Label Alignment Protocol
To prevent label contamination and overly optimistic metric inflation identified by Larroche [ESORICS 2024], TraceWeaver enforces a **strict 4-tuple alignment rule**:

$$\text{is\_lateral\_movement}(e) = \begin{cases} 1 & \text{if } (e.\text{time}, e.\text{src\_user}, e.\text{src\_comp}, e.\text{dst\_comp}) \in \mathcal{S}_{\text{redteam}} \\ 0 & \text{otherwise} \end{cases}$$

Heuristic label broadening (e.g., labeling all traffic from a compromised host as malicious) is explicitly rejected.

---

## 4. Ancillary Telemetry Schemas (Optional)

### 4.1 Process Telemetry (`proc.txt.gz`)
Contains $426,000,000$ process execution events.

| Index | Field Name | Data Type | Example Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `time` | Integer | `1234` | Timestamp offset in seconds. |
| **1** | `user@domain` | String | `U1234@DOM1` | User account context in which the process ran. |
| **2** | `computer` | String | `C1065` | Computer where process execution occurred. |
| **3** | `process_name` | String | `P102`, `cmd.exe` | Anonymized or native process identifier. |
| **4** | `start_or_end` | Categorical | `Start`, `End` | Process lifecycle event. |

### 4.2 Network Flow Telemetry (`flows.txt.gz`)
Contains $129,000,000$ IP-to-IP NetFlow connection summaries.

| Index | Field Name | Data Type | Example Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `time` | Integer | `3500` | Start time of flow in seconds. |
| **1** | `duration` | Integer | `10` | Duration of flow in seconds. |
| **2** | `source_computer` | String | `C1065` | Origin computer identifier. |
| **3** | `source_port` | String | `Port445`, `N12` | Source transport port. |
| **4** | `dest_computer` | String | `C554` | Destination computer identifier. |
| **5** | `dest_port` | String | `Port88`, `Port389` | Destination transport port (e.g. Kerberos 88, LDAP 389). |
| **6** | `protocol` | Categorical | `TCP`, `UDP` | IP transport protocol. |
| **7** | `packet_count` | Integer | `15` | Total packets transmitted. |
| **8** | `byte_count` | Integer | `2400` | Total bytes transmitted. |

### 4.3 DNS Telemetry (`dns.txt.gz`)
Contains $41,000,000$ internal domain name lookup queries.

| Index | Field Name | Data Type | Example Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `time` | Integer | `450` | Timestamp offset in seconds. |
| **1** | `source_computer` | String | `C1065` | Origin client issuing DNS lookup. |
| **2** | `computer_resolved` | String | `C554` | Hostname resolved by internal DNS server. |

---

## 5. Derived Graph Representation Schema

TraceWeaver transforms raw event streams into dynamic graph snapshots $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$ representing enterprise authentication topology.

```text
Node Set V: Unique Computers {C_i}
Edge Set E: Directed Multi-Edges (C_src -> C_dst) with attributes
Edge Label y in {0, 1}: Binary Ground Truth Indicator
```

### 5.1 Node Attributes ($\mathbf{x}_v \in \mathbb{R}^{d_v}$)
* `in_degree`: Number of distinct incoming authentication edges within current temporal window.
* `out_degree`: Number of distinct outgoing authentication edges within current temporal window.
* `pagerank`: Structural centrality score capturing whether a node is a high-degree domain authority.
* `hub_score` / `auth_score`: HITS algorithm metrics distinguishing clients from service hubs.

### 5.2 Edge Feature Vector ($\mathbf{e}_{uv} \in \mathbb{R}^{d_e}$)
* `auth_type_onehot`: Vector representing (`Kerberos`, `NTLM`, `Negotiate`, `Other`).
* `logon_type_onehot`: Vector representing (`Network`, `Interactive`, `Batch`, `Service`, `Other`).
* `orientation_onehot`: Vector representing (`LogOn`, `LogOff`, `TGS`, `AuthMap`).
* `logon_result_binary`: $1$ if `Success`, $0$ if `Failure`.
* `time_delta`: Time in seconds since the previous authentication between host $u$ and host $v$.
* `is_cross_host`: Binary flag ($1$ if $C_{\text{src}} \ne C_{\text{dst}}$, $0$ for local loopback authentications).

---

## 6. Deterministic Development Cohort Schema

The development cohort (`data/interim/lanl_dev_cohort.txt.gz`) maintains identical column ordering to `auth.txt.gz` (9 comma-delimited columns).

* **Header:** None (matches raw format).
* **Guaranteed Content:** All 749 red-team rows plus deterministically sampled background rows.
* **Metadata Tagging:** Manifest records sha256, event counts, and random seed.

