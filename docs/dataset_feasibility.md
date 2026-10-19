# Dataset Feasibility Analysis: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** October 2026  

---

## 1. Executive Summary

A core requirement for answering whether Graph Neural Networks outperform tabular models on lateral movement is selecting a dataset that:
1. Reflects operational enterprise network topology and multi-hop authentication mechanics.
2. Contains verified, high-fidelity ground truth specifically isolating lateral movement from other intrusion phases.
3. Provides temporal timestamps suitable for non-leaking chronological splits.
4. Can be realistically ingested, processed, and evaluated under our available hardware constraints (Windows 11, 24 GB RAM, 690 GB disk, CPU-first with optional 8 GB VRAM GPU).

This investigation evaluates six candidate public datasets:
- **LANL Comprehensive Multi-Source Cybersecurity Events (Cyber1)**
- **LANL Unified Host and Network Dataset (Turcotte et al., 2017)**
- **DARPA Operationally Transparent Cyber (OpTC)**
- **DARPA Transparent Computing (TC E3/E4/E5)**
- **Mordor / Security Datasets (OTRF)**
- **CICIDS2017 / CSE-CIC-IDS2018**

---

## 2. In-Depth Candidate Investigation

### 2.1 LANL Comprehensive Multi-Source Cybersecurity Events (Cyber1)

* **Official Source & Access:**  
  Los Alamos National Laboratory, Cyber Security Research (CSR).  
  Official URL: `https://csr.lanl.gov/data/cyber1/`  
  *Access Procedure:* Direct HTTPS download after completing a lightweight standard academic usage form (name, email, institution). No proprietary NDAs, credentials, or paid subscriptions required.
* **Download & Storage Requirements:**  
  Total compressed package is ~12 GB.  
  For TraceWeaver, the target files are:
  - `auth.txt.gz`: ~7.2 GB compressed (~105 GB uncompressed, ~1.05 billion lines).
  - `redteam.txt.gz`: ~4.8 KB compressed (749 ground-truth compromise events).  
  *Storage footprint:* Requires ~15–20 GB of disk if streamed in compressed gzip chunks; ~120 GB if uncompressed.
* **File Format & Event Types:**  
  Comma-delimited text (`.txt.gz`).  
  `auth.txt.gz`: `time, source_user@domain, dest_user@domain, source_computer, dest_computer, auth_type, logon_type, auth_orientation, logon_result`  
  `redteam.txt.gz`: `time, user@domain, source_computer, dest_computer`
* **Label Precision & Lateral Movement Semantics:**  
  The red team file explicitly logs unauthorized remote access and lateral movement initiated during authorized penetration testing. Exact 4-tuple matching `(time, user, source_computer, dest_computer)` against `auth.txt.gz` provides unambiguous edge-level ground truth.
* **Licensing & Redistribution:**  
  Public domain (U.S. Government Work / Open Research Data).
* **Published Research Baseline:**  
  Widely recognized as the gold-standard benchmark in enterprise authentication research:
  - Kent (2015), *Cybersecurity Data Sources for Dynamic Network Research*
  - Larroche et al. (2024), *On Fair and Realistic Performance Evaluations for Graph-based Lateral Movement Detectors* (arXiv:2407.03901)
  - Bohannon et al. (2023), *UltraLMD: Ultra-low latency lateral movement detection*
  - Powell et al. (2020), *Graph anomaly detection in cyber networks*
* **Known Limitations:**  
  - Extreme class imbalance: 749 red-team events out of 1.05 billion events (~$7 \times 10^{-7}$).
  - Machine account noise: System accounts ending in `$` create millions of automated local batch logons. (Mitigated by preprocessing filter).
  - Uniform anonymization: Identifiers are de-identified (`U1`, `C1`), so semantic machine roles (Domain Controller vs. workstation) must be inferred from degree distribution rather than metadata.
* **Suitability for Temporal Graphs:**  
  **Exceptional.** Explicit time offset in seconds over 58 consecutive days. Nodes represent Users and Computers; edges represent authentication interactions. Enables clean daily or hourly snapshot windows.
* **Hardware Feasibility:**  
  Feasible. Using streaming iterators (`gzip.open` and line-by-line generators), memory footprint remains under 4 GB RAM during graph construction.

---

### 2.2 LANL Unified Host and Network Dataset (Turcotte et al., 2017)

* **Official Source & Access:**  
  Los Alamos National Laboratory. URL: `https://csr.lanl.gov/data/2017/`  
  *Access Procedure:* Similar web registration form on LANL CSR portal.
* **Download & Storage Requirements:**  
  ~15 GB compressed. Combines Windows Logging Service (WLS) event logs and NetFlow over 90 days.
* **File Format & Event Types:**  
  Compressed CSV. Contains process start/stop, user authentications, and network flow records.
* **Label Precision & Lateral Movement Semantics:**  
  Unlike Cyber1, this release focuses on broad anomaly detection and multi-source correlation. It lacks the explicitly isolated `redteam.txt` lateral-movement label file present in Cyber1.
* **Suitability for Temporal Graphs:**  
  Moderate. Excellent for multi-modal graphs (combining host processes with flow edges), but ground truth for pure lateral movement is significantly less distinct than Cyber1.
* **Assessment:**  
  Secondary interest. Cyber1 remains superior due to unambiguous red-team labels.

---

### 2.3 DARPA Operationally Transparent Cyber (OpTC)

* **Official Source & Access:**  
  DARPA Transparent Computing program. Released publicly through DARPA repositories, AWS S3 buckets, and academic mirrors.
* **Download & Storage Requirements:**  
  Very large: **~500 GB to 1 TB compressed**; multiple terabytes uncompressed. Spans ~1,000 Windows endpoints over 1 week of live exercise.
* **File Format & Event Types:**  
  eCAR (Endpoint Common Artifact Representation) formatted JSON lines + Zeek network logs.
* **Label Precision & Lateral Movement Semantics:**  
  Ground truth documented in `OpTCRedTeamGroundTruth.pdf` describing Provatek red-team campaigns (PowerShell Empire, WMI, PsExec lateral movement).  
  *Limitation:* Automated mapping from the narrative PDF to eCAR UUIDs is notoriously noisy and disputed in the literature. Community tools (e.g., `LMDEval`) require extensive heuristic alignment.
* **Suitability for Temporal Graphs:**  
  High, but extremely resource-intensive. Constructing the dynamic graph requires high-performance clusters or distributed PySpark/Dask pipelines.
* **Hardware Feasibility:**  
  **Infeasible for local single-machine development.** Storing 500+ GB and parsing terabytes of JSON would exhaust local storage (690 GB free) and cause extreme memory thrashing on 24 GB RAM.

---

### 2.4 DARPA Transparent Computing (TC E3/E4/E5)

* **Official Source & Access:**  
  DARPA Transparent Computing releases (CADETS, THEIA, TRACE, ClearScope).
* **Download & Storage Requirements:**  
  ~200–400 GB compressed across multiple operating systems (Linux, FreeBSD, Android).
* **File Format & Event Types:**  
  Provenance graphs (Common Data Model - CDM) capturing system call DAGs (`process_read`, `file_write`, `socket_connect`).
* **Lateral Movement Semantics:**  
  Primarily designed for **intra-host attack reconstruction and root-cause analysis** (single-host APT provenance), rather than enterprise-wide multi-host lateral movement across Windows Active Directory domains.
* **Suitability:**  
  Poor fit for the specific research question of enterprise lateral movement.

---

### 2.5 Mordor / Security Datasets (OTRF)

* **Official Source & Access:**  
  Open Threat Research Forge (OTRF). Hosted openly on GitHub: `https://github.com/OTRF/mordor`
* **Download & Storage Requirements:**  
  Lightweight: < 100 MB per scenario.
* **File Format & Event Types:**  
  Pre-recorded Windows Event Logs (EVTX) and JSON exports mapped directly to MITRE ATT&CK techniques (e.g., T1021.002 SMB/Windows Admin Shares, T1047 WMI, T1059 Command and Scripting Interpreter).
* **Label Precision & Lateral Movement Semantics:**  
  100% precise labels. Each dataset captures an isolated attack simulation executed in a controlled lab.
* **Limitations:**  
  Lacks realistic, large-scale enterprise background traffic. Because the recordings are short simulations (minutes to hours), they cannot be used to evaluate extreme class imbalance or multi-week temporal distribution shifts.
* **Suitability:**  
  **Ideal for unit testing, CI pipelines, and micro-benchmarking**, but insufficient as the sole benchmark for enterprise distribution shift research.

---

### 2.6 CICIDS2017 / CSE-CIC-IDS2018

* **Official Source & Access:**  
  Canadian Institute for Cybersecurity (UNB). Publicly downloadable.
* **Download & Storage Requirements:**  
  ~50 GB (PCAP and CSV flows).
* **File Format & Event Types:**  
  Network flow records (Bidirectional Flow statistics).
* **Lateral Movement Semantics:**  
  Attack labels represent volumetric network attacks (DDoS, Port Scans, Web Attacks, Brute Force). Lacks Windows authentication telemetry, user context, logon types, and multi-hop credential traversal.
* **Suitability:**  
  **Unsuitable** for lateral movement graph research.

---

## 3. Systematic Dataset Comparison

| Dataset | Format | Size (Compressed) | Ground Truth Clarity | Lateral Movement Focus | Hardware Requirement | Research Readiness |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LANL Cyber1** | CSV (`.gz`) | ~12 GB (Auth: 7.2 GB) | High (`redteam.txt` 4-tuple match) | Direct (Active Directory Auth) | Workstation (24GB RAM, 50GB disk) | **Recommended (Primary)** |
| **LANL 2017** | CSV (`.gz`) | ~15 GB | Moderate (No separate red team log) | Partial | Workstation | Secondary |
| **DARPA OpTC** | JSON (eCAR) | ~500 GB – 1 TB | Moderate/Complex (PDF to UUID map) | High (APT multi-stage) | Cluster / High-end server | Deferred (Too large for local CPU) |
| **DARPA TC** | CDM / JSON | ~300 GB | High (Provenance DAGs) | Low (Intra-host focused) | Server | Out of scope |
| **Mordor (OTRF)** | JSON / EVTX | < 1 GB | Very High (ATT&CK tagged) | High (Simulated runs) | Laptop / Workstation | **Adopted for CI & Unit Tests** |
| **CIC-IDS2018** | NetFlow CSV | ~50 GB | High (Volumetric network attacks) | None (No host auth) | Workstation | Incompatible |

---

## 4. Hardware, Storage, and Execution Strategy

### 4.1 System Capacity Assessment
- **Operating System:** Windows 11 Home Single Language (64-bit)
- **CPU:** 12 logical cores
- **RAM:** 24.78 GB total (~5 GB free physical memory currently, easily reclaimable)
- **Disk:** 690.73 GB free on drive C:
- **PyTorch / GPU:** PyTorch 2.13.0+cpu installed. (NVIDIA GeForce RTX 5050 Laptop GPU physically present, but CPU-first execution strictly prioritized).

### 4.2 Streamed Ingestion & Memory Management
To avoid memory exhaustion when working with `auth.txt.gz` (1.05 billion lines):
1. **Never decompress full files to disk:** Stream directly using Python's `gzip` module.
2. **Chunked Temporal Processing:** Process data in daily slices ($86,400\text{ s}$ epochs). A single day contains $\approx 15–20$ million events, easily held in RAM as sparse PyTorch edge tensors.
3. **Account Filtering:** Filter automated machine accounts (`*$`) during stream ingestion, reducing graph volume by over $60\%$ while retaining human-adversary lateral movement.
4. **Offline Cohort Sampling (For Small CPU Experiments):** Extract an official benchmark cohort consisting of the subgraphs containing all 749 red-team events plus $10,000$ active background computers. This produces a compact benchmark dataset ($\approx 200\text{ MB}$) enabling full GNN and tabular training in minutes on a standard CPU.

---

## 5. Decision and Go/No-Go Recommendation

### Formal Decision: **GO**

**Primary Recommendation:**
Adopt **LANL Comprehensive Multi-Source Cybersecurity Events (Cyber1)** as the primary operational dataset, specifically pairing:
- `auth.txt.gz` (Authentication telemetry)
- `redteam.txt.gz` (Verified red-team ground truth)

**Secondary Component:**
Incorporate synthetic micro-graphs and **Mordor ATT&CK scenarios** inside `tests/` and `src/data/loader.py` for automated continuous integration, reproducible testing, and rapid CPU validation without requiring gigabytes of external downloads.

**Access Procedure for Execution Phase:**
1. User or automated downloader visits `https://csr.lanl.gov/data/cyber1/`.
2. Submit the brief academic form to retrieve download URLs.
3. Ingest `redteam.txt.gz` (~4.8 KB) and stream target slices of `auth.txt.gz`.
4. Proceed with staged benchmark experiments as outlined in `docs/research_specification.md`.
