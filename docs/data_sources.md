# Data Sources and Acquisition Specification: TraceWeaver

**Document Version:** 1.0.0  
**Project:** TraceWeaver — Graph Neural Networks for Lateral-Movement Detection  
**Author:** TraceWeaver Research Team  
**Evaluation Date:** November 2026  
**Status:** Approved Dataset Acquisition & Provenance Specification  

---

## 1. Approved Dataset Selection and Provenance

In accordance with the comparative feasibility study conducted in [`docs/dataset_feasibility.md`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/docs/dataset_feasibility.md) and the methodological policies established in [`docs/research_decisions.md`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/docs/research_decisions.md#L18-L26), **TraceWeaver adopts the Los Alamos National Laboratory Comprehensive Multi-Source Cybersecurity Events (Cyber1) dataset** as its primary operational benchmark.

> [!IMPORTANT]
> **Dataset Continuity Policy:**  
> TraceWeaver strictly prohibits switching or substituting benchmark datasets without formal written documentation in this specification, an empirical feasibility evaluation, and a version-controlled research decision update.

### 1.1 Official Source Information
* **Provider Organization:** Los Alamos National Laboratory (LANL), Advanced Research in Cyber Systems (ARCS) / Cyber Security Research (CSR) group.
* **Official Data Repository Portal:** [https://csr.lanl.gov/data/cyber1/](https://csr.lanl.gov/data/cyber1/)
* **Dataset Identifier:** LANL Comprehensive Multi-Source Cybersecurity Events (Cyber1).
* **Release Year / Version:** 2015 / Version 1.0.
* **Temporal Horizon:** 58 consecutive days of continuous enterprise operational monitoring ($t = 1$ to $t = 5,011,252$ seconds).

### 1.2 Publication and Citation Requirements
All publications, technical reports, and benchmark evaluations derived from this dataset must cite the primary peer-reviewed publication:

```bibtex
@inproceedings{kent2015cybersecurity,
  author    = {Kent, Alexander D.},
  title     = {Cybersecurity Data Sources for Dynamic Network Research},
  booktitle = {2015 IEEE International Conference on Big Data (Big Data)},
  year      = {2015},
  pages     = {37--42},
  publisher = {IEEE},
  doi       = {10.1109/BigData.2015.7363738},
  url       = {https://doi.org/10.1109/BigData.2015.7363738}
}
```

### 1.3 Licensing and Terms of Use
* **License:** Public Domain / Open Access U.S. Government Work.
* **Terms of Evaluation:** Available freely for non-commercial, academic, and scientific evaluation. LANL requires users to complete a lightweight registration form agreeing to research evaluation terms before downloading.
* **Redistribution Policy:** Raw files may not be re-hosted on public third-party repositories without authorization. TraceWeaver preserves raw files in a local, Git-ignored `data/raw/` directory.

---

## 2. Inventory of Dataset Files: Required vs. Optional

The LANL Cyber1 dataset release comprises five primary telemetry streams collected across workstations, centralized servers, and Active Directory Domain Controllers.

```mermaid
graph TD
    subgraph LANL_Cyber1["LANL Cyber1 Multi-Source Dataset"]
        Auth["auth.txt.gz (~7.2 GB) [REQUIRED]"]
        RT["redteam.txt.gz (~4.8 KB) [REQUIRED]"]
        Proc["proc.txt.gz (~1.3 GB) [OPTIONAL]"]
        Flow["flows.txt.gz (~1.2 GB) [OPTIONAL]"]
        DNS["dns.txt.gz (~0.8 GB) [OPTIONAL]"]
    end
    
    Auth --> Stream["Streaming Ingestion & Graph Builder"]
    RT --> Match["Strict 4-Tuple Label Matcher"]
    Stream --> HostGraph["Host Interaction Multigraph G(V, E)"]
    Match --> HostGraph
    
    subgraph CI_Testing["Continuous Integration & Micro-Benchmarks"]
        Synth["Synthetic Generator (src/data/loader.py)"]
        Mordor["Mordor ATT&CK Scenarios (OTRF)"]
    end
    
    Synth --> UnitTests["Automated Unit Tests (tests/)"]
```

### 2.1 File Specification Matrix

| Filename | Role in TraceWeaver | File Format | Compressed Size | Uncompressed Size | Event Count | Schema Summary |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`auth.txt.gz`** | **Required** | Gzip CSV | $\approx 7.2\text{ GB}$ | $\approx 105\text{ GB}$ | 1,051,430,459 | `time, source_user, dest_user, source_computer, dest_computer, auth_type, logon_type, auth_orientation, logon_result` |
| **`redteam.txt.gz`** | **Required** | Gzip CSV | $\approx 4.8\text{ KB}$ | $\approx 28\text{ KB}$ | 749 | `time, user, source_computer, dest_computer` |
| **`proc.txt.gz`** | Optional | Gzip CSV | $\approx 1.3\text{ GB}$ | $\approx 15\text{ GB}$ | $\approx 426,000,000$ | `time, user, computer, process_name, start_or_end` |
| **`flows.txt.gz`** | Optional | Gzip CSV | $\approx 1.2\text{ GB}$ | $\approx 13\text{ GB}$ | $\approx 129,000,000$ | `time, duration, source_computer, source_port, dest_computer, dest_port, protocol, packet_count, byte_count` |
| **`dns.txt.gz`** | Optional | Gzip CSV | $\approx 0.8\text{ GB}$ | $\approx 9\text{ GB}$ | $\approx 41,000,000$ | `time, source_computer, computer_resolved` |

### 2.2 Inclusion Rationale
1. **`auth.txt.gz` & `redteam.txt.gz` (Required Core):**
   - Essential for answering the central research question: evaluating whether Graph Neural Networks can identify multi-hop lateral movement traversing enterprise authentication protocols (Kerberos, NTLM, RDP, SMB) more effectively than tabular baselines.
   - Strict 4-tuple matching `(time, user, source_computer, dest_computer)` against `redteam.txt.gz` provides unambiguous edge-level ground truth.
2. **`proc.txt.gz`, `flows.txt.gz`, `dns.txt.gz` (Optional / Deferred):**
   - Focus is specifically on host interaction multigraphs and lateral authentication traversal. Integrating flow and process telemetry introduces multi-modal graph complexity that is orthogonal to the primary question of authentication-graph representation. These files are documented in the manifest for future extensions.

### 2.3 Secondary Data Sources for CI and Micro-Testing
To satisfy test automation and continuous integration without requiring users or automated runners to download gigabytes of raw data:
- **Synthetic Micro-Graphs:** Built-in generator in `src/data/loader.py` creating deterministically injected multi-hop attack trajectories ($C_1 \to C_2 \to C_3 \to C_4$).
- **Mordor ATT&CK Scenarios (OTRF):** Open-source JSON event logs capturing MITRE ATT&CK lateral-movement techniques (T1021.002 SMB, T1047 WMI, T1059 Scripting).

---

## 3. Hardware, Disk, and Memory Requirements

Before downloading or ingesting files, system capacity must be verified against the following budget:

### 3.1 Disk Requirements
- **Local Available Space:** Workstation maintains $\approx 690\text{ GB}$ free on drive `C:`.
- **Target Ingestion Budget:**
  - `data/raw/` (compressed core archives): $\approx 7.5\text{ GB}$.
  - `data/interim/` (development cohort & daily splits): $\approx 2.0 - 5.0\text{ GB}$.
  - `data/processed/` (PyTorch Geometric tensor snapshots): $\approx 1.0 - 3.0\text{ GB}$.
  - **Total Dedicated Storage:** $\approx 15 - 20\text{ GB}$.
- **Storage Warning:** Decompressing `auth.txt.gz` directly to an uncompressed text file produces $\approx 105\text{ GB}$ of data, creating unnecessary disk I/O bottlenecks. **TraceWeaver strictly enforces direct compressed stream processing.**

### 3.2 Memory (RAM) Requirements
- **System Memory:** 24 GB physical RAM.
- **Ingestion Memory Profile:**
  - *Uncompressed full file into memory:* Infeasible ($> 100\text{ GB}$ RAM required).
  - *Chunked Temporal Generator (`stream_auth_events`):* Memory footprint remains $< 3.5\text{ GB}$ peak by yielding line-by-line dataclass records.
  - *Daily Graph Snapshot:* Processing a 24-hour temporal slice ($\approx 18$ million events) into PyTorch edge tensors requires $\approx 1.5 - 2.5\text{ GB}$ RAM.
  - *Development Cohort:* Fits entirely in $< 1.5\text{ GB}$ RAM.

---

## 4. Acquisition and Download Workflow

### 4.1 Resumable Download Protocol
Because network interruptions during a 7.2 GB download can result in corrupted archives, all downloads should use HTTP range requests (`curl -C -` or `wget -c`).

#### Resumable Acquisition via cURL (Windows PowerShell / Linux):
```powershell
# Navigate to repository root
cd c:\Users\SRIJONI GHOSH\OneDrive\Documents\Coding\TraceWeaver

# Ensure data/raw directory exists
New-Item -ItemType Directory -Force -Path "data/raw"

# Resumable download of redteam.txt.gz
curl.exe -C - -O --output-dir "data/raw" "https://csr.lanl.gov/data/cyber1/redteam.txt.gz"

# Resumable download of auth.txt.gz
curl.exe -C - -O --output-dir "data/raw" "https://csr.lanl.gov/data/cyber1/auth.txt.gz"
```

### 4.2 Preservation Policy
- All downloaded files in `data/raw/` must remain in their original `.txt.gz` compressed format.
- Modification of original files in `data/raw/` is prohibited. All downstream transformations, filtering, and graph construction write outputs into `data/interim/` or `data/processed/`.

---

## 5. Automated Verification and Inventory Control

Dataset integrity is managed through a central machine-readable inventory manifest: [`data/manifests/dataset_manifest.json`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/data/manifests/dataset_manifest.json).

### 5.1 Verification Script (`scripts/check_data.py`)
TraceWeaver provides an automated verification tool that verifies:
1. **File Presence:** Checks that required files are located in `data/raw/`.
2. **Archive Integrity:** Tests gzip decompression streams without decompressing to disk, identifying truncated files, corrupt blocks, or bad headers (`gzip.BadGzipFile`).
3. **Format & Schema Validation:** Validates expected delimiters and column counts (9 fields for auth, 4 fields for red team).
4. **Cryptographic Checksums:** Computes streaming SHA-256 and MD5 hashes and verifies them against the manifest.
5. **Partial Download Detection:** Detects `.part` or `.download` temporary files and reports resumable offsets.

#### Verification Commands:
```bash
# Perform non-destructive integrity, schema, and checksum check
python scripts/check_data.py --check

# Compute cryptographic hashes and record them in dataset_manifest.json
python scripts/check_data.py --update-hashes

# Inspect sample lines and validate column structure
python scripts/check_data.py --inspect --sample-lines 1000
```

---

## 6. Deterministic Development Subset Specification

To balance the necessity of testing on real enterprise topology with the computational practicality of rapid iterative development on CPU, TraceWeaver specifies a **Deterministic Development Subset**.

### 6.1 Design Principles
1. **Guaranteed Label Preservation (100% Red Team Retention):**  
   All 749 ground-truth compromise events occurring across the full 58-day window are unconditionally preserved in the development cohort. No attack instances are dropped.
2. **Temporal Span Preservation:**  
   The development cohort preserves timestamps across the full 58 days, preserving diurnal operational cycles and day-night activity transitions.
3. **Machine Account Filtering:**  
   Automated service accounts ending in `$` (e.g., `C1234$@DOM1`) account for $> 60\%$ of background authentication volume. In the development cohort, these are filtered out to focus on interactive and network authentications.
4. **Deterministic Background Sampling:**  
   Background host interactions are sampled using a fixed pseudo-random seed (`random_seed = 42`), retaining the complete 2-hop neighborhood of all compromised computers plus a bounded set of background interaction hosts.
5. **Target Scale:**  
   $\approx 1.5$ million events ($\approx 250\text{ MB}$ compressed), fitting within $1.5\text{ GB}$ of RAM during GNN graph construction.

### 6.2 Generation Command:
```bash
python scripts/check_data.py --create-dev-subset --max-events 1500000 --seed 42
```
Output artifact: `data/interim/lanl_dev_cohort.txt.gz`.

### 6.3 Separation of Development Subset from Final Research Dataset
To prevent scientific invalidity or false benchmark claims:
- **Development Subset:** Used exclusively for continuous integration, code unit testing, architecture debugging, pipeline profiling, and initial hyperparameter sweeps.
- **Full Research Dataset:** Mandatory for all final benchmark evaluations, comparative metrics tables, perturbation degradation curves, and publishable findings.
- **Transparency Safeguard:** Every generated evaluation artifact and JSON log includes a mandatory field `dataset_variant: "lanl_cyber1_full" | "lanl_dev_cohort" | "synthetic"`. Results from the development subset will never be reported as if obtained on the full benchmark.

---

## 7. Security, Access Controls, and Git Hygiene

1. **Access Control Compliance:**  
   TraceWeaver respects access terms. Scripts do not scrape, bypass registration pages, or circumvent portal terms.
2. **Credential Sanitization:**  
   No API tokens, cookies, passwords, or personal credentials may be committed or printed in console logs.
3. **Version Control Exclusion:**  
   `.gitignore` is explicitly configured to prevent committing `.txt.gz`, `.csv.gz`, `.tar.gz`, `.part`, `.parquet`, or files inside `data/raw/`, `data/interim/`, or `data/processed/`. Only `.gitkeep` placeholders and files in `data/manifests/` are tracked.

