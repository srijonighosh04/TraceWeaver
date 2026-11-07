# TraceWeaver Data Directory & Ingestion Architecture

This directory manages the acquisition, verification, and intermediate representation of operational cybersecurity datasets for the TraceWeaver research framework.

---

## 1. Directory Structure

```text
data/
├── README.md                  # This operational guide
├── raw/                       # Immutable, original raw data files (Git-ignored)
│   ├── .gitkeep
│   ├── auth.txt.gz            # [Required] LANL Cyber1 authentication telemetry (~7.2 GB)
│   ├── redteam.txt.gz         # [Required] LANL Cyber1 ground-truth compromise events (~4.8 KB)
│   ├── proc.txt.gz            # [Optional] Process start/stop telemetry (~1.3 GB)
│   ├── flows.txt.gz           # [Optional] NetFlow records (~1.2 GB)
│   └── dns.txt.gz             # [Optional] DNS resolution events (~0.8 GB)
├── interim/                   # Intermediate cohorts, daily slices, parsed chunks (Git-ignored)
│   ├── .gitkeep
│   └── lanl_dev_cohort.txt.gz # Deterministic development subset for fast iteration
├── processed/                 # Final PyTorch Geometric graph tensors & matrices (Git-ignored)
│   └── .gitkeep
└── manifests/                 # Cryptographic manifests & provenance tracking (Tracked in Git)
    └── dataset_manifest.json  # Schema, file sizes, hashes, and verification status
```

---

## 2. Core Operating Principles

1. **Strict Immutability:** Files stored in `data/raw/` are treated as read-only artifacts. Processing scripts, graph builders, and cohort generators must never modify, overwrite, or delete raw source archives.
2. **Never Decompress to Disk:** Full uncompressed `auth.txt` requires $\approx 105\text{ GB}$ of storage. Decompressing `auth.txt.gz` to disk is strictly prohibited in TraceWeaver. Ingestion pipelines stream directly from compressed `.txt.gz` files using Python's `gzip` module or chunked memory readers.
3. **Repository Hygiene & Privacy:**
   - Raw logs, compressed archives, temporary download chunks (`*.part`), and processed tensors are strictly excluded from version control via `.gitignore`.
   - Manifests in `data/manifests/` are version-controlled to record hashes, sizes, timestamps, and schema definitions.
   - Credentials, access tokens, and user credentials must never be committed or written to log files.
4. **Registration Integrity:** Los Alamos National Laboratory requires standard academic usage registration on their official portal. TraceWeaver scripts will never attempt to bypass this access control.

---

## 3. Dataset Provenance & Official Source

* **Dataset:** Los Alamos National Laboratory Comprehensive Multi-Source Cybersecurity Events (Cyber1)
* **Official Portal:** [https://csr.lanl.gov/data/cyber1/](https://csr.lanl.gov/data/cyber1/)
* **License:** Public Domain / Open Access U.S. Government Work (Free for academic and research evaluation).
* **Official Citation:**
  > Kent, Alexander D. "Cybersecurity Data Sources for Dynamic Network Research." *2015 IEEE International Conference on Big Data (Big Data)*, Santa Clara, CA, USA, 2015, pp. 37-42. DOI: [10.1109/BigData.2015.7363738](https://doi.org/10.1109/BigData.2015.7363738).

---

## 4. Hardware & Storage Estimates

| Telemetry Element | Required / Optional | Compressed Size | Uncompressed Size | Event Count | Memory Working Set (Streaming) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`redteam.txt.gz`** | **Required** | $\approx 4.8\text{ KB}$ | $\approx 28\text{ KB}$ | 749 | $< 5\text{ MB}$ |
| **`auth.txt.gz`** | **Required** | $\approx 7.2\text{ GB}$ | $\approx 105\text{ GB}$ | 1,051,430,459 | $\approx 2.0 - 3.5\text{ GB}$ (24-hr chunk) |
| **`proc.txt.gz`** | Optional | $\approx 1.3\text{ GB}$ | $\approx 15\text{ GB}$ | $\approx 426,000,000$ | N/A |
| **`flows.txt.gz`** | Optional | $\approx 1.2\text{ GB}$ | $\approx 13\text{ GB}$ | $\approx 129,000,000$ | N/A |
| **`dns.txt.gz`** | Optional | $\approx 0.8\text{ GB}$ | $\approx 9\text{ GB}$ | $\approx 41,000,000$ | N/A |

### Workstation Feasibility
- **Local Available Disk:** $\approx 690\text{ GB}$ (Free on `C:`). Required space for core files (`auth.txt.gz` + `redteam.txt.gz` + interim cohorts) is $\approx 15 - 20\text{ GB}$.
- **Workstation RAM:** 24 GB. Streaming processing maintains RAM usage below 4 GB at all times.

---

## 5. Acquisition Workflow

### Step 1: Register on the Official Portal
1. Navigate to the official LANL CSR portal: [https://csr.lanl.gov/data/cyber1/](https://csr.lanl.gov/data/cyber1/).
2. Fill out the brief academic registration form (Name, Organization, Email, and Research Purpose).
3. Accept the data usage agreement.
4. Retrieve the direct download URLs provided by LANL.

### Step 2: Download with Resumable Transfer
Because `auth.txt.gz` is $\approx 7.2\text{ GB}$, always use resumable downloads to tolerate intermittent network disruptions.

**Using PowerShell (Windows):**
```powershell
# Create target directory if needed
New-Item -ItemType Directory -Force -Path "data/raw"

# Resumable download example using curl.exe (standard on Windows 10/11)
curl.exe -C - -O --output-dir "data/raw" "https://csr.lanl.gov/data/cyber1/auth.txt.gz"
curl.exe -C - -O --output-dir "data/raw" "https://csr.lanl.gov/data/cyber1/redteam.txt.gz"
```

**Using Bash (Linux / macOS):**
```bash
mkdir -p data/raw
curl -C - -o data/raw/auth.txt.gz "https://csr.lanl.gov/data/cyber1/auth.txt.gz"
curl -C - -o data/raw/redteam.txt.gz "https://csr.lanl.gov/data/cyber1/redteam.txt.gz"
```

---

## 6. Verification & Inventory Workflow

Once files are downloaded into `data/raw/`, run the automated inventory and integrity check script:

```bash
# Verify inventory, file existence, archive integrity, column schemas, and checksums
python scripts/check_data.py --check
```

To record cryptographic hashes (SHA-256 and MD5) and update `data/manifests/dataset_manifest.json`:
```bash
python scripts/check_data.py --update-hashes
```

---

## 7. Deterministic Development Subset vs. Final Research Dataset

To enable rapid code iteration, local debugging, hyperparameter exploration, and continuous integration without the overhead of parsing 1.05 billion lines, TraceWeaver defines a **Deterministic Development Subset**:

* **Development Subset (`data/interim/lanl_dev_cohort.txt.gz`):**
  - **Attack Coverage:** Retains **100% of all 749 red-team events** across all 58 days.
  - **Background Sampling:** Retains active background host interactions interacting with compromised entities, while filtering service machine accounts (`*$`).
  - **Scale:** $\approx 1.5$ million events ($\approx 250\text{ MB}$ compressed), enabling full graph construction and baseline model execution in minutes on a standard CPU.
  - **Generation Command:**
    ```bash
    python scripts/check_data.py --create-dev-subset
    ```

> [!WARNING]
> **No Silent Substitution Policy:**  
> The development subset is strictly intended for local development, fast prototyping, and integration testing. All research papers, comparative benchmark tables, and thesis results must run against the **Full 58-Day Research Dataset** (`data/raw/auth.txt.gz`).
> Every experiment configuration and log file explicitly records whether it ran on `lanl_cyber1_full` or `lanl_cyber1_dev_cohort`.

