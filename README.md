# TraceWeaver: Graph Neural Networks for Lateral-Movement Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()

**TraceWeaver** is a scientific research framework designed to rigorously benchmark **Graph Neural Networks (GNNs)** against **traditional tabular machine learning** for detecting lateral movement in enterprise computer networks.

---

## 1. Research Motivation & Core Questions

Lateral movement occurs when an adversary compromises an initial machine and traverses the internal network using legitimate credentials and administrative protocols (e.g., Kerberos, NTLM, RDP, SMB) to reach high-value targets. 

Because traditional tabular models treat authentications as independent and identically distributed ($i.i.d.$) records, they struggle to capture evolving multi-hop attack paths. While Graph Neural Networks naturally model topological relationships, existing literature often reports overly optimistic metrics due to data leakage, broad labeling heuristics, or unrepresentative class balances.

### Primary Research Question
> **Can graph-based machine learning detect lateral movement more effectively than traditional tabular machine learning, and under which evaluation conditions does any advantage persist?**

### Secondary Research Questions
1. **Model Comparison:** Do GCN and GAT models outperform Random Forest and XGBoost under identical feature availability?
2. **Rare Event Detection:** Are graph models more effective at detecting rare lateral-movement events under extreme class imbalance ($\le 10^{-4}$)?
3. **Inductive Generalization:** How well do graph models generalize to previously unseen hosts or users?
4. **Temporal Robustness:** How does model performance change when evaluated on future operational time periods?
5. **Telemetry Missingness:** How sensitive are graph models to missing nodes, edges, or incomplete event telemetry?
6. **Interpretability & Path Attribution:** Can graph explanation methods reliably reconstruct authentic attack paths without false attribution?
7. **Graph Construction:** How significantly does graph formulation (heterogeneous bipartite vs. host interaction multigraph) affect detection efficacy?

---

## 2. Testable Hypotheses

All hypotheses in TraceWeaver are **provisional hypotheses** subject to empirical falsification:

* **H1 (Representation Advantage):** Graph models improve detection performance over tabular baselines under at least some evaluation conditions.
* **H2 (Rare Event Sensitivity):** Graph models may improve recall on rare lateral-movement events, potentially at the cost of increased false positives.
* **H3 (Temporal & Inductive Shift):** Graph models trained on earlier periods behave differently on future periods or unseen entities.
* **H4 (Relational Sensitivity):** Graph-model performance degrades monotonically when relevant relational information is removed.
* **H5 (Explanation Faithfulness):** Graph explanations identify useful attack-related relationships, but their faithfulness must be evaluated through perturbation tests.

---

## 3. Repository Architecture

```text
TraceWeaver/
├── .gitignore               # Comprehensive ignores for data, checkpoints, OS files
├── pyproject.toml           # Package specification and dependencies
├── README.md                # Project documentation and guide
├── configs/                 # Declarative experiment configurations (YAML)
│   └── default_config.yaml  # Default hyperparameters and evaluation protocols
├── data/
│   ├── raw/                 # Original, immutable raw event logs (.gitkeep)
│   ├── interim/             # Intermediate parsed chunks and cohorts (.gitkeep)
│   └── processed/           # Finalized graph snapshots and feature matrices (.gitkeep)
├── docs/                    # Formal research documentation
│   ├── research_specification.md  # Experimental design, metrics, protocols
│   └── dataset_feasibility.md     # Comparative analysis of benchmark datasets
├── src/                     # Core framework source code
│   ├── __init__.py          # Package metadata
│   ├── data/                # Data streaming, schema validation, configuration
│   │   ├── config.py        # Pydantic models and YAML loader
│   │   └── loader.py        # Streaming log parser and synthetic generator
│   ├── graphs/              # Graph construction and snapshot structures
│   │   └── builder.py       # Host interaction graph builder
│   ├── models/              # Model interfaces and registries
│   │   └── base.py          # Abstract BaseDetector interface
│   ├── evaluation/          # Specialized evaluation metrics
│   │   └── metrics.py       # AUPRC, AUROC, P@k, R@k, FPR@Recall
│   ├── experiments/         # Experiment runners and artifact trackers
│   │   └── runner.py        # Lifecycle and reproducibility manager
│   └── analysis/            # Post-hoc statistical analysis and plotting
├── tests/                   # Automated unit and integration test suite
│   ├── test_config.py       # Config loading and validation tests
│   └── test_init.py         # Pipeline components and metrics tests
├── scripts/                 # Standalone execution and utility scripts
│   └── verify_setup.py      # End-to-end environment verification script
├── results/                 # Experiment metrics and artifact dumps (.gitkeep)
├── figures/                 # Exported scientific plots and diagrams (.gitkeep)
└── reports/                 # Markdown research reports and summaries (.gitkeep)
```

---

## 4. Environment & Hardware Prerequisites

TraceWeaver is engineered with a **CPU-first architecture**, guaranteeing that all data ingestion, graph construction, testing, and baseline experiments run reliably without requiring dedicated GPU hardware.

- **Operating System:** Windows 11 / Linux / macOS
- **Python:** $\ge 3.10$ (Tested and verified on Python 3.14.2)
- **RAM:** Minimum 8 GB (16–24 GB recommended for large log streaming)
- **Disk:** $\approx 20\text{ GB}$ free space for LANL benchmark cohorts
- **Compute:** Multi-core CPU supported out of the box; PyTorch CUDA acceleration supported optionally when available.

---

## 5. Quick Start & Verification

### 5.1 Installation

Clone the repository and install dependencies in editable mode:

```bash
git clone https://github.com/your-org/TraceWeaver.git
cd TraceWeaver
pip install -e .
```

### 5.2 Running the Test Suite

Execute the unit tests to verify configuration validation, data streaming, graph construction, and evaluation metrics:

```bash
python -m pytest
```

### 5.3 Verifying Environment & Pipeline

Run the standalone verification script:

```bash
python scripts/verify_setup.py
```

Expected output:
```text
============================================================
TraceWeaver Research Project - Environment & Setup Verification
============================================================
[1/4] Loading default configuration: configs/default_config.yaml
[2/4] Verifying PyTorch Compute: CPU-based execution
[3/4] Verifying Data & Graph Snapshot Pipeline: PASSED
[4/4] Verifying Anomaly Evaluation Metrics: PASSED
============================================================
ALL ENVIRONMENT & PIPELINE VERIFICATIONS PASSED SUCCESSFULLY.
============================================================
```

---

## 6. Current Status & Next Steps

* [x] **Phase 1: Environment Inspection & Feasibility**
  * Hardware and environment verified (CPU-first, 24 GB RAM, 690 GB disk).
  * Dataset feasibility analysis completed (`docs/dataset_feasibility.md`).
  * Research specification formulated (`docs/research_specification.md`).
  * Clean repository architecture initialized with strict config-driven tracking.
  * Test suite and setup verification passing.
* [ ] **Phase 2: Dataset Acquisition & Cohort Extraction**
  * Ingest LANL Cyber1 `redteam.txt.gz` and target slices of `auth.txt.gz`.
  * Extract reproducible enterprise benchmark cohort.
* [ ] **Phase 3: Tabular Baselines Implementation**
  * Implement Random Forest and XGBoost detectors with both raw and graph-centrality features.
* [ ] **Phase 4: Graph Neural Networks Implementation**
  * Implement GCN, GAT, and GraphSAGE edge-classification architectures.
* [ ] **Phase 5: Experimental Evaluation & Hypotheses Testing**
  * Execute Protocols 1–5 (temporal shift, inductive unseen nodes, perturbation, explainability).

---

## 7. Research Rules & Integrity

- **Separation of Data:** Raw data in `data/raw/` is immutable and never modified in place.
- **Leakage Prevention:** Graph construction strictly enforces chronological ordering; testing graphs do not leak future edges or inductive validation nodes into training.
- **Reproducibility:** All runs record random seeds, software versions, and configuration YAML files.
- **Metric Integrity:** We prioritize Area Under the Precision-Recall Curve (AUPRC), Precision@k, and False Positive Rate at target recall to reflect real-world SOC constraints.
