# TraceWeaver Reproducibility Guide

**Document Version:** 1.0.0  
**Date:** November 2026  
**Repository:** [`TraceWeaver`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver)  
**Execution Environment Tested:** Windows 11 / Linux (Ubuntu 22.04 LTS), Python 3.10 to 3.14  

---

## 1. Overview and Reproducibility Principles

TraceWeaver is engineered to adhere to the highest standards of scientific reproducibility in computer security research [Arp et al., USENIX Security 2022; Pendlebury et al., USENIX Security 2019]. All data splits, preprocessing transformations, models, and evaluation routines use:
1. **Explicit, Deterministic Random Seeds:** Fixed across all pipelines (`seed=42`).
2. **Strict Chronological Data Partitions:** Zero future temporal leakage; transformers fitted exclusively on training data.
3. **Executable Scripting Suite:** Every empirical table, metric, and figure in the paper can be re-executed using standalone CLI scripts.
4. **Hardware Agnostic CPU-First Architecture:** Benchmarks can be verified on a standard multi-core developer workstation without requiring proprietary GPUs.

---

## 2. Environment Setup & Dependency Versions

### 2.1 Software Prerequisites
- **Python Version:** $\ge 3.10$ (Rigorously verified on Python 3.10, 3.11, 3.12, 3.14.2).
- **Package Manager:** `pip` or virtual environment manager (`venv`, `conda`).

### 2.2 Core Dependency Specifications
From [`pyproject.toml`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/pyproject.toml):

| Package | Minimum Version | Tested Version | Purpose |
| :--- | :---: | :---: | :--- |
| `torch` | $\ge 2.0.0$ | `2.8.1` / `2.3.0` | Deep learning backend & tensor math |
| `torch_geometric` | $\ge 2.4.0$ | `2.8.1` | Graph Neural Network primitives & layers |
| `scikit-learn` | $\ge 1.3.0$ | `1.6.1` | Random Forest baseline, preprocessing, metrics |
| `xgboost` | $\ge 2.0.0$ | `3.1.2` | Gradient-boosted decision tree baseline |
| `pandas` | $\ge 2.0.0$ | `2.2.3` | Matrix manipulation & result serialization |
| `numpy` | $\ge 1.24.0$ | `2.2.3` | Array operations & statistical algorithms |
| `networkx` | $\ge 3.0.0$ | `3.4.2` | Graph topological metrics & validation |
| `matplotlib` | $\ge 3.7.0$ | `3.10.1` | Scientific figure generation |
| `shap` | $\ge 0.42.0$ | `0.46.0` | TreeExplainer feature attributions |
| `pydantic` | $\ge 2.0.0$ | `2.10.6` | Configuration schema validation |
| `pytest` | $\ge 7.0.0$ | `9.0.3` | Automated unit and integration testing |

### 2.3 Installation Steps

```bash
# Clone the repository
git clone https://github.com/srijonighosh04/TraceWeaver.git
cd TraceWeaver

# Create and activate virtual environment
python -m venv .venv

# On Linux / macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Upgrade pip and install package in editable mode with development dependencies
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 2.4 Windows AppLocker Note
On Windows enterprise machines with strict Application Control policies, unsigned C-extension DLLs (such as `_xxhash.pyd`) may be blocked by default. TraceWeaver includes automatic runtime fallback mocks in [`src/__init__.py`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/src/__init__.py) and [`tests/conftest.py`](file:///c:/Users/SRIJONI%20GHOSH/OneDrive/Documents/Coding/TraceWeaver/tests/conftest.py) so that PyTorch Geometric runs seamlessly without external hash DLL dependencies.

---

## 3. Dataset Access & Provenance

### 3.1 Primary Telemetry Source
- **Benchmark Name:** Los Alamos National Laboratory (LANL) Comprehensive Multi-Source Cyber Security Event Data (Cyber1).
- **Public Repository:** https://csr.lanl.gov/data/cyber1/
- **Citation:** A. D. Kent, "Cybersecurity Data Sources: Comprehensive Multi-Source Cyber-Security Events," 2016.
- **Licensing:** Open access for academic and research purposes; public domain government data release.

### 3.2 Obtaining Raw Files
Place the following files into `data/raw/`:
1. `auth.txt.gz` (Authentication event stream, $\approx 1.05\text{ GB}$ compressed, $160\text{ GB}$ uncompressed).
2. `redteam.txt.gz` (Red team attack events ground truth, $\approx 8\text{ KB}$).

### 3.3 Synthetic Pilot Mode
If the massive $160\text{ GB}$ raw dataset is not downloaded, **every script in TraceWeaver includes a `--pilot` flag (enabled by default)**. This generates an authenticated synthetic pilot stream strictly calibrated to the LANL Cyber1 schema, diurnal distribution, and multi-hop red team attack patterns, allowing complete end-to-end verification within seconds.

---

## 4. End-to-End Pipeline Execution

All commands below are runnable from the repository root:

### Stage 1: System and Data Integrity Verification
```bash
# Verify environment dependencies, CUDA availability, and PyG imports
python scripts/verify_setup.py

# Verify archive integrity, checksums, and dataset manifests
python scripts/check_data.py --verify-all

# Audit red team ground truth labels and reconstruct lateral movement trajectories
python scripts/audit_labels.py
```

### Stage 2: Preprocessing and Partition Generation
```bash
# Stream and clean raw logs (removes machine accounts, normalizes principals, deduplicates)
python scripts/preprocess.py --pilot

# Generate strict chronological train/validation/test manifests
python scripts/generate_splits.py --pilot
```

### Stage 3: Graph Construction
```bash
# Construct temporal multigraph snapshots and export PyG graph tensors
python scripts/build_graphs.py --pilot

# Inspect graph density, diameter, and degree centralities
python scripts/inspect_graphs.py
```

### Stage 4: Model Benchmarking
```bash
# Run traditional tabular ML baselines (Dummy, Logistic Regression, Random Forest, XGBoost)
python scripts/run_baselines.py --pilot

# Run Graph Neural Network baselines (GCN, GAT, GraphSAGE)
python scripts/run_gnn_experiments.py --pilot

# Execute primary controlled comparison between Tree Ensembles and GNNs
python scripts/run_primary_comparison.py --pilot
```

### Stage 5: Robustness and Generalization Evaluation
```bash
# Execute Experiments A through F (Temporal, Unseen Hosts, Rarity, Telemetry Loss, Imbalance, Regimes)
python scripts/run_robustness_experiments.py --pilot
```

### Stage 6: Explainability and Error Analysis
```bash
# Execute SHAP analysis, counterfactual edge masking, explanation faithfulness & stability tests
python scripts/run_explainability_study.py --pilot
```

### Stage 7: Formal Statistical Hypothesis Testing & Ablations
```bash
# Run cluster-robust bootstrap, paired permutation tests, McNemar tests, and FDR correction
python scripts/run_statistical_analysis.py

# Execute the seven systematic ablation studies
python scripts/run_ablation_studies.py --pilot
```

### Stage 8: Automated Test Suite
```bash
# Execute the full pytest test suite (88 automated unit and integration tests)
python -m pytest tests/ -v
```

---

## 5. Summary of Generated Artifacts and Reports

Executing the full pipeline populates the following persistent directories:

### 5.1 Machine-Readable Results (`results/aggregated/`)
- `model_comparison.csv`: Primary benchmark metrics across Random Forest, XGBoost, GCN, GAT.
- `statistical_results.csv`: Pairwise differences, 95% cluster bootstrap CIs, permutation $p$-values, effect sizes, FDR $q$-values.
- `ablation_results.csv`: Quantitative results across the seven ablation investigations.
- `robustness_results.csv`: Performance metrics across Experiments A through F (75 configurations).
- `explainability_metrics.json`: Global feature importances, Fidelity+ / Fidelity- curves, stability correlations.
- `error_analysis_cases.json`: Detailed case breakdown of true positives, false positives, and false negatives.

### 5.2 Formal Scientific Reports (`reports/`)
- `paper.md`: Complete research paper in academic structure.
- `model_comparison.md`: Primary controlled comparison report.
- `statistical_analysis.md`: Formal hypothesis testing scorecard and observational dependence analysis.
- `ablation_analysis.md`: Systematic ablation analysis report.
- `robustness_results.md`: Longitudinal robustness and generalization report.
- `explainability_results.md`: Feature attribution, GNN diffusion, and faithfulness analysis.
- `error_analysis.md`: Comprehensive error analysis and SOC alert budget evaluation.

### 5.3 Publication Figures (`figures/`)
- `pr_curves_comparison.png`: Precision-Recall curves comparing baselines and GNNs.
- `roc_curves_comparison.png`: ROC curves comparing baselines and GNNs.
- `operational_tradeoffs_recall_fpr.png`: Operational trade-off curves for SOC alert budgets.
- `robustness_exp_a_temporal_degradation.png`: Temporal degradation under horizon drift.
- `robustness_exp_b_unseen_hosts.png`: Generalization to unobserved host infrastructure.
- `explainability_shap_summary.png`: Global SHAP feature importances.
- `explainability_faithfulness_curves.png`: Fidelity+ and Fidelity- attribution curves.
- `explainability_disagreement_subgraph.png`: Topological visualization of multi-hop attack trajectory.
- `error_distribution_breakdown.png`: Error distribution across attack categories.

---

## 6. Hardware Requirements & Resource Benchmarks

TraceWeaver was benchmarked on a standard commodity workstation (Intel Core i7 / 16 GB RAM, CPU-only):

| Pipeline Stage | Wall-Clock Time (Pilot) | Wall-Clock Time (Full Cyber1) | Peak RAM Usage | Disk Required |
| :--- | :---: | :---: | :---: | :---: |
| Data Ingestion & Preprocessing | $\approx 2\text{ s}$ | $\approx 45\text{ min}$ (streaming) | $< 250\text{ MB}$ | $\approx 1.5\text{ GB}$ (interim) |
| Feature Extraction & Splitting | $\approx 1\text{ s}$ | $\approx 15\text{ min}$ | $< 500\text{ MB}$ | $< 100\text{ MB}$ |
| Tabular Baseline Training | $\approx 1\text{ s}$ | $\approx 4\text{ min}$ | $< 200\text{ MB}$ | $< 50\text{ MB}$ |
| GNN Training (GCN, GAT, SAGE) | $\approx 10\text{ s}$ | $\approx 25\text{ min}$ | $< 400\text{ MB}$ | $< 100\text{ MB}$ |
| Robustness Suite (75 configs) | $\approx 15\text{ s}$ | $\approx 45\text{ min}$ | $< 500\text{ MB}$ | $< 100\text{ MB}$ |
| Explainability & Faithfulness | $\approx 5\text{ s}$ | $\approx 20\text{ min}$ | $< 300\text{ MB}$ | $< 50\text{ MB}$ |
| Statistical Testing Suite | $\approx 3\text{ s}$ | $\approx 3\text{ min}$ | $< 150\text{ MB}$ | $< 10\text{ MB}$ |
| Full Test Suite (`pytest`) | $\approx 11\text{ s}$ | $\approx 11\text{ s}$ | $< 250\text{ MB}$ | Negligible |

---

## 7. Known Sources of Nondeterminism and Control Strategies

1. **PyTorch Sparse Aggregation:** CUDA atomic additions for sparse matrix multiplication can introduce non-deterministic floating-point variations. In TraceWeaver, CPU operations are deterministic when using fixed random seeds (`torch.manual_seed(42)`).
2. **Multi-Threaded XGBoost:** Non-deterministic floating point sums across threads can alter tree split criteria slightly. In TraceWeaver, `random_state=42` and `n_jobs=1` are enforced during critical benchmarking runs to guarantee exact numerical reproducibility.
3. **Bootstrap Resampling:** Bootstrap confidence intervals depend on random sampling; setting `RandomState(seed)` in `paired_cluster_bootstrap_ci` ensures identical intervals across runs.

