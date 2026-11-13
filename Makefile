# TraceWeaver Task Runner Makefile
# Compatible with GNU Make on Linux, macOS, and Windows (via MSYS2 / WSL)

.PHONY: help install verify test audit preprocess splits graphs baselines gnn primary robustness explainability statistics ablations run-all clean

PYTHON ?= python

help:
	@echo "TraceWeaver Research Framework - Available Targets:"
	@echo "  make install        - Install dependencies in editable mode"
	@echo "  make verify         - Verify setup and dependencies"
	@echo "  make test           - Run full test suite (pytest)"
	@echo "  make audit          - Audit red team labels and attack trajectories"
	@echo "  make preprocess     - Run streaming log preprocessor (pilot mode)"
	@echo "  make splits         - Generate chronological train/val/test splits"
	@echo "  make graphs         - Build temporal graph snapshots"
	@echo "  make baselines      - Run traditional ML baselines"
	@echo "  make gnn            - Run Graph Neural Network baselines"
	@echo "  make primary        - Execute primary controlled comparison"
	@echo "  make robustness     - Run full robustness evaluation suite (Exp A-F)"
	@echo "  make explainability - Run explainability and error analysis study"
	@echo "  make statistics     - Run cluster-robust statistical hypothesis tests"
	@echo "  make ablations      - Run systematic ablation studies suite"
	@echo "  make run-all        - Execute full end-to-end benchmark pipeline"
	@echo "  make clean          - Clean temporary caches and pyc files"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

verify:
	$(PYTHON) scripts/verify_setup.py
	$(PYTHON) scripts/check_data.py --verify-all

test:
	$(PYTHON) -m pytest tests/ -v

audit:
	$(PYTHON) scripts/audit_labels.py

preprocess:
	$(PYTHON) scripts/preprocess.py --pilot

splits:
	$(PYTHON) scripts/generate_splits.py --pilot

graphs:
	$(PYTHON) scripts/build_graphs.py --pilot

baselines:
	$(PYTHON) scripts/run_baselines.py --pilot

gnn:
	$(PYTHON) scripts/run_gnn_experiments.py --pilot

primary:
	$(PYTHON) scripts/run_primary_comparison.py --pilot

robustness:
	$(PYTHON) scripts/run_robustness_experiments.py --pilot

explainability:
	$(PYTHON) scripts/run_explainability_study.py --pilot

statistics:
	$(PYTHON) scripts/run_statistical_analysis.py

ablations:
	$(PYTHON) scripts/run_ablation_studies.py --pilot

run-all: verify test audit preprocess splits graphs primary robustness explainability statistics ablations
	@echo "=========================================================="
	@echo "TraceWeaver End-to-End Benchmark Execution Complete."
	@echo "See reports/ and results/aggregated/ for full outputs."
	@echo "=========================================================="

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('.pytest_cache')]"

