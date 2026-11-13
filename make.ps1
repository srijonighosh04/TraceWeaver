# TraceWeaver Task Runner for Windows PowerShell
# Usage: .\make.ps1 <target>
param (
    [string]$Target = "help"
)

$Python = "python"

switch ($Target) {
    "help" {
        Write-Host "TraceWeaver PowerShell Task Runner - Available Targets:" -ForegroundColor Cyan
        Write-Host "  .\make.ps1 verify         - Verify setup and dependencies"
        Write-Host "  .\make.ps1 test           - Run full test suite (pytest)"
        Write-Host "  .\make.ps1 audit          - Audit red team labels and trajectories"
        Write-Host "  .\make.ps1 preprocess     - Run streaming log preprocessor (pilot mode)"
        Write-Host "  .\make.ps1 splits         - Generate chronological splits"
        Write-Host "  .\make.ps1 graphs         - Build temporal graph snapshots"
        Write-Host "  .\make.ps1 baselines      - Run traditional ML baselines"
        Write-Host "  .\make.ps1 gnn            - Run Graph Neural Network baselines"
        Write-Host "  .\make.ps1 primary        - Execute primary comparison"
        Write-Host "  .\make.ps1 robustness     - Run robustness evaluation suite (Exp A-F)"
        Write-Host "  .\make.ps1 explainability - Run explainability and error analysis"
        Write-Host "  .\make.ps1 statistics     - Run statistical hypothesis testing"
        Write-Host "  .\make.ps1 ablations      - Run systematic ablation studies"
        Write-Host "  .\make.ps1 run-all        - Execute full end-to-end pipeline"
    }
    "verify" {
        & $Python scripts/verify_setup.py
        & $Python scripts/check_data.py --verify-all
    }
    "test" {
        & $Python -m pytest tests/ -v
    }
    "audit" {
        & $Python scripts/audit_labels.py
    }
    "preprocess" {
        & $Python scripts/preprocess.py --pilot
    }
    "splits" {
        & $Python scripts/generate_splits.py --pilot
    }
    "graphs" {
        & $Python scripts/build_graphs.py --pilot
    }
    "baselines" {
        & $Python scripts/run_baselines.py --pilot
    }
    "gnn" {
        & $Python scripts/run_gnn_experiments.py --pilot
    }
    "primary" {
        & $Python scripts/run_primary_comparison.py --pilot
    }
    "robustness" {
        & $Python scripts/run_robustness_experiments.py --pilot
    }
    "explainability" {
        & $Python scripts/run_explainability_study.py --pilot
    }
    "statistics" {
        & $Python scripts/run_statistical_analysis.py
    }
    "ablations" {
        & $Python scripts/run_ablation_studies.py --pilot
    }
    "run-all" {
        & $Python scripts/verify_setup.py
        & $Python -m pytest tests/
        & $Python scripts/audit_labels.py
        & $Python scripts/preprocess.py --pilot
        & $Python scripts/generate_splits.py --pilot
        & $Python scripts/build_graphs.py --pilot
        & $Python scripts/run_primary_comparison.py --pilot
        & $Python scripts/run_robustness_experiments.py --pilot
        & $Python scripts/run_explainability_study.py --pilot
        & $Python scripts/run_statistical_analysis.py
        & $Python scripts/run_ablation_studies.py --pilot
        Write-Host "==========================================================" -ForegroundColor Green
        Write-Host "TraceWeaver End-to-End Benchmark Execution Complete." -ForegroundColor Green
        Write-Host "==========================================================" -ForegroundColor Green
    }
    default {
        Write-Host "Unknown target: $Target. Run '.\make.ps1 help' for options." -ForegroundColor Red
    }
}

