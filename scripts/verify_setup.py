"""Verification script for TraceWeaver environment, configuration, and data pipeline."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.data.config import load_config
from src.data.loader import generate_synthetic_auth_events
from src.graphs.builder import build_host_graph
from src.evaluation.metrics import compute_all_metrics


def main():
    print("=" * 60)
    print("TraceWeaver Research Project - Environment & Setup Verification")
    print("=" * 60)

    # 1. Config Loading Verification
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default_config.yaml"
    print(f"\n[1/4] Loading default configuration: {config_path}")
    config = load_config(config_path)
    print(f"      Project: {config.project.name} v{config.project.version}")
    print(f"      Random Seed: {config.project.random_seed}")
    print(f"      Configured Device: {config.project.device}")
    print(f"      Dataset: {config.dataset.name}")

    # 2. PyTorch & Compute Verification
    print("\n[2/4] Verifying PyTorch Compute:")
    print(f"      PyTorch Version: {torch.__version__}")
    print(f"      CUDA Available:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"      GPU Device:      {torch.cuda.get_device_name(0)}")
    else:
        print("      Operating Mode:  CPU-based execution (Standard research mode)")

    # 3. Synthetic Pipeline Verification
    print("\n[3/4] Verifying Data & Graph Snapshot Pipeline (Synthetic Micro-bench):")
    records, redteam = generate_synthetic_auth_events(num_events=200, seed=config.project.random_seed)
    print(f"      Generated {len(records)} authentication events ({len(redteam)} red team events).")

    graph = build_host_graph(records)
    print(f"      Constructed Graph Snapshot:")
    print(f"        - Unique Nodes (Computers): {graph.num_nodes}")
    print(f"        - Interaction Edges:        {graph.num_edges}")
    print(f"        - Malicious Edges:          {graph.num_malicious_edges}")
    print(f"        - Edge Attribute Dim:       {graph.edge_attr.shape[1]}")

    # 4. Metrics Verification
    print("\n[4/4] Verifying Anomaly Evaluation Metrics:")
    import numpy as np
    y_true = graph.edge_labels.numpy().astype(int)
    # Generate mock probabilities with slight signal
    rng = np.random.default_rng(config.project.random_seed)
    y_score = rng.uniform(0.01, 0.2, size=len(y_true))
    # Give higher scores to true positives
    y_score[y_true == 1] += 0.5
    y_score = np.clip(y_score, 0.0, 1.0)

    metrics = compute_all_metrics(y_true, y_score, k_thresholds=[5, 10], fixed_recall_levels=[0.90])
    for metric_name, val in metrics.items():
        print(f"      - {metric_name:22s}: {val:.4f}")

    print("\n" + "=" * 60)
    print("ALL ENVIRONMENT & PIPELINE VERIFICATIONS PASSED SUCCESSFULLY.")
    print("=" * 60)


if __name__ == "__main__":
    main()
