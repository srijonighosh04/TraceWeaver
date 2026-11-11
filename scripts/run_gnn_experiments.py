#!/usr/bin/env python3
"""CLI utility to execute Graph Neural Network (GNN) experiments for TraceWeaver.

Benchmarks Neighborhood Baseline, GCN, and GAT models on lateral-movement detection
using strict chronological temporal partitions, validation-based early stopping,
and comprehensive error metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessor import DataPreprocessor
from src.graphs.builder import HostGraphBuilder
from src.graphs.snapshot import TemporalGraphSnapshot
from src.models.gnn import (
    NeighborhoodBaselineDetector,
    GCNEdgeDetector,
    GATEdgeDetector,
    GNNTrainer,
    compute_class_pos_weight,
    snapshot_to_pyg_data,
)


def print_gnn_comparison_table(results_list: List[Dict[str, Any]]):
    """Print markdown and terminal comparison table of GNN models."""
    print("=" * 125)
    print(f"{'Model':<24} | {'Thresh':<6} | {'PR-AUC':<8} | {'ROC-AUC':<8} | {'Precision':<9} | {'Recall':<8} | {'F1':<8} | {'FPR':<8} | {'FN':<5} | {'Train(s)':<8} | {'Mem(MB)':<7}")
    print("-" * 125)
    for res in results_list:
        m_name = res["model_name"]
        th = res["chosen_threshold"]
        tm = res["test_metrics"]
        pr_auc = f"{tm['auprc']:.4f}" if not np.isnan(tm['auprc']) else "N/A"
        roc_auc = f"{tm['auroc']:.4f}" if not np.isnan(tm['auroc']) else "N/A"
        prec = f"{tm['precision']:.4f}"
        rec = f"{tm['recall']:.4f}"
        f1 = f"{tm['f1_score']:.4f}"
        fpr = f"{tm['false_positive_rate']:.4f}"
        fn = f"{tm['false_negatives']}"
        t_train = f"{res['training_time_seconds']:.2f}s"
        mem = f"{res.get('memory_used_mb', 0.0):.1f}MB"
        print(f"{m_name:<24} | {th:<6.3f} | {pr_auc:<8} | {roc_auc:<8} | {prec:<9} | {rec:<8} | {f1:<8} | {fpr:<8} | {fn:<5} | {t_train:<8} | {mem:<7}")
    print("=" * 125)


def generate_pilot_events(preprocessor: DataPreprocessor) -> List[Any]:
    """Generate multi-hop synthetic pilot traffic across 28 days."""
    rng = random.Random(42)
    users = [f"U{i}@DOM1" for i in range(1, 15)]
    computers = [f"C{i}" for i in range(1, 10)]
    auth_types = ["Kerberos", "NTLM", "Negotiate"]
    logon_types = ["Network", "Interactive", "Service"]
    orientations = ["LogOn", "LogOff"]
    results = ["Success", "Success", "Success", "Failure"]

    raw_events = []
    # 1. Benign background across 28 days
    for d in range(1, 29):
        base_t = (d - 1) * 86400
        for _ in range(100):
            t = base_t + rng.randint(1, 86390)
            u = rng.choice(users[:-2])
            src_c = rng.choice(computers)
            dst_c = rng.choice(computers)
            raw_events.append({
                "time": t,
                "src_u": u,
                "dst_u": u,
                "src_c": src_c,
                "dst_c": dst_c,
                "auth_type": rng.choice(auth_types),
                "logon_type": rng.choice(logon_types),
                "orientation": rng.choice(orientations),
                "result": rng.choice(results),
                "is_attack": False,
            })

    # 2. Injected multi-hop lateral movement across train, val, and test splits
    attacker = "U99@DOM1"
    attack_days = [3, 7, 11, 16, 19, 23, 26]
    hops = ["C1", "C2", "C5", "C7"]
    for ad in attack_days:
        base_t = (ad - 1) * 86400 + 3600
        for h_idx in range(len(hops) - 1):
            hop_t = base_t + h_idx * 300
            raw_events.append({
                "time": hop_t,
                "src_u": attacker,
                "dst_u": attacker,
                "src_c": hops[h_idx],
                "dst_c": hops[h_idx + 1],
                "auth_type": "Kerberos",
                "logon_type": "Network",
                "orientation": "LogOn",
                "result": "Success",
                "is_attack": True,
            })

    raw_events.sort(key=lambda x: x["time"])

    from src.data.schema import RedTeamEvent
    for ev in raw_events:
        if ev["is_attack"]:
            preprocessor.redteam_lookup[(ev["time"], ev["src_u"], ev["src_c"], ev["dst_c"])] = RedTeamEvent(
                time=ev["time"], user=ev["src_u"], source_computer=ev["src_c"], dest_computer=ev["dst_c"]
            )

    processed_events = []
    for idx, ev in enumerate(raw_events, start=1):
        line = f"{ev['time']},{ev['src_u']},{ev['dst_u']},{ev['src_c']},{ev['dst_c']},{ev['auth_type']},{ev['logon_type']},{ev['orientation']},{ev['result']}"
        p_ev = preprocessor.process_raw_line(idx, line, "pilot_stream")
        if p_ev is not None:
            processed_events.append(p_ev)

    return processed_events


def prepare_graph_splits(
    input_file: Optional[Path] = None,
    redteam_file: Optional[Path] = None,
    pilot: bool = False,
) -> Tuple[Any, Any, Any, float]:
    """Construct chronological graph snapshots and convert to PyG Data objects."""
    preprocessor = DataPreprocessor(filter_machine_accounts=True, deduplicate_events=True)

    if pilot or input_file is None or not input_file.exists():
        print("[*] Generating synthetic pilot authentication stream with injected multi-hop attacks...")
        events = generate_pilot_events(preprocessor)
    else:
        if redteam_file and redteam_file.exists():
            preprocessor.load_redteam_ground_truth(redteam_file)
        events = list(preprocessor.stream_preprocess(input_file))

    # Split into train (Days 1-14), val (Days 15-21), and test (Days 22-28)
    builder = HostGraphBuilder()

    t_train_end = 14 * 86400
    t_val_start = 14 * 86400 + 1
    t_val_end = 21 * 86400
    t_test_start = 21 * 86400 + 1
    t_test_end = 28 * 86400

    train_ev = [e for e in events if e.time_seconds <= t_train_end]
    val_ev = [e for e in events if t_val_start <= e.time_seconds <= t_val_end]
    test_ev = [e for e in events if t_test_start <= e.time_seconds <= t_test_end]

    print(f"[*] Building Graph Snapshots: Train={len(train_ev):,} events, Val={len(val_ev):,} events, Test={len(test_ev):,} events")

    # Build snapshots sequentially maintaining causal accumulators
    train_snap = builder.build_snapshot(train_ev, window_start=1, window_end=t_train_end, window_name="train_d1_d14")
    val_snap = builder.build_snapshot(val_ev, window_start=t_val_start, window_end=t_val_end, window_name="val_d15_d21")
    test_snap = builder.build_snapshot(test_ev, window_start=t_test_start, window_end=t_test_end, window_name="test_d22_d28")

    train_data = snapshot_to_pyg_data(train_snap)
    val_data = snapshot_to_pyg_data(val_snap)
    test_data = snapshot_to_pyg_data(test_snap)

    pos_weight = compute_class_pos_weight(train_data.y)
    print(f"[*] Graph Summary: Nodes={train_data.num_nodes}, Edge Attributes={train_data.edge_attr.size(1)}, Node Features={train_data.x.size(1)}")
    print(f"[*] Class Imbalance: Positives in Train={int((train_data.y > 0.5).sum())}, Pos Weight={pos_weight:.2f}")

    return train_data, val_data, test_data, pos_weight


def main():
    parser = argparse.ArgumentParser(description="Run TraceWeaver GNN Benchmarks")
    parser.add_argument("--input", type=str, default=None, help="Path to auth file")
    parser.add_argument("--redteam", type=str, default=None, help="Path to red team file")
    parser.add_argument("--pilot", action="store_true", help="Execute fast pilot benchmark")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum training epochs")
    parser.add_argument("--output-dir", type=str, default="results/gnn", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cpu", help="Computation device (cpu or cuda)")

    args = parser.parse_args()

    # Set reproducibility seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input) if args.input else None
    redteam_path = Path(args.redteam) if args.redteam else None

    train_data, val_data, test_data, pos_weight = prepare_graph_splits(
        input_file=input_path, redteam_file=redteam_path, pilot=args.pilot
    )

    in_node_dim = train_data.x.size(1)
    in_edge_dim = train_data.edge_attr.size(1)

    trainer = GNNTrainer(
        learning_rate=0.005,
        weight_decay=1e-4,
        max_epochs=args.epochs,
        patience=5,
        device=args.device,
    )

    all_results = []

    print("\n" + "=" * 75)
    print("Executing TraceWeaver Graph Neural Network Benchmark Suite")
    print("=" * 75)

    # 1. Model 1: Neighborhood Baseline
    print("\n[1/3] Training Simple Neighborhood Baseline Detector...")
    model_baseline = NeighborhoodBaselineDetector(
        in_node_dim=in_node_dim,
        in_edge_dim=in_edge_dim,
        hidden_dim=64,
        out_node_dim=32,
    )
    res_baseline = trainer.fit_and_evaluate(
        model=model_baseline,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        pos_weight=pos_weight,
        model_name="NeighborhoodBaseline",
    )
    all_results.append(res_baseline)

    # Save model checkpoint
    model_baseline.save_checkpoint(output_dir / "exp_01_neighborhood_baseline" / "model.pt")

    # 2. Model 2: Graph Convolutional Network (GCN)
    print("\n[2/3] Training Graph Convolutional Network (GCN)...")
    model_gcn = GCNEdgeDetector(
        in_node_dim=in_node_dim,
        in_edge_dim=in_edge_dim,
        hidden_dim=64,
        out_node_dim=32,
        num_layers=2,
    )
    res_gcn = trainer.fit_and_evaluate(
        model=model_gcn,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        pos_weight=pos_weight,
        model_name="GCNEdgeDetector",
    )
    all_results.append(res_gcn)

    # Save model checkpoint
    model_gcn.save_checkpoint(output_dir / "exp_02_gcn" / "model.pt")

    # 3. Model 3: Graph Attention Network (GAT)
    print("\n[3/3] Training Graph Attention Network (GAT)...")
    model_gat = GATEdgeDetector(
        in_node_dim=in_node_dim,
        in_edge_dim=in_edge_dim,
        hidden_dim=64,
        out_node_dim=32,
        num_heads=4,
    )
    res_gat = trainer.fit_and_evaluate(
        model=model_gat,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        pos_weight=pos_weight,
        model_name="GATEdgeDetector",
    )
    all_results.append(res_gat)

    # Save model checkpoint
    model_gat.save_checkpoint(output_dir / "exp_03_gat" / "model.pt")

    # Display comparison table
    print("\n" + "=" * 75)
    print("FINAL GNN BENCHMARK COMPARISON TABLE (TEST SET EVALUATION)")
    print("=" * 75)
    print_gnn_comparison_table(all_results)

    # Save summary JSON
    summary_path = output_dir / "gnn_summary_comparison.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        # Strip test_predictions array from summary JSON to keep it compact
        summary_clean = []
        for r in all_results:
            rc = dict(r)
            if "test_predictions" in rc:
                del rc["test_predictions"]
            summary_clean.append(rc)
        json.dump(summary_clean, f, indent=2)

    print(f"\n[+] Full GNN experiment checkpoints and metrics saved to: {output_dir}")
    print(f"[+] Summary comparison exported to: {summary_path}")


if __name__ == "__main__":
    main()

