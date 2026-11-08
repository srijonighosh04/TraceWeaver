#!/usr/bin/env python3
"""CLI utility to inspect, compute statistics, and visualize TraceWeaver graph snapshots.

Analyzes degree distributions, connected components, temporal coverage, label imbalance,
graph density, duplicate interactions, and isolated nodes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import torch

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.graphs.snapshot import TemporalGraphSnapshot
from src.graphs.builder import HostGraphBuilder
from src.graphs.stats import compute_graph_statistics
from src.graphs.visualizer import visualize_graph_topology
from src.data.loader import generate_synthetic_auth_events
from src.data.preprocessor import DataPreprocessor


def print_formatted_graph_stats(stats: dict):
    """Print clean terminal report of graph topological statistics."""
    print("=" * 72)
    print("TraceWeaver Graph Snapshot Inspection & Topological Metrics")
    print("=" * 72)
    print(f"Snapshot Identifier:         {stats.get('window_name', 'snapshot')}")
    print(f"Temporal Window:             t = {stats['window_start']:,} s to {stats['window_end']:,} s ({stats['temporal_duration_days']} days)")
    print(f"Total Unique Nodes (Hosts):  {stats['num_nodes']:,}")
    print(f"Total Directed Edges:        {stats['num_edges']:,}")
    print(f"Graph Density:               {stats['graph_density']:.6e}")
    print(f"Isolated Nodes (Degree 0):   {stats['isolated_nodes_count']:,}")
    print(f"Duplicate / Parallel Edges:  {stats['duplicate_interactions_count']:,} ({stats.get('unique_host_pairs_count', 0):,} unique pairs)")
    print("-" * 72)
    print("DEGREE DISTRIBUTIONS:")
    print(f"  In-Degree:   min={stats['in_degree']['min']}, max={stats['in_degree']['max']}, mean={stats['in_degree']['mean']:.2f}, median={stats['in_degree']['median']:.1f}, std={stats['in_degree']['std']:.2f}")
    print(f"  Out-Degree:  min={stats['out_degree']['min']}, max={stats['out_degree']['max']}, mean={stats['out_degree']['mean']:.2f}, median={stats['out_degree']['median']:.1f}, std={stats['out_degree']['std']:.2f}")
    print("-" * 72)
    print("CONNECTED COMPONENTS:")
    print(f"  Weakly Connected Components:   {stats['connected_components']['weakly_connected']:,}")
    print(f"  Strongly Connected Components: {stats['connected_components']['strongly_connected']:,}")
    print(f"  Giant Component Size:          {stats['connected_components']['giant_component_nodes']:,} nodes ({stats['connected_components']['giant_component_fraction']:.1%})")
    print("-" * 72)
    print("LABEL DISTRIBUTION & CLASS IMBALANCE:")
    print(f"  Confirmed Lateral Movement:    {stats['label_distribution']['malicious_edges_count']:,}")
    print(f"  Benign Background Edges:       {stats['label_distribution']['benign_edges_count']:,}")
    print(f"  Empirical Positive Ratio:      {stats['label_distribution']['imbalance_ratio']:.6e}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect and Visualize TraceWeaver Graph Snapshots"
    )
    parser.add_argument(
        "--snapshot",
        type=str,
        default=None,
        help="Path to .pt graph snapshot file",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="data/processed/snapshots",
        help="Directory containing graph snapshots",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/graph_statistics.json",
        help="Path to save graph statistics JSON",
    )
    parser.add_argument(
        "--figure",
        type=str,
        default="figures/graph_topology_illustration.png",
        help="Path to save visualization plot",
    )
    parser.add_argument(
        "--synthetic-illustration",
        action="store_true",
        help="Generate and inspect a representative synthetic graph illustration",
    )

    args = parser.parse_args()

    snapshot = None
    is_synthetic = False

    if args.synthetic_illustration:
        print("[*] Generating small representative synthetic graph for inspection and visualization...")
        is_synthetic = True
        records, rt_records = generate_synthetic_auth_events(num_events=250, seed=42)

        # Convert to preprocessed events
        preprocessor = DataPreprocessor()
        # Mock load redteam
        for rt in rt_records:
            from src.data.schema import RedTeamEvent
            preprocessor.redteam_lookup[(rt.time, rt.user, rt.source_computer, rt.dest_computer)] = RedTeamEvent(
                time=rt.time, user=rt.user, source_computer=rt.source_computer, dest_computer=rt.dest_computer
            )

        processed = []
        for idx, r in enumerate(records, start=1):
            line = f"{r.time},{r.source_user},{r.dest_user},{r.source_computer},{r.dest_computer},{r.auth_type},{r.logon_type},{r.auth_orientation},{r.logon_result}"
            ev = preprocessor.process_raw_line(idx, line, "synthetic_stream")
            if ev is not None:
                processed.append(ev)

        builder = HostGraphBuilder()
        snapshot = builder.build_snapshot(processed, window_name="synthetic_representative_graph")

    else:
        # Load from specified path or first snapshot in snapshot-dir
        snap_path = None
        if args.snapshot:
            snap_path = Path(args.snapshot)
        else:
            s_dir = project_root / args.snapshot_dir
            if s_dir.exists():
                pt_files = sorted(s_dir.glob("*.pt"))
                if pt_files:
                    snap_path = pt_files[0]

        if snap_path and snap_path.exists():
            print(f"[*] Loading snapshot from: {snap_path}")
            # weights_only=False because TemporalGraphSnapshot is a custom dataclass
            snapshot = torch.load(snap_path, weights_only=False)
            is_synthetic = "synthetic" in snap_path.name.lower() or "fixture" in str(snap_path).lower()
        else:
            print("[-] No graph snapshot found on disk.")
            print("[*] Automatically creating a representative synthetic graph illustration instead...")
            is_synthetic = True
            records, rt_records = generate_synthetic_auth_events(num_events=300, seed=42)
            from src.graphs.builder import build_host_graph
            snapshot = build_host_graph(records)

    # Compute graph statistics
    stats = compute_graph_statistics(snapshot)
    print_formatted_graph_stats(stats)

    # Export statistics JSON
    json_path = project_root / args.output_json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[+] Saved structured statistics to: {json_path}")

    # Generate graph visualization
    fig_path = project_root / args.figure
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Generating topology visualization diagram: {fig_path}")
    visualize_graph_topology(
        snapshot=snapshot,
        output_path=fig_path,
        max_nodes=35,
        is_synthetic=is_synthetic,
        title="Representative Enterprise Host Interaction Multigraph",
    )
    print(f"[+] Saved visualization figure to: {fig_path}")


if __name__ == "__main__":
    main()

