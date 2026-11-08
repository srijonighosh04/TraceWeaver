#!/usr/bin/env python3
"""CLI utility to construct temporal graph snapshots for TraceWeaver.

Builds directed, edge-attributed host multigraphs and heterogeneous user-host graphs
across temporal windows with strict Zero Temporal Leakage enforcement.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import torch

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessor import DataPreprocessor
from src.graphs.builder import HostGraphBuilder, HeteroGraphBuilder
from src.graphs.stats import compute_graph_statistics
from src.data.loader import generate_synthetic_auth_events


def main():
    parser = argparse.ArgumentParser(
        description="Construct Temporal Graph Snapshots from Authentication Telemetry"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to authentication log file (e.g. data/interim/lanl_dev_cohort.txt.gz)",
    )
    parser.add_argument(
        "--redteam",
        type=str,
        default=None,
        help="Path to redteam.txt.gz ground-truth file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/snapshots",
        help="Directory to save torch graph snapshot artifacts",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=86400,
        help="Temporal window size in seconds (default: 86400s / 1 day)",
    )
    parser.add_argument(
        "--max-snapshots",
        type=int,
        default=5,
        help="Maximum number of daily snapshots to construct",
    )
    parser.add_argument(
        "--mode",
        choices=["host_multigraph", "hetero"],
        default="host_multigraph",
        help="Graph representation to construct (primary host_multigraph vs hetero ablation)",
    )
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Build snapshots from a generated synthetic test fixture",
    )

    args = parser.parse_args()

    input_path = None
    redteam_path = None
    is_synthetic = False

    if args.synthetic_fixture:
        print("[*] Generating synthetic test fixture (clearly marked as TEST_FIXTURE)...")
        is_synthetic = True
        test_dir = project_root / "data" / "interim"
        test_dir.mkdir(parents=True, exist_ok=True)
        input_path = test_dir / "graph_fixture_auth.txt.gz"
        redteam_path = test_dir / "graph_fixture_redteam.txt.gz"

        import gzip
        records, rt_records = generate_synthetic_auth_events(num_events=2000, seed=42)
        with gzip.open(redteam_path, "wt", encoding="utf-8") as f:
            for rt in rt_records:
                f.write(f"{rt.time},{rt.user},{rt.source_computer},{rt.dest_computer}\n")
        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            for r in records:
                f.write(
                    f"{r.time},{r.source_user},{r.dest_user},{r.source_computer},{r.dest_computer},"
                    f"{r.auth_type},{r.logon_type},{r.auth_orientation},{r.logon_result}\n"
                )
    else:
        if args.input:
            input_path = Path(args.input)
        else:
            candidates = [
                project_root / "data" / "raw" / "auth.txt.gz",
                project_root / "data" / "interim" / "lanl_dev_cohort.txt.gz",
                project_root / "data" / "interim" / "test_fixture_auth.txt.gz",
            ]
            for c in candidates:
                if c.exists():
                    input_path = c
                    break

        if args.redteam:
            redteam_path = Path(args.redteam)
        else:
            rt_candidates = [
                project_root / "data" / "raw" / "redteam.txt.gz",
                project_root / "data" / "interim" / "test_fixture_redteam.txt.gz",
            ]
            for rtc in rt_candidates:
                if rtc.exists():
                    redteam_path = rtc
                    break

    if input_path is None or not input_path.exists():
        print("[-] Error: Input authentication file not found.")
        print("    Specify --input or run with --synthetic-fixture.")
        sys.exit(1)

    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TraceWeaver Graph Construction Pipeline")
    print("=" * 72)
    print(f"Input Stream:        {input_path}")
    print(f"Red-Team Truth:      {redteam_path}")
    print(f"Output Directory:    {output_dir}")
    print(f"Representation Mode: {args.mode.upper()}")
    print(f"Window Size:         {args.window_size:,} seconds ({args.window_size / 86400:.1f} days)")
    print("-" * 72)

    preprocessor = DataPreprocessor(filter_machine_accounts=True, deduplicate_events=True)
    if redteam_path and redteam_path.exists():
        preprocessor.load_redteam_ground_truth(redteam_path)

    builder = HostGraphBuilder() if args.mode == "host_multigraph" else HeteroGraphBuilder()

    current_window_idx = 1
    current_window_start = 1
    current_window_end = args.window_size
    window_events = []

    snapshot_count = 0

    print("[*] Ingesting and windowing authentication events...")
    for ev in preprocessor.stream_preprocess(input_path):
        t = ev.time_seconds

        # Check if event falls past current window
        while t > current_window_end:
            if window_events:
                snap_name = f"snapshot_day_{current_window_idx}"
                if args.mode == "host_multigraph":
                    snapshot = builder.build_snapshot(
                        window_events,
                        window_start=current_window_start,
                        window_end=current_window_end,
                        window_name=snap_name,
                    )
                    stats = compute_graph_statistics(snapshot)
                    save_path = output_dir / f"{snap_name}.pt"
                    torch.save(snapshot, save_path)
                    print(
                        f"[+] Built {snap_name:<16}: Nodes={snapshot.num_nodes:<5} | "
                        f"Edges={snapshot.num_edges:<6} | Malicious={snapshot.num_malicious_edges:<3} | "
                        f"Density={stats['graph_density']:.6f} -> {save_path.name}"
                    )
                else:
                    hetero_snap = builder.build_snapshot(
                        window_events,
                        window_start=current_window_start,
                        window_end=current_window_end,
                    )
                    save_path = output_dir / f"hetero_{snap_name}.pt"
                    torch.save(hetero_snap, save_path)
                    print(
                        f"[+] Built Hetero {snap_name:<12}: Users={hetero_snap.num_users:<4} | "
                        f"Comps={hetero_snap.num_computers:<4} | Edges={hetero_snap.num_edges:<6} -> {save_path.name}"
                    )

                snapshot_count += 1
                if snapshot_count >= args.max_snapshots:
                    break

            # Advance window
            current_window_idx += 1
            current_window_start = current_window_end + 1
            current_window_end = current_window_start + args.window_size - 1
            window_events = []

        if snapshot_count >= args.max_snapshots:
            break

        window_events.append(ev)

    # Flush final window if events remain and cap not reached
    if window_events and snapshot_count < args.max_snapshots:
        snap_name = f"snapshot_day_{current_window_idx}"
        if args.mode == "host_multigraph":
            snapshot = builder.build_snapshot(
                window_events,
                window_start=current_window_start,
                window_end=current_window_end,
                window_name=snap_name,
            )
            stats = compute_graph_statistics(snapshot)
            save_path = output_dir / f"{snap_name}.pt"
            torch.save(snapshot, save_path)
            print(
                f"[+] Built {snap_name:<16}: Nodes={snapshot.num_nodes:<5} | "
                f"Edges={snapshot.num_edges:<6} | Malicious={snapshot.num_malicious_edges:<3} | "
                f"Density={stats['graph_density']:.6f} -> {save_path.name}"
            )
        else:
            hetero_snap = builder.build_snapshot(
                window_events,
                window_start=current_window_start,
                window_end=current_window_end,
            )
            save_path = output_dir / f"hetero_{snap_name}.pt"
            torch.save(hetero_snap, save_path)
            print(
                f"[+] Built Hetero {snap_name:<12}: Users={hetero_snap.num_users:<4} | "
                f"Comps={hetero_snap.num_computers:<4} | Edges={hetero_snap.num_edges:<6} -> {save_path.name}"
            )
        snapshot_count += 1

    print("-" * 72)
    print(f"[+] Successfully constructed {snapshot_count} graph snapshots in: {output_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()

