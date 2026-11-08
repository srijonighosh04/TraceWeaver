#!/usr/bin/env python3
"""CLI utility for auditing ground-truth red-team lateral-movement labels and uncertainty.

Examines red-team compromise records, reconstructs multi-hop attack paths,
measures class imbalance, assesses label coverage, and documents label limitations.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.audit import LabelAuditor
from src.data.loader import generate_synthetic_auth_events


def print_audit_report(summary):
    """Print formatted terminal report of ground-truth label audit."""
    print("=" * 72)
    print("TraceWeaver Ground-Truth Label & Adversarial Trajectory Audit")
    print("=" * 72)
    print(f"Total Red-Team Ground-Truth Events:  {summary.total_redteam_events:,}")
    print(f"  - Confirmed Lateral Movement (Cross-Host): {summary.cross_host_lateral_movement_events:,}")
    print(f"  - Local Host Compromises / Logons:         {summary.local_compromise_events:,}")
    print(f"Unique Compromised / Attacker Users: {summary.unique_attacker_users:,}")
    print(f"Unique Compromised Computers:       {summary.unique_compromised_computers:,}")
    print(f"First Adversarial Event Time:       {summary.first_attack_timestamp:,} s (Day {(summary.first_attack_timestamp-1)//86400 + 1})")
    print(f"Last Adversarial Event Time:        {summary.last_attack_timestamp:,} s (Day {(summary.last_attack_timestamp-1)//86400 + 1})")
    print(f"Adversarial Campaign Duration:      {summary.attack_span_days:.1f} days")
    print("-" * 72)
    print(f"Reconstructed Multi-Hop Attack Trajectories ({len(summary.reconstructed_paths)} paths):")
    for idx, path in enumerate(summary.reconstructed_paths[:10], start=1):
        path_str = " -> ".join(path)
        print(f"  [{idx:2d}] {path_str}")
    if len(summary.reconstructed_paths) > 10:
        print(f"  ... and {len(summary.reconstructed_paths) - 10} additional traversal paths.")
    print("-" * 72)
    if summary.auth_events_inspected > 0:
        print("TELEMETRY CROSS-REFERENCE RESULTS:")
        print(f"  Auth Events Inspected:              {summary.auth_events_inspected:,}")
        print(f"  Matched Lateral Movement Events:    {summary.matched_lateral_movement_in_auth:,}")
        print(f"  Matched Local Malicious Events:     {summary.matched_local_in_auth:,}")
        print(f"  Ambiguous Collateral Events:        {summary.ambiguous_collateral_events_in_auth:,}")
        print(f"  Verified Benign Background Events:  {summary.benign_events_in_auth:,}")
        print(f"  Unmatched Red Team Events:          {summary.unmatched_redteam_events:,}")
        print(f"  Empirical Class Imbalance (Positive):{summary.imbalance_ratio:.8e}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Audit Ground-Truth Red-Team Labels and Adversarial Paths"
    )
    parser.add_argument(
        "--redteam-file",
        type=str,
        default=None,
        help="Path to redteam.txt.gz file",
    )
    parser.add_argument(
        "--auth-file",
        type=str,
        default=None,
        help="Optional path to authentication logs to cross-reference",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/label_audit_report.json",
        help="Path to save JSON audit summary",
    )
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Run audit on synthetic test fixture with known injected lateral-movement trajectory",
    )

    args = parser.parse_args()

    rt_path = None
    auth_path = None

    if args.synthetic_fixture:
        print("[*] Generating synthetic audit fixture (clearly marked as TEST_FIXTURE)...")
        test_dir = project_root / "data" / "interim"
        test_dir.mkdir(parents=True, exist_ok=True)
        rt_path = test_dir / "audit_fixture_redteam.txt.gz"
        auth_path = test_dir / "audit_fixture_auth.txt.gz"

        records, rt_records = generate_synthetic_auth_events(num_events=500, seed=42)

        with gzip.open(rt_path, "wt", encoding="utf-8") as f:
            for rt in rt_records:
                f.write(f"{rt.time},{rt.user},{rt.source_computer},{rt.dest_computer}\n")

        with gzip.open(auth_path, "wt", encoding="utf-8") as f:
            for r in records:
                f.write(
                    f"{r.time},{r.source_user},{r.dest_user},{r.source_computer},{r.dest_computer},"
                    f"{r.auth_type},{r.logon_type},{r.auth_orientation},{r.logon_result}\n"
                )
    else:
        if args.redteam_file:
            rt_path = Path(args.redteam_file)
        else:
            candidates = [
                project_root / "data" / "raw" / "redteam.txt.gz",
                project_root / "data" / "interim" / "test_fixture_redteam.txt.gz",
            ]
            for c in candidates:
                if c.exists():
                    rt_path = c
                    break

        if args.auth_file:
            auth_path = Path(args.auth_file)
        else:
            auth_candidates = [
                project_root / "data" / "raw" / "auth.txt.gz",
                project_root / "data" / "interim" / "lanl_dev_cohort.txt.gz",
                project_root / "data" / "interim" / "test_fixture_auth.txt.gz",
            ]
            for ac in auth_candidates:
                if ac.exists():
                    auth_path = ac
                    break

    if rt_path is None or not rt_path.exists():
        print("[-] Error: Ground-truth red team file not found.")
        print("    Specify --redteam-file or run with --synthetic-fixture.")
        sys.exit(1)

    print(f"[*] Auditing ground-truth red team file: {rt_path}")
    auditor = LabelAuditor(rt_path)

    if auth_path and auth_path.exists():
        print(f"[*] Cross-referencing against authentication telemetry: {auth_path}")
        summary = auditor.audit_against_auth_stream(auth_path)
    else:
        print("[!] No auth file provided for cross-referencing. Auditing red-team file structure only.")
        summary = auditor.audit_against_auth_stream(rt_path, max_events=0)

    print_audit_report(summary)

    output_json_path = project_root / args.output_json
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, indent=2)
    print(f"[+] Saved structured label audit report to: {output_json_path}")


if __name__ == "__main__":
    main()

