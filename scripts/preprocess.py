#!/usr/bin/env python3
"""CLI utility for executing reproducible data preprocessing on TraceWeaver datasets.

Handles schema validation, timestamp normalization, missing value tracking,
duplicate detection, entity normalization, event filtering, and strict 4-tuple
ground-truth label mapping.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessor import DataPreprocessor
from src.data.loader import generate_synthetic_auth_events


def print_quality_banner(report, output_path: Path):
    """Print clean terminal report of preprocessing results."""
    print("=" * 72)
    print("TraceWeaver Preprocessing & Data Quality Audit")
    print("=" * 72)
    print(f"Total Raw Lines Ingested:       {report.total_records_read:,}")
    print(f"Valid Records Processed:        {report.valid_records_processed:,}")
    print(f"Schema Errors (Malformed Lines):{report.schema_errors_count:,}")
    print(f"Exact Duplicate Events Dropped: {report.duplicate_records_count:,}")
    print(f"Filtered Events (Machine Accts):{report.filtered_records_count:,}")
    print("-" * 72)
    print("LABEL CLASSIFICATION BREAKDOWN:")
    print(f"  [+] Confirmed Lateral Movement (Cross-Host): {report.confirmed_lateral_movement_count:,}")
    print(f"  [!] Other Malicious Events (Local Compromise):{report.other_malicious_count:,}")
    print(f"  [?] Ambiguous Context (Collateral on Comp):   {report.ambiguous_count:,}")
    print(f"  [-] Verified Benign Background Events:        {report.benign_count:,}")
    print("-" * 72)
    print(f"Positive Class Imbalance Ratio:  {report.calculate_imbalance_ratio():.8e}")
    print(f"Unique Computers Monitored:     {report.unique_computers:,}")
    print(f"Unique Users Monitored:         {report.unique_users:,}")
    print("-" * 72)
    print("MISSING ATTRIBUTE RATES:")
    if report.missing_by_field:
        for field_name, missing_count in report.missing_by_field.items():
            rate = missing_count / max(1, report.valid_records_processed)
            print(f"  - {field_name:<20}: {missing_count:,} ({rate:.2%})")
    else:
        print("  None detected (all attributes present).")
    print("-" * 72)
    print(f"Output Saved To: {output_path}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="TraceWeaver Preprocessing and Schema Validation Pipeline"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to raw/interim input auth file (e.g. data/raw/auth.txt.gz or data/interim/lanl_dev_cohort.txt.gz)",
    )
    parser.add_argument(
        "--redteam",
        type=str,
        default=None,
        help="Path to redteam.txt.gz ground truth file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/preprocessed_events.jsonl.gz",
        help="Path for preprocessed output artifact",
    )
    parser.add_argument(
        "--report",
        type=str,
        default="results/preprocess_quality_report.json",
        help="Path for JSON validation report",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Optional limit on number of events to process",
    )
    parser.add_argument(
        "--no-filter-machine",
        action="store_true",
        help="Disable machine account ($) filtering",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable duplicate event detection",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Execute on a generated synthetic test fixture (for offline testing)",
    )

    args = parser.parse_args()

    # Determine input and red team file paths
    input_path = None
    redteam_path = None

    if args.synthetic_test:
        print("[*] Generating synthetic test fixture (clearly marked as TEST_FIXTURE)...")
        test_dir = project_root / "data" / "interim"
        test_dir.mkdir(parents=True, exist_ok=True)
        synthetic_auth_path = test_dir / "test_fixture_auth.txt.gz"
        synthetic_rt_path = test_dir / "test_fixture_redteam.txt.gz"

        records, rt_records = generate_synthetic_auth_events(num_events=1000, seed=42)

        import gzip
        with gzip.open(synthetic_rt_path, "wt", encoding="utf-8") as f:
            for rt in rt_records:
                f.write(f"{rt.time},{rt.user},{rt.source_computer},{rt.dest_computer}\n")

        with gzip.open(synthetic_auth_path, "wt", encoding="utf-8") as f:
            for r in records:
                f.write(
                    f"{r.time},{r.source_user},{r.dest_user},{r.source_computer},{r.dest_computer},"
                    f"{r.auth_type},{r.logon_type},{r.auth_orientation},{r.logon_result}\n"
                )

        input_path = synthetic_auth_path
        redteam_path = synthetic_rt_path
        print(f"[+] Created test fixtures at: {synthetic_auth_path} and {synthetic_rt_path}")
    else:
        # Resolve input path
        if args.input:
            input_path = Path(args.input)
        else:
            candidates = [
                project_root / "data" / "raw" / "auth.txt.gz",
                project_root / "data" / "interim" / "lanl_dev_cohort.txt.gz",
            ]
            for c in candidates:
                if c.exists():
                    input_path = c
                    break

        # Resolve redteam path
        if args.redteam:
            redteam_path = Path(args.redteam)
        else:
            rt_candidate = project_root / "data" / "raw" / "redteam.txt.gz"
            if rt_candidate.exists():
                redteam_path = rt_candidate

    if input_path is None or not input_path.exists():
        print("[-] Error: No valid authentication input file found.")
        print("    Specify --input or run with --synthetic-test.")
        sys.exit(1)

    output_path = project_root / args.output
    report_path = project_root / args.report

    preprocessor = DataPreprocessor(
        filter_machine_accounts=not args.no_filter_machine,
        filter_failed_logons_only=False,
        deduplicate_events=not args.no_dedup,
        max_events=args.max_events,
    )

    if redteam_path and redteam_path.exists():
        print(f"[*] Loading ground-truth red-team events from: {redteam_path}")
        rt_count = preprocessor.load_redteam_ground_truth(redteam_path)
        print(f"    Loaded {rt_count} red-team events across {len(preprocessor.compromised_hosts)} compromised hosts.")
    else:
        print("[!] Warning: No red-team ground truth provided. All events will be marked BENIGN or UNLABELED.")

    print(f"[*] Beginning streaming preprocessing on: {input_path}")
    processed_count = 0
    for _ in preprocessor.stream_preprocess(input_path, output_path):
        processed_count += 1
        if processed_count % 100000 == 0:
            print(f"    Processed {processed_count:,} records...")

    print_quality_banner(preprocessor.report, output_path)

    # Save structured report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_dict = {
        "input_file": str(input_path),
        "total_lines_read": preprocessor.report.total_records_read,
        "valid_records_processed": preprocessor.report.valid_records_processed,
        "schema_errors_count": preprocessor.report.schema_errors_count,
        "duplicate_records_count": preprocessor.report.duplicate_records_count,
        "filtered_records_count": preprocessor.report.filtered_records_count,
        "label_distribution": {
            "confirmed_lateral_movement": preprocessor.report.confirmed_lateral_movement_count,
            "other_malicious": preprocessor.report.other_malicious_count,
            "ambiguous_compromised_context": preprocessor.report.ambiguous_count,
            "benign": preprocessor.report.benign_count,
            "undetermined": preprocessor.report.undetermined_count,
        },
        "imbalance_ratio": preprocessor.report.calculate_imbalance_ratio(),
        "missing_attributes": preprocessor.report.missing_by_field,
        "categorical_counts": {
            "auth_type": preprocessor.report.auth_type_counts,
            "logon_type": preprocessor.report.logon_type_counts,
            "auth_orientation": preprocessor.report.orientation_counts,
            "logon_result": preprocessor.report.result_counts,
        },
        "unique_computers": preprocessor.report.unique_computers,
        "unique_users": preprocessor.report.unique_users,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    print(f"[+] Saved structured quality report to: {report_path}")


if __name__ == "__main__":
    main()

