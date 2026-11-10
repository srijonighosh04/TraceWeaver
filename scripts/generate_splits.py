#!/usr/bin/env python3
"""CLI utility to generate reproducible data splits, split manifests, and feature metadata for TraceWeaver.

Executes strict Chronological and Inductive partitioning, verifies zero temporal leakage,
fits feature scalers strictly on training data, and exports standardized manifests.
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
from src.data.features import (
    CausalFeatureExtractor,
    TabularFeatureTransformer,
    extract_features_from_events,
    FEATURE_NAMES,
)
from src.data.splits import (
    ChronologicalSplitter,
    InductiveHostSplitter,
    compute_class_imbalance_weights,
    verify_chronological_leakage,
    verify_inductive_isolation,
    save_split_manifest,
)
from src.data.loader import generate_synthetic_auth_events


def main():
    parser = argparse.ArgumentParser(
        description="Generate Standardized Data Splits and Feature Metadata"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to preprocessed or interim authentication file",
    )
    parser.add_argument(
        "--redteam",
        type=str,
        default=None,
        help="Path to redteam.txt.gz ground-truth file",
    )
    parser.add_argument(
        "--split-manifest",
        type=str,
        default="data/manifests/split_manifest.json",
        help="Path to output split manifest JSON",
    )
    parser.add_argument(
        "--feature-metadata",
        type=str,
        default="data/manifests/feature_metadata.json",
        help="Path to output feature metadata JSON",
    )
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Generate splits from synthetic test fixture",
    )

    args = parser.parse_args()

    input_path = None
    redteam_path = None

    if args.synthetic_fixture:
        print("[*] Generating synthetic fixture for split generation (marked as TEST_FIXTURE)...")
        test_dir = project_root / "data" / "interim"
        test_dir.mkdir(parents=True, exist_ok=True)
        input_path = test_dir / "split_fixture_auth.txt.gz"
        redteam_path = test_dir / "split_fixture_redteam.txt.gz"

        import gzip
        records, rt_records = generate_synthetic_auth_events(num_events=3000, seed=42)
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
                project_root / "data" / "interim" / "graph_fixture_auth.txt.gz",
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
                project_root / "data" / "interim" / "graph_fixture_redteam.txt.gz",
            ]
            for rtc in rt_candidates:
                if rtc.exists():
                    redteam_path = rtc
                    break

    if input_path is None or not input_path.exists():
        print("[-] Error: Input file not found. Specify --input or run with --synthetic-fixture.")
        sys.exit(1)

    print("=" * 72)
    print("TraceWeaver Data Partitioning & Feature Standardization")
    print("=" * 72)
    print(f"Input Stream:        {input_path}")
    print(f"Red-Team Truth:      {redteam_path}")

    # 1. Preprocess events into normalized objects
    preprocessor = DataPreprocessor(filter_machine_accounts=True, deduplicate_events=True)
    if redteam_path and redteam_path.exists():
        preprocessor.load_redteam_ground_truth(redteam_path)

    events = list(preprocessor.stream_preprocess(input_path))
    print(f"[*] Ingested and preprocessed {len(events):,} authentication records.")

    # 2. Partition using Chronological Temporal Splitter (Protocol 1)
    chrono_splitter = ChronologicalSplitter(train_days=(1, 14), val_days=(15, 21), test_days=(22, 58))
    chrono_splits = chrono_splitter.split(events)

    # 3. Partition using Inductive Host Splitter (Protocol 2)
    inductive_splitter = InductiveHostSplitter(unseen_host_fraction=0.2, seed=42)
    inductive_splits = inductive_splitter.split(events)

    # 4. Strict Leakage Verification
    print("[*] Running automated leakage audits...")
    verify_chronological_leakage(chrono_splits)
    print("    [+] PASS: Chronological Temporal Isolation (Zero Lookahead Leakage).")
    verify_inductive_isolation(inductive_splits)
    print(f"    [+] PASS: Inductive Entity Isolation ({len(inductive_splits.unseen_entities)} hosts completely excluded from train).")

    # 5. Feature Engineering: Fit strictly on training partition
    print("[*] Extracting and standardizing features strictly on training data...")
    extractor = CausalFeatureExtractor()
    transformer = TabularFeatureTransformer()

    X_train, y_train, train_ids = extract_features_from_events(
        chrono_splits.train_events,
        extractor=extractor,
        transformer=transformer,
        fit_transformer=True,
    )
    print(f"    [+] Fitted transformer on {X_train.shape[0]:,} training samples across {X_train.shape[1]} features.")

    # Transform val and test using fitted parameters
    X_val, y_val, val_ids = extract_features_from_events(
        chrono_splits.val_events,
        extractor=extractor,
        transformer=transformer,
        fit_transformer=False,
    )
    X_test, y_test, test_ids = extract_features_from_events(
        chrono_splits.test_events,
        extractor=extractor,
        transformer=transformer,
        fit_transformer=False,
    )

    # 6. Class Imbalance Weights
    train_weights = compute_class_imbalance_weights(y_train)
    print(f"    [+] Training Class Imbalance: Positives={train_weights['positive_count']}, Negatives={train_weights['negative_count']}, pos_weight={train_weights['pos_weight']:.2f}")

    # 7. Save Split Manifest & Feature Metadata
    manifest_path = project_root / args.split_manifest
    feature_meta_path = project_root / args.feature_metadata

    save_split_manifest(chrono_splits, manifest_path)
    print(f"[+] Saved split manifest to: {manifest_path}")

    transformer.save_metadata(feature_meta_path)
    print(f"[+] Saved feature transformation metadata to: {feature_meta_path}")

    print("=" * 72)
    print("ALL PARTITIONS AND FEATURE METADATA SUCCESSFULLY GENERATED AND VERIFIED.")
    print("=" * 72)


if __name__ == "__main__":
    main()

