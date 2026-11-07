#!/usr/bin/env python3
"""Automated data integrity, inventory verification, and cohort extraction utility for TraceWeaver.

Verifies raw dataset archives, detects corrupt files, validates column formats,
checks cryptographic checksums against data/manifests/dataset_manifest.json,
and generates deterministic development subsets.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Tuple


def is_machine_account(user_str: str) -> bool:
    """Return True if account is a Windows machine/service account (ending in $)."""
    if not user_str:
        return False
    account_name = user_str.split("@")[0]
    return account_name.endswith("$") or user_str.endswith("$")


def compute_streaming_hashes(
    file_path: Path, chunk_size: int = 1024 * 1024
) -> Tuple[str, str, int]:
    """Compute SHA-256, MD5, and byte size of a file in streaming chunks.

    Memory efficient: does not load the entire file into RAM.

    Args:
        file_path: Path to the target file.
        chunk_size: Block size in bytes (default 1 MB).

    Returns:
        Tuple of (sha256_hex, md5_hex, total_bytes).
    """
    sha256_h = hashlib.sha256()
    md5_h = hashlib.md5()
    total_bytes = 0

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            sha256_h.update(chunk)
            md5_h.update(chunk)

    return sha256_h.hexdigest(), md5_h.hexdigest(), total_bytes


def validate_archive_integrity(
    file_path: Path,
    expected_columns: Optional[int] = None,
    max_test_records: int = 1000,
) -> Tuple[bool, str, int]:
    """Test gzip decompression integrity and validate record column formatting.

    Args:
        file_path: Path to the compressed file.
        expected_columns: Expected number of delimiter-separated columns (if known).
        max_test_records: Number of records to stream for format verification.

    Returns:
        Tuple of (is_valid, error_message, verified_record_count).
    """
    if not file_path.exists():
        return False, "File not found", 0

    record_count = 0
    try:
        # Check standard gzip magic bytes first (0x1F, 0x8B)
        with open(file_path, "rb") as raw_f:
            magic = raw_f.read(2)
            if magic != b"\x1f\x8b":
                return (
                    False,
                    f"Invalid gzip magic bytes: {magic.hex()} (expected 1f8b)",
                    0,
                )

        # Stream decompression test without writing to disk
        with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as gz_f:
            for line in gz_f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split(",")
                if expected_columns is not None and len(parts) != expected_columns:
                    return (
                        False,
                        f"Format mismatch at line {record_count + 1}: expected {expected_columns} columns, found {len(parts)} ({line[:60]}...)",
                        record_count,
                    )

                # Basic numeric timestamp check for column 0
                if len(parts) > 0 and not parts[0].isdigit():
                    return (
                        False,
                        f"Invalid timestamp in column 0 at line {record_count + 1}: '{parts[0]}'",
                        record_count,
                    )

                record_count += 1
                if max_test_records is not None and record_count >= max_test_records:
                    break

        return True, "Archive integrity and schema verified", record_count

    except gzip.BadGzipFile as e:
        return False, f"Corrupt archive (BadGzipFile): {e}", record_count
    except EOFError as e:
        return False, f"Premature end of file (truncated archive): {e}", record_count
    except Exception as e:
        return False, f"Verification error: {e}", record_count


def check_dataset_inventory(
    manifest_path: Path, data_dir: Path
) -> Dict[str, Any]:
    """Verify data/raw/ directory against manifest definitions.

    Returns structured status dictionary.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path.resolve()}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files_manifest = manifest.get("files", {})
    results: Dict[str, Any] = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "all_required_present": True,
        "all_checksums_match": True,
        "corrupt_files_detected": False,
        "file_reports": {},
        "partial_downloads": [],
    }

    # 1. Check for partial download artifacts
    if data_dir.exists():
        for partial_ext in [".part", ".download", ".crdownload", ".tmp"]:
            for p_file in data_dir.glob(f"*{partial_ext}"):
                results["partial_downloads"].append(
                    {
                        "filename": p_file.name,
                        "bytes_downloaded": p_file.stat().st_size,
                        "path": str(p_file),
                    }
                )

    # 2. Check each tracked file in manifest
    for fname, meta in files_manifest.items():
        is_required = meta.get("required", False)
        target_path = data_dir / fname
        expected_cols = meta.get("column_count")
        expected_sha256 = meta.get("sha256")
        expected_md5 = meta.get("md5")

        report: Dict[str, Any] = {
            "required": is_required,
            "exists": target_path.exists(),
            "status": "missing",
            "message": "",
            "bytes": None,
            "sha256": None,
            "md5": None,
            "format_valid": False,
        }

        if not target_path.exists():
            if is_required:
                results["all_required_present"] = False
                report["status"] = "missing_required"
                report["message"] = (
                    f"Required file '{fname}' is missing from {data_dir}. "
                    "Follow acquisition instructions in docs/data_sources.md."
                )
            else:
                report["status"] = "missing_optional"
                report["message"] = f"Optional file '{fname}' is not present."
        else:
            # File exists: test archive integrity and format
            is_valid, msg, inspected_recs = validate_archive_integrity(
                target_path, expected_columns=expected_cols, max_test_records=500
            )
            report["format_valid"] = is_valid
            report["message"] = msg

            if not is_valid:
                results["corrupt_files_detected"] = True
                report["status"] = "corrupt"
            else:
                # Compute hashes
                sha256_val, md5_val, file_bytes = compute_streaming_hashes(target_path)
                report["bytes"] = file_bytes
                report["sha256"] = sha256_val
                report["md5"] = md5_val

                # Checksum verification if expected hash is configured
                checksum_ok = True
                if expected_sha256 and sha256_val.lower() != expected_sha256.lower():
                    checksum_ok = False
                    report["message"] = (
                        f"SHA-256 mismatch! Manifest: {expected_sha256}, Actual: {sha256_val}"
                    )
                elif expected_md5 and md5_val.lower() != expected_md5.lower():
                    checksum_ok = False
                    report["message"] = (
                        f"MD5 mismatch! Manifest: {expected_md5}, Actual: {md5_val}"
                    )

                if checksum_ok:
                    report["status"] = "verified"
                else:
                    results["all_checksums_match"] = False
                    report["status"] = "checksum_mismatch"

        results["file_reports"][fname] = report

    return results


def update_manifest_with_local_hashes(
    manifest_path: Path, data_dir: Path
) -> bool:
    """Compute cryptographic hashes for existing files in data_dir and update manifest."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files_meta = manifest.get("files", {})
    updated_count = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for fname, meta in files_meta.items():
        local_path = data_dir / fname
        if local_path.exists():
            print(f"[*] Calculating streaming hashes for {fname}...")
            sha256_val, md5_val, size_bytes = compute_streaming_hashes(local_path)
            meta["sha256"] = sha256_val
            meta["md5"] = md5_val
            meta["actual_bytes"] = size_bytes
            meta["verification_status"] = "verified"
            meta["last_verified_timestamp"] = now_iso
            updated_count += 1
            print(f"    - SHA-256: {sha256_val}")
            print(f"    - MD5:     {md5_val}")
            print(f"    - Size:    {size_bytes:,} bytes")

    if updated_count > 0:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"\n[+] Successfully updated {updated_count} file entries in {manifest_path}")
        return True
    else:
        print(f"[-] No matching files found in {data_dir} to update.")
        return False


def create_deterministic_dev_subset(
    manifest_path: Path,
    data_dir: Path,
    output_path: Path,
    max_events: int = 1500000,
    seed: int = 42,
    filter_machine_accounts: bool = True,
) -> bool:
    """Generate a deterministic development subset.

    Preserves 100% of all red-team compromise events while sampling active background traffic.
    If raw LANL files are not present, generates a verified synthetic development cohort.

    Args:
        manifest_path: Path to dataset_manifest.json
        data_dir: Path to data/raw directory
        output_path: Path for interim output (e.g. data/interim/lanl_dev_cohort.txt.gz)
        max_events: Maximum background events to sample.
        seed: Deterministic random seed.
        filter_machine_accounts: Whether to exclude accounts ending in '$'.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    auth_path = data_dir / "auth.txt.gz"
    redteam_path = data_dir / "redteam.txt.gz"

    rng = random.Random(seed)

    if auth_path.exists() and redteam_path.exists():
        print(f"[*] Extracting development cohort from raw LANL files in {data_dir}...")
        # 1. Load all red team events into lookup set
        redteam_set: Set[Tuple[int, str, str, str]] = set()
        compromised_computers: Set[str] = set()
        compromised_users: Set[str] = set()

        with gzip.open(redteam_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) >= 4:
                    t = int(parts[0])
                    u = parts[1]
                    src = parts[2]
                    dst = parts[3]
                    redteam_set.add((t, u, src, dst))
                    compromised_computers.add(src)
                    compromised_computers.add(dst)
                    compromised_users.add(u)

        print(f"    - Loaded {len(redteam_set)} verified red-team ground-truth events.")
        print(f"    - Compromised computers: {len(compromised_computers)} hosts.")
        print(f"    - Compromised users:     {len(compromised_users)} users.")

        # 2. Stream auth.txt.gz, preserving 100% red team events and sampling relevant background
        retained_redteam = 0
        retained_background = 0

        with gzip.open(output_path, "wt", encoding="utf-8") as out_f:
            with gzip.open(auth_path, "rt", encoding="utf-8", errors="replace") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(",")
                    if len(parts) < 9:
                        continue

                    try:
                        t = int(parts[0])
                        src_u = parts[1]
                        dst_u = parts[2]
                        src_c = parts[3]
                        dst_c = parts[4]

                        # Check if this is a ground-truth red team event
                        is_rt = (t, src_u, src_c, dst_c) in redteam_set

                        if is_rt:
                            out_f.write(line + "\n")
                            retained_redteam += 1
                            continue

                        # Check machine account filtering
                        if filter_machine_accounts and (
                            is_machine_account(src_u) or is_machine_account(dst_u)
                        ):
                            continue

                        # Deterministic sampling for background
                        if retained_background < max_events:
                            # Prioritize background interactions involving compromised entities
                            is_relevant_entity = (
                                src_c in compromised_computers
                                or dst_c in compromised_computers
                                or src_u in compromised_users
                            )
                            sample_prob = 0.5 if is_relevant_entity else 0.05
                            if rng.random() < sample_prob:
                                out_f.write(line + "\n")
                                retained_background += 1

                    except (ValueError, IndexError):
                        continue

        print(f"[+] Development cohort created successfully at: {output_path}")
        print(f"    - Retained Red Team Events: {retained_redteam} (Coverage: {retained_redteam / len(redteam_set):.1%})")
        print(f"    - Retained Background Events: {retained_background:,}")
        return True

    else:
        print("[-] Raw LANL files not found in data/raw/.")
        print("[*] Generating deterministic synthetic development cohort for CI / testing...")
        # Generate synthetic data with deterministic attack path
        users = [f"U{i}@DOM1" for i in range(1, 20)]
        computers = [f"C{i}" for i in range(1, 15)]
        auth_types = ["Kerberos", "NTLM", "Negotiate"]
        logon_types = ["Network", "Interactive", "Service"]

        # Synthetic multi-hop lateral movement trajectory: C1 -> C2 -> C3 -> C4 -> C5
        attacker = "U99@DOM1"
        attack_hosts = ["C1", "C2", "C3", "C4", "C5"]
        attack_events: List[str] = []
        for i in range(len(attack_hosts) - 1):
            t = 1000 + i * 3600
            src = attack_hosts[i]
            dst = attack_hosts[i + 1]
            rec = f"{t},{attacker},{attacker},{src},{dst},Kerberos,Network,LogOn,Success"
            attack_events.append(rec)

        background_events: List[str] = []
        curr_time = 1
        for _ in range(5000):
            curr_time += rng.randint(1, 30)
            u = rng.choice(users)
            src = rng.choice(computers)
            dst = rng.choice(computers)
            rec = f"{curr_time},{u},{u},{src},{dst},{rng.choice(auth_types)},{rng.choice(logon_types)},LogOn,Success"
            background_events.append(rec)

        all_events = attack_events + background_events
        # Sort chronologically by timestamp
        all_events.sort(key=lambda x: int(x.split(",")[0]))

        with gzip.open(output_path, "wt", encoding="utf-8") as f:
            for ev in all_events:
                f.write(ev + "\n")

        print(f"[+] Synthetic development cohort created at: {output_path}")
        print(f"    - Total Events: {len(all_events)} ({len(attack_events)} attack traversals)")
        return True


def print_formatted_report(report: Dict[str, Any]) -> None:
    """Print human-readable inventory summary."""
    print("=" * 70)
    print("TraceWeaver Dataset Inventory & Integrity Audit Report")
    print("=" * 70)
    print(f"Verified At: {report['verified_at']}")
    print("-" * 70)

    # Partial downloads
    if report["partial_downloads"]:
        print("[!] PARTIAL DOWNLOADS DETECTED:")
        for part in report["partial_downloads"]:
            print(f"    - {part['filename']}: {part['bytes_downloaded']:,} bytes downloaded.")
            print("      To resume: curl -C - -O <official_url>")
        print("-" * 70)

    # File reports
    print(f"{'Filename':<18} | {'Required':<8} | {'Status':<18} | {'Details'}")
    print("-" * 70)
    for fname, meta in report["file_reports"].items():
        req_str = "YES" if meta["required"] else "No"
        status_str = meta["status"].upper()
        details = meta.get("message", "")
        if meta.get("bytes"):
            details += f" ({meta['bytes']:,} bytes)"
        print(f"{fname:<18} | {req_str:<8} | {status_str:<18} | {details}")

    print("=" * 70)
    if report["all_required_present"] and report["all_checksums_match"] and not report["corrupt_files_detected"]:
        print("RESULT: ALL DATASET CHECKS PASSED.")
    elif not report["all_required_present"]:
        print("RESULT: INCOMPLETE INVENTORY. Required raw files missing.")
        print("        See docs/data_sources.md for acquisition instructions.")
    elif report["corrupt_files_detected"]:
        print("RESULT: INTEGRITY FAILURE. Corrupted or truncated archive(s) detected.")
    elif not report["all_checksums_match"]:
        print("RESULT: CHECKSUM MISMATCH. Local file does not match recorded manifest.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="TraceWeaver Dataset Inventory, Checksum & Integrity Tool"
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/manifests/dataset_manifest.json",
        help="Path to dataset_manifest.json",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Path to raw data directory (default: data/raw)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run inventory, archive integrity, schema, and checksum checks",
    )
    parser.add_argument(
        "--update-hashes",
        action="store_true",
        help="Compute cryptographic hashes of local raw files and record them into manifest",
    )
    parser.add_argument(
        "--create-dev-subset",
        action="store_true",
        help="Generate deterministic development subset in data/interim/lanl_dev_cohort.txt.gz",
    )
    parser.add_argument(
        "--max-dev-events",
        type=int,
        default=1500000,
        help="Maximum background events for development subset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output check results in JSON format for automated pipelines",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = project_root / args.manifest
    data_dir = project_root / args.data_dir
    interim_dir = project_root / "data" / "interim"

    # Default action if no flag specified: run --check
    if not (args.check or args.update_hashes or args.create_dev_subset):
        args.check = True

    exit_code = 0

    if args.check:
        results = check_dataset_inventory(manifest_path, data_dir)
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print_formatted_report(results)

        # Set exit code: non-zero if required files missing, corrupt, or checksum mismatch
        if not results["all_required_present"] or results["corrupt_files_detected"] or not results["all_checksums_match"]:
            exit_code = 1

    if args.update_hashes:
        success = update_manifest_with_local_hashes(manifest_path, data_dir)
        if not success:
            exit_code = 1

    if args.create_dev_subset:
        dev_output = interim_dir / "lanl_dev_cohort.txt.gz"
        success = create_deterministic_dev_subset(
            manifest_path=manifest_path,
            data_dir=data_dir,
            output_path=dev_output,
            max_events=args.max_dev_events,
            seed=args.seed,
        )
        if not success:
            exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
