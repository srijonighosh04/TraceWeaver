"""Unit tests for scripts/check_data.py data integrity, inventory, and dev subset tools."""

import gzip
import hashlib
import json
from pathlib import Path
import pytest

from scripts.check_data import (
    compute_streaming_hashes,
    validate_archive_integrity,
    check_dataset_inventory,
    update_manifest_with_local_hashes,
    create_deterministic_dev_subset,
)


@pytest.fixture
def temp_env(tmp_path):
    """Create a temporary environment with manifest and mock data directory."""
    raw_dir = tmp_path / "data" / "raw"
    interim_dir = tmp_path / "data" / "interim"
    manifests_dir = tmp_path / "data" / "manifests"
    raw_dir.mkdir(parents=True)
    interim_dir.mkdir(parents=True)
    manifests_dir.mkdir(parents=True)

    manifest_data = {
        "manifest_version": "1.0.0",
        "dataset_name": "Test Mock Cyber1",
        "files": {
            "redteam.txt.gz": {
                "role": "required_ground_truth",
                "required": True,
                "column_count": 4,
                "sha256": None,
                "md5": None,
                "verification_status": "unverified",
            },
            "auth.txt.gz": {
                "role": "required_primary_telemetry",
                "required": True,
                "column_count": 9,
                "sha256": None,
                "md5": None,
                "verification_status": "unverified",
            },
            "proc.txt.gz": {
                "role": "optional_telemetry",
                "required": False,
                "column_count": 5,
                "sha256": None,
                "md5": None,
                "verification_status": "unverified",
            },
        },
    }

    manifest_path = manifests_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    return {
        "raw_dir": raw_dir,
        "interim_dir": interim_dir,
        "manifest_path": manifest_path,
    }


def test_streaming_hashes(tmp_path):
    """Verify streaming SHA-256 and MD5 hash computations."""
    sample_file = tmp_path / "test_sample.txt"
    payload = b"TraceWeaver lateral movement detection research 2026\n"
    sample_file.write_bytes(payload)

    expected_sha256 = hashlib.sha256(payload).hexdigest()
    expected_md5 = hashlib.md5(payload).hexdigest()

    sha256_val, md5_val, size_bytes = compute_streaming_hashes(sample_file, chunk_size=16)

    assert sha256_val == expected_sha256
    assert md5_val == expected_md5
    assert size_bytes == len(payload)


def test_archive_integrity_valid_gzip(tmp_path):
    """Verify archive integrity check passes for valid gzip files."""
    valid_gz = tmp_path / "valid.txt.gz"
    with gzip.open(valid_gz, "wt", encoding="utf-8") as f:
        f.write("100,U1@DOM1,C1,C2\n")
        f.write("200,U2@DOM1,C2,C3\n")

    is_valid, msg, rec_count = validate_archive_integrity(valid_gz, expected_columns=4)
    assert is_valid is True
    assert rec_count == 2
    assert "verified" in msg.lower()


def test_archive_integrity_invalid_magic_bytes(tmp_path):
    """Verify detection of files that are not valid gzip archives."""
    invalid_gz = tmp_path / "invalid.txt.gz"
    invalid_gz.write_bytes(b"NOT_GZIP_CONTENT_HEADER")

    is_valid, msg, rec_count = validate_archive_integrity(invalid_gz, expected_columns=4)
    assert is_valid is False
    assert "invalid gzip magic bytes" in msg.lower()


def test_archive_integrity_truncated_corrupt_gzip(tmp_path):
    """Verify detection of corrupt/truncated gzip stream."""
    corrupt_gz = tmp_path / "corrupt.txt.gz"
    # Write valid gzip header then abruptly truncate
    with gzip.open(corrupt_gz, "wt", encoding="utf-8") as f:
        f.write("100,U1@DOM1,C1,C2\n" * 100)

    # Truncate raw bytes
    raw_bytes = corrupt_gz.read_bytes()
    corrupt_gz.write_bytes(raw_bytes[:30])

    is_valid, msg, rec_count = validate_archive_integrity(corrupt_gz, expected_columns=4)
    assert is_valid is False
    assert any(term in msg.lower() for term in ["badgzipfile", "premature", "corrupt", "eof"])


def test_archive_integrity_column_count_mismatch(tmp_path):
    """Verify detection of schema/column count formatting error."""
    bad_schema = tmp_path / "bad_schema.txt.gz"
    with gzip.open(bad_schema, "wt", encoding="utf-8") as f:
        f.write("100,U1@DOM1,C1\n")  # Only 3 columns, expected 4

    is_valid, msg, rec_count = validate_archive_integrity(bad_schema, expected_columns=4)
    assert is_valid is False
    assert "format mismatch" in msg.lower()


def test_archive_integrity_invalid_timestamp(tmp_path):
    """Verify detection of malformed non-integer timestamp."""
    bad_time = tmp_path / "bad_time.txt.gz"
    with gzip.open(bad_time, "wt", encoding="utf-8") as f:
        f.write("INVALID_TIME,U1@DOM1,C1,C2\n")

    is_valid, msg, rec_count = validate_archive_integrity(bad_time, expected_columns=4)
    assert is_valid is False
    assert "invalid timestamp" in msg.lower()


def test_inventory_check_missing_files(temp_env):
    """Verify inventory report accurately flags missing required files."""
    results = check_dataset_inventory(temp_env["manifest_path"], temp_env["raw_dir"])

    assert results["all_required_present"] is False
    assert results["file_reports"]["redteam.txt.gz"]["status"] == "missing_required"
    assert results["file_reports"]["auth.txt.gz"]["status"] == "missing_required"
    assert results["file_reports"]["proc.txt.gz"]["status"] == "missing_optional"


def test_inventory_check_checksum_verification(temp_env):
    """Verify that matching checksums pass and altered checksums fail."""
    redteam_file = temp_env["raw_dir"] / "redteam.txt.gz"
    content = "100,U1@DOM1,C1,C2\n"
    with gzip.open(redteam_file, "wt", encoding="utf-8") as f:
        f.write(content)

    # 1. Update manifest with hashes
    update_manifest_with_local_hashes(temp_env["manifest_path"], temp_env["raw_dir"])

    with open(temp_env["manifest_path"], "r", encoding="utf-8") as f:
        updated_manifest = json.load(f)

    assert updated_manifest["files"]["redteam.txt.gz"]["sha256"] is not None
    assert updated_manifest["files"]["redteam.txt.gz"]["verification_status"] == "verified"

    # 2. Re-check inventory: should pass checksum verification for redteam.txt.gz
    results = check_dataset_inventory(temp_env["manifest_path"], temp_env["raw_dir"])
    assert results["file_reports"]["redteam.txt.gz"]["status"] == "verified"

    # 3. Simulate file tampering / mismatch
    with open(temp_env["manifest_path"], "r", encoding="utf-8") as f:
        m = json.load(f)
    m["files"]["redteam.txt.gz"]["sha256"] = "0000000000000000000000000000000000000000000000000000000000000000"
    with open(temp_env["manifest_path"], "w", encoding="utf-8") as f:
        json.dump(m, f)

    tampered_results = check_dataset_inventory(temp_env["manifest_path"], temp_env["raw_dir"])
    assert tampered_results["all_checksums_match"] is False
    assert tampered_results["file_reports"]["redteam.txt.gz"]["status"] == "checksum_mismatch"


def test_create_dev_subset_from_synthetic_fallback(temp_env):
    """Verify fallback synthetic dev subset generation when raw files are not downloaded."""
    dev_out = temp_env["interim_dir"] / "lanl_dev_cohort.txt.gz"
    success = create_deterministic_dev_subset(
        manifest_path=temp_env["manifest_path"],
        data_dir=temp_env["raw_dir"],
        output_path=dev_out,
        seed=42,
    )
    assert success is True
    assert dev_out.exists()

    # Inspect created file integrity
    is_valid, msg, count = validate_archive_integrity(dev_out, expected_columns=9, max_test_records=100)
    assert is_valid is True
    assert count > 50


def test_create_dev_subset_from_mock_raw(temp_env):
    """Verify extraction of deterministic subset from mock raw LANL files."""
    # Write mock redteam.txt.gz
    rt_file = temp_env["raw_dir"] / "redteam.txt.gz"
    with gzip.open(rt_file, "wt", encoding="utf-8") as f:
        f.write("100,U99@DOM1,C1,C2\n")
        f.write("200,U99@DOM1,C2,C3\n")

    # Write mock auth.txt.gz
    auth_file = temp_env["raw_dir"] / "auth.txt.gz"
    with gzip.open(auth_file, "wt", encoding="utf-8") as f:
        # Compromised events
        f.write("100,U99@DOM1,U99@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n")
        f.write("200,U99@DOM1,U99@DOM1,C2,C3,Kerberos,Network,LogOn,Success\n")
        # Background normal events
        f.write("150,U1@DOM1,U1@DOM1,C1,C5,Kerberos,Network,LogOn,Success\n")
        f.write("250,C999$@DOM1,C999$@DOM1,C999,C999,Kerberos,Batch,LogOn,Success\n")  # machine account

    dev_out = temp_env["interim_dir"] / "lanl_dev_cohort.txt.gz"
    success = create_deterministic_dev_subset(
        manifest_path=temp_env["manifest_path"],
        data_dir=temp_env["raw_dir"],
        output_path=dev_out,
        max_events=100,
        seed=42,
        filter_machine_accounts=True,
    )
    assert success is True
    assert dev_out.exists()

    # Verify both red team events are preserved
    with gzip.open(dev_out, "rt", encoding="utf-8") as f:
        lines = f.readlines()

    assert any("U99@DOM1" in l and "C1,C2" in l for l in lines)
    assert any("U99@DOM1" in l and "C2,C3" in l for l in lines)
    # Verify machine account was filtered out
    assert not any("C999$" in l for l in lines)
