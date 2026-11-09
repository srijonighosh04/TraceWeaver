"""Unit tests for data partitioning, leakage prevention, and split manifests."""

import json
from pathlib import Path
import pytest
import numpy as np

from src.data.schema import LabelCategory, ProcessedAuthEvent
from src.data.splits import (
    DatasetSplits,
    ChronologicalSplitter,
    InductiveHostSplitter,
    compute_class_imbalance_weights,
    verify_chronological_leakage,
    verify_inductive_isolation,
    save_split_manifest,
)


def make_test_event(time_sec: int, src: str, dst: str, is_mal: bool = False) -> ProcessedAuthEvent:
    """Helper to generate mock processed authentication events."""
    day = (time_sec - 1) // 86400 + 1
    cat = LabelCategory.CONFIRMED_LATERAL_MOVEMENT if is_mal else LabelCategory.BENIGN
    return ProcessedAuthEvent(
        record_id=f"test:{time_sec}:{src}:{dst}",
        line_number=1,
        source_file="test_auth.txt.gz",
        time_seconds=time_sec,
        day=day,
        hour_of_day=((time_sec - 1) % 86400) // 3600,
        minute_of_day=((time_sec - 1) % 86400) // 60,
        second_of_day=(time_sec - 1) % 86400,
        source_user="U1@DOM1",
        dest_user="U1@DOM1",
        source_computer=src,
        dest_computer=dst,
        is_cross_host=(src != dst),
        is_machine_account=False,
        auth_type="Kerberos",
        logon_type="Network",
        auth_orientation="LogOn",
        logon_result="Success",
        label_category=cat,
        is_lateral_movement=is_mal,
        binary_label=1 if is_mal else 0,
    )


def test_chronological_splitting():
    """Verify clean partitioning across Day 1-14 (Train), Day 15-21 (Val), Day 22-58 (Test)."""
    # Event in Day 5
    ev_train = make_test_event(time_sec=5 * 86400, src="C1", dst="C2")
    # Event in Day 18
    ev_val = make_test_event(time_sec=18 * 86400, src="C1", dst="C2")
    # Event in Day 30
    ev_test = make_test_event(time_sec=30 * 86400, src="C1", dst="C2")

    splitter = ChronologicalSplitter(train_days=(1, 14), val_days=(15, 21), test_days=(22, 58))
    splits = splitter.split([ev_train, ev_val, ev_test])

    assert len(splits.train_events) == 1
    assert len(splits.val_events) == 1
    assert len(splits.test_events) == 1
    assert splits.train_events[0].day == 5
    assert splits.val_events[0].day == 18
    assert splits.test_events[0].day == 30


def test_chronological_leakage_detection():
    """Verify that temporal lookahead leakage is detected and raises AssertionError."""
    # Good chronological sequence
    good_train = [make_test_event(100, "C1", "C2")]
    good_val = [make_test_event(200, "C1", "C2")]
    good_test = [make_test_event(300, "C1", "C2")]

    splits_good = DatasetSplits("test", good_train, good_val, good_test)
    assert verify_chronological_leakage(splits_good) is True

    # Corrupted lookahead sequence (Train event has higher timestamp than Val event)
    leaky_train = [make_test_event(500, "C1", "C2")]
    leaky_val = [make_test_event(200, "C1", "C2")]
    leaky_test = [make_test_event(600, "C1", "C2")]

    splits_bad = DatasetSplits("test", leaky_train, leaky_val, leaky_test)
    with pytest.raises(AssertionError, match="Temporal Leakage"):
        verify_chronological_leakage(splits_bad)


def test_inductive_host_splitting():
    """Verify entity-disjoint inductive partitioning isolates held-out hosts."""
    hosts = [f"C{i}" for i in range(1, 11)]  # 10 hosts
    events = []
    # Day 5 events (Train window)
    for i in range(len(hosts) - 1):
        events.append(make_test_event(5 * 86400, hosts[i], hosts[i + 1]))

    # Day 30 events (Test window)
    for i in range(len(hosts) - 1):
        events.append(make_test_event(30 * 86400, hosts[i], hosts[i + 1]))

    splitter = InductiveHostSplitter(unseen_host_fraction=0.2, seed=42)
    splits = splitter.split(events)

    assert len(splits.unseen_entities) == 2  # 20% of 10
    assert len(splits.seen_entities) == 8

    # Verify no training event touches unseen entities
    assert verify_inductive_isolation(splits) is True

    # Verify inductive test contains events touching unseen entities
    assert splits.inductive_test_events is not None
    assert len(splits.inductive_test_events) > 0


def test_class_imbalance_weight_calculation():
    """Verify exact calculation of positive class loss weights."""
    labels = np.array([0, 0, 0, 0, 1])  # 4 negatives, 1 positive
    weights = compute_class_imbalance_weights(labels)

    assert weights["positive_count"] == 1
    assert weights["negative_count"] == 4
    assert weights["pos_weight"] == 4.0
    assert weights["imbalance_ratio"] == 0.2


def test_save_split_manifest(tmp_path):
    """Verify serialization of split manifest to JSON."""
    ev_train = make_test_event(100, "C1", "C2")
    ev_val = make_test_event(200, "C1", "C2")
    ev_test = make_test_event(300, "C1", "C2", is_mal=True)

    splits = DatasetSplits("chronological_temporal", [ev_train], [ev_val], [ev_test])
    manifest_path = tmp_path / "test_split_manifest.json"

    save_split_manifest(splits, manifest_path)
    assert manifest_path.exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["manifest_version"] == "1.0.0"
    assert data["split_summary"]["test"]["positives"] == 1
    assert "verification_fingerprint" in data
