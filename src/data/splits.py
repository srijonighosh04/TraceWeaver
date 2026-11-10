"""Data partitioning, split manifest generation, and leakage verification for TraceWeaver.

Implements Chronological Temporal Splitting (Protocol 1), Entity-Disjoint Inductive
Partitioning (Protocol 2), and class-imbalance weighting without lookahead leakage.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import numpy as np

from src.data.schema import LabelCategory, ProcessedAuthEvent


@dataclass
class DatasetSplits:
    """Container for partitioned evaluation sets."""
    split_type: str
    train_events: List[ProcessedAuthEvent]
    val_events: List[ProcessedAuthEvent]
    test_events: List[ProcessedAuthEvent]
    inductive_test_events: Optional[List[ProcessedAuthEvent]] = None
    seen_entities: Set[str] = field(default_factory=set)
    unseen_entities: Set[str] = field(default_factory=set)
    random_seed: int = 42
    meta: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        """Produce quantitative summary of split sizes and class distributions."""
        def get_stats(ev_list: List[ProcessedAuthEvent]) -> Dict[str, Any]:
            if not ev_list:
                return {"total": 0, "positives": 0, "ratio": 0.0, "time_range": [0, 0]}
            pos = sum(1 for e in ev_list if e.label_category == LabelCategory.CONFIRMED_LATERAL_MOVEMENT)
            times = [e.time_seconds for e in ev_list]
            return {
                "total": len(ev_list),
                "positives": pos,
                "ratio": float(pos / len(ev_list)),
                "time_range": [min(times), max(times)],
                "day_range": [min(e.day for e in ev_list), max(e.day for e in ev_list)],
            }

        out = {
            "split_type": self.split_type,
            "random_seed": self.random_seed,
            "train": get_stats(self.train_events),
            "val": get_stats(self.val_events),
            "test": get_stats(self.test_events),
        }
        if self.inductive_test_events is not None:
            out["inductive_test"] = get_stats(self.inductive_test_events)
            out["unseen_entities_count"] = len(self.unseen_entities)
            out["seen_entities_count"] = len(self.seen_entities)
        return out


class ChronologicalSplitter:
    """Protocol 1: Enforces strict non-overlapping temporal window splitting.

    Default Cadence (LANL Cyber1):
    - Train: Days 1–14
    - Validation: Days 15–21
    - Test: Days 22–58
    """

    def __init__(
        self,
        train_days: Tuple[int, int] = (1, 14),
        val_days: Tuple[int, int] = (15, 21),
        test_days: Tuple[int, int] = (22, 58),
    ):
        self.train_days = train_days
        self.val_days = val_days
        self.test_days = test_days

    def split(self, events: Iterable[ProcessedAuthEvent]) -> DatasetSplits:
        """Partition preprocessed events chronologically into train, val, and test."""
        train: List[ProcessedAuthEvent] = []
        val: List[ProcessedAuthEvent] = []
        test: List[ProcessedAuthEvent] = []

        for ev in events:
            d = ev.day
            if self.train_days[0] <= d <= self.train_days[1]:
                train.append(ev)
            elif self.val_days[0] <= d <= self.val_days[1]:
                val.append(ev)
            elif self.test_days[0] <= d <= self.test_days[1]:
                test.append(ev)

        return DatasetSplits(
            split_type="chronological_temporal",
            train_events=train,
            val_events=val,
            test_events=test,
            meta={
                "train_days": list(self.train_days),
                "val_days": list(self.val_days),
                "test_days": list(self.test_days),
            },
        )


class InductiveHostSplitter:
    """Protocol 2: Entity-disjoint partitioning for evaluating generalization to unseen hosts."""

    def __init__(
        self,
        unseen_host_fraction: float = 0.2,
        seed: int = 42,
        train_days: Tuple[int, int] = (1, 21),
        test_days: Tuple[int, int] = (22, 58),
    ):
        self.unseen_host_fraction = unseen_host_fraction
        self.seed = seed
        self.train_days = train_days
        self.test_days = test_days

    def split(self, events: Iterable[ProcessedAuthEvent]) -> DatasetSplits:
        """Partition events into seen-host training and held-out inductive test sets."""
        events_list = list(events)

        # 1. Collect all unique computers
        all_hosts: Set[str] = set()
        for ev in events_list:
            all_hosts.add(ev.source_computer)
            all_hosts.add(ev.dest_computer)

        # 2. Deterministic entity partitioning
        sorted_hosts = sorted(all_hosts)
        rng = random.Random(self.seed)
        shuffled = list(sorted_hosts)
        rng.shuffle(shuffled)

        num_unseen = max(1, int(len(shuffled) * self.unseen_host_fraction))
        unseen_hosts = set(shuffled[:num_unseen])
        seen_hosts = set(shuffled[num_unseen:])

        train_events: List[ProcessedAuthEvent] = []
        val_events: List[ProcessedAuthEvent] = []
        transductive_test: List[ProcessedAuthEvent] = []
        inductive_test: List[ProcessedAuthEvent] = []

        for ev in events_list:
            d = ev.day
            has_unseen = (ev.source_computer in unseen_hosts) or (ev.dest_computer in unseen_hosts)

            if d <= self.train_days[1]:
                # Train only contains interactions strictly among seen hosts
                if not has_unseen:
                    if d <= 14:
                        train_events.append(ev)
                    else:
                        val_events.append(ev)
            elif d >= self.test_days[0]:
                if has_unseen:
                    inductive_test.append(ev)
                else:
                    transductive_test.append(ev)

        return DatasetSplits(
            split_type="inductive_host_disjoint",
            train_events=train_events,
            val_events=val_events,
            test_events=transductive_test,
            inductive_test_events=inductive_test,
            seen_entities=seen_hosts,
            unseen_entities=unseen_hosts,
            random_seed=self.seed,
            meta={
                "unseen_fraction": self.unseen_host_fraction,
                "num_seen_hosts": len(seen_hosts),
                "num_unseen_hosts": len(unseen_hosts),
            },
        )


def compute_class_imbalance_weights(
    train_labels: np.ndarray,
) -> Dict[str, Any]:
    """Calculate exact class-imbalance loss weights strictly from training labels."""
    total = len(train_labels)
    if total == 0:
        return {"pos_weight": 1.0, "positive_count": 0, "negative_count": 0}

    positives = int(np.sum(train_labels > 0.5))
    negatives = int(total - positives)

    if positives == 0:
        pos_weight = 1.0
    else:
        pos_weight = float(negatives / positives)

    return {
        "pos_weight": pos_weight,
        "positive_count": positives,
        "negative_count": negatives,
        "imbalance_ratio": float(positives / total) if total > 0 else 0.0,
        "class_weights": {0: 1.0, 1: pos_weight},
    }


def verify_chronological_leakage(splits: DatasetSplits) -> bool:
    """Verify that no temporal lookahead leakage exists across train/val/test partitions.

    Raises AssertionError if leakage is detected.
    """
    if not splits.train_events or not splits.test_events:
        return True

    train_max = max(e.time_seconds for e in splits.train_events)
    test_min = min(e.time_seconds for e in splits.test_events)

    if splits.val_events:
        val_min = min(e.time_seconds for e in splits.val_events)
        val_max = max(e.time_seconds for e in splits.val_events)
        assert train_max < val_min, f"Temporal Leakage! Train max ({train_max}) >= Val min ({val_min})"
        assert val_max < test_min, f"Temporal Leakage! Val max ({val_max}) >= Test min ({test_min})"
    else:
        assert train_max < test_min, f"Temporal Leakage! Train max ({train_max}) >= Test min ({test_min})"

    return True


def verify_inductive_isolation(splits: DatasetSplits) -> bool:
    """Verify that held-out unseen entities do not appear anywhere in training events.

    Raises AssertionError if leakage is detected.
    """
    if not splits.unseen_entities:
        return True

    for ev in splits.train_events:
        assert ev.source_computer not in splits.unseen_entities, (
            f"Inductive Leakage! Unseen host {ev.source_computer} found in training set!"
        )
        assert ev.dest_computer not in splits.unseen_entities, (
            f"Inductive Leakage! Unseen host {ev.dest_computer} found in training set!"
        )

    return True


def save_split_manifest(
    splits: DatasetSplits, output_path: str | Path
) -> None:
    """Export complete partition metadata and verification hashes to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    summary = splits.summary()

    # Generate deterministic fingerprint of split partition
    train_ids = [e.record_id for e in splits.train_events[:1000]]
    test_ids = [e.record_id for e in splits.test_events[:1000]]
    fingerprint = hashlib.sha256(
        ("|".join(train_ids) + "::" + "|".join(test_ids)).encode("utf-8")
    ).hexdigest()

    manifest_data = {
        "manifest_version": "1.0.0",
        "split_summary": summary,
        "verification_fingerprint": fingerprint,
        "unseen_entities": sorted(list(splits.unseen_entities)),
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

