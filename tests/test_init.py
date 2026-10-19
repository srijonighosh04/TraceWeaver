"""Tests for TraceWeaver project initialization, data contracts, and pipeline components."""

import numpy as np
import pytest
import torch

import src
from src.data.loader import generate_synthetic_auth_events
from src.graphs.builder import build_host_graph
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_auprc,
    compute_auroc,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_fpr_at_recall,
)


def test_package_metadata():
    """Verify package version and metadata initialization."""
    assert hasattr(src, "__version__")
    assert src.__version__ == "0.1.0"


def test_synthetic_data_generation():
    """Verify synthetic auth records generation with deterministic lateral movement injection."""
    records, redteam = generate_synthetic_auth_events(num_events=100, seed=42)
    assert len(records) > 100
    assert len(redteam) == 3
    malicious = [r for r in records if r.is_lateral_movement]
    assert len(malicious) == 3
    # Check that events are chronologically sorted
    times = [r.time for r in records]
    assert times == sorted(times)


def test_graph_snapshot_builder():
    """Verify graph snapshot construction, shapes, and tensor types."""
    records, _ = generate_synthetic_auth_events(num_events=50, seed=42)
    snapshot = build_host_graph(records)

    assert snapshot.num_nodes > 0
    assert snapshot.num_edges == len(records)
    assert snapshot.edge_index.shape == (2, len(records))
    assert snapshot.edge_attr.shape[0] == len(records)
    assert snapshot.edge_labels.shape[0] == len(records)
    assert snapshot.edge_times.shape[0] == len(records)
    assert snapshot.num_malicious_edges > 0
    assert isinstance(snapshot.edge_index, torch.Tensor)
    assert isinstance(snapshot.edge_attr, torch.Tensor)


def test_metrics_evaluation_pipeline():
    """Verify mathematical correctness of specialized cybersecurity metrics."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.05, 0.1, 0.3, 0.9, 0.8, 0.4, 0.1, 0.2])

    auprc = compute_auprc(y_true, y_score)
    auroc = compute_auroc(y_true, y_score)
    assert 0.0 <= auprc <= 1.0
    assert 0.0 <= auroc <= 1.0
    assert auroc > 0.8  # high score on true positives

    p_at_2 = compute_precision_at_k(y_true, y_score, k=2)
    assert p_at_2 == 1.0  # Top 2 scores are both true positives (0.9, 0.8)

    r_at_2 = compute_recall_at_k(y_true, y_score, k=2)
    assert r_at_2 == 1.0  # Both positives captured in top 2

    fpr_95 = compute_fpr_at_recall(y_true, y_score, target_recall=0.95)
    assert 0.0 <= fpr_95 <= 1.0

    all_m = compute_all_metrics(y_true, y_score, k_thresholds=[2, 5], fixed_recall_levels=[0.90])
    assert "auprc" in all_m
    assert "precision_at_2" in all_m
    assert "recall_at_2" in all_m
    assert "fpr_at_90_recall" in all_m
