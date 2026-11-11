"""Graph data structures, PyG data conversion, and temporal splitting utilities for TraceWeaver GNNs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch
from torch_geometric.data import Data

from src.graphs.snapshot import TemporalGraphSnapshot


def snapshot_to_pyg_data(snapshot: TemporalGraphSnapshot) -> Data:
    """Convert a TemporalGraphSnapshot into a standard PyTorch Geometric Data object."""
    data = Data(
        x=snapshot.node_features.clone(),
        edge_index=snapshot.edge_index.clone(),
        edge_attr=snapshot.edge_attr.clone(),
        y=snapshot.edge_labels.clone(),
        edge_times=snapshot.edge_times.clone(),
        num_nodes=snapshot.num_nodes,
    )
    # Store metadata attributes
    data.window_name = snapshot.window_name
    data.window_start = snapshot.window_start
    data.window_end = snapshot.window_end
    data.node_to_idx = dict(snapshot.node_to_idx)
    data.idx_to_node = dict(snapshot.idx_to_node)
    return data


def compute_class_pos_weight(labels: torch.Tensor) -> float:
    """Calculate positive class loss weight pos_weight = N_neg / max(1, N_pos)."""
    if labels.numel() == 0:
        return 1.0
    pos_count = (labels > 0.5).sum().item()
    neg_count = (labels <= 0.5).sum().item()
    return float(neg_count / max(1, pos_count))


@dataclass
class TemporalGNNSplits:
    """Encapsulates training, validation, and test graph structures with strict leakage controls.

    Guarantees:
    - train_data: Graph structure and evaluation edges strictly from Days 1-14.
    - val_data: Graph structure and evaluation edges strictly from Days 15-21.
    - test_data: Graph structure and evaluation edges strictly from Days 22-28.
    """
    train_data: Data
    val_data: Data
    test_data: Data
    pos_weight: float
    feature_dim_node: int
    feature_dim_edge: int

    def summary(self) -> Dict[str, Any]:
        return {
            "train_nodes": self.train_data.num_nodes,
            "train_edges": self.train_data.edge_index.size(1),
            "train_positives": int((self.train_data.y > 0.5).sum().item()),
            "val_nodes": self.val_data.num_nodes,
            "val_edges": self.val_data.edge_index.size(1),
            "val_positives": int((self.val_data.y > 0.5).sum().item()),
            "test_nodes": self.test_data.num_nodes,
            "test_edges": self.test_data.edge_index.size(1),
            "test_positives": int((self.test_data.y > 0.5).sum().item()),
            "pos_weight": round(self.pos_weight, 2),
            "node_features": self.feature_dim_node,
            "edge_features": self.feature_dim_edge,
        }

