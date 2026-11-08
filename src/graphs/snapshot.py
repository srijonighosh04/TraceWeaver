"""Data structures and representations for temporal and heterogeneous graphs in TraceWeaver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import torch


@dataclass
class TemporalGraphSnapshot:
    """Represents a dynamic host-interaction graph snapshot over a defined time window.

    Pure PyTorch tensor implementation aligned with PyTorch Geometric conventions
    without requiring external C++ compiled dependencies.
    """
    # Node index mapping: computer_id -> integer index
    node_to_idx: Dict[str, int]
    idx_to_node: Dict[int, str]

    # Graph connectivity and attributes (PyG standard tensor shapes)
    edge_index: torch.Tensor          # Shape: [2, num_edges] (source_idx, dest_idx)
    edge_attr: torch.Tensor           # Shape: [num_edges, num_edge_features]
    edge_labels: torch.Tensor         # Shape: [num_edges] (1.0 = Lateral Movement, 0.0 = Benign)
    edge_times: torch.Tensor          # Shape: [num_edges] (Integer seconds)
    node_features: torch.Tensor       # Shape: [num_nodes, num_node_features]

    # Temporal window metadata
    window_start: int
    window_end: int
    window_name: str = "daily_snapshot"

    # Provenance tracking
    edge_record_ids: List[str] = field(default_factory=list)
    label_categories: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.node_to_idx)

    @property
    def num_edges(self) -> int:
        return self.edge_index.size(1) if self.edge_index.numel() > 0 else 0

    @property
    def num_malicious_edges(self) -> int:
        return int((self.edge_labels > 0.5).sum().item()) if self.edge_labels.numel() > 0 else 0

    @property
    def num_features(self) -> int:
        return self.node_features.size(1) if self.node_features.numel() > 0 else 0

    @property
    def num_edge_features(self) -> int:
        return self.edge_attr.size(1) if self.edge_attr.numel() > 0 else 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert snapshot summary to dictionary."""
        return {
            "window_name": self.window_name,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "num_malicious_edges": self.num_malicious_edges,
            "num_node_features": self.num_features,
            "num_edge_features": self.num_edge_features,
        }


@dataclass
class HeteroGraphSnapshot:
    """Represents a heterogeneous graph snapshot with distinct User and Computer node sets.

    Used for scientific ablation studies comparing bipartite message passing
    against homogeneous edge-attributed host graphs.
    """
    user_to_idx: Dict[str, int]
    comp_to_idx: Dict[str, int]

    # Edge indices by relational type: [2, E_rel]
    edge_index_user_source: torch.Tensor    # (user -> source_computer)
    edge_index_user_dest: torch.Tensor      # (user -> dest_computer)
    edge_index_host_host: torch.Tensor      # (source_computer -> dest_computer)

    # Edge attributes and labels
    host_edge_attr: torch.Tensor
    host_edge_labels: torch.Tensor
    host_edge_times: torch.Tensor

    # Node features
    user_features: torch.Tensor
    comp_features: torch.Tensor

    window_start: int
    window_end: int
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_users(self) -> int:
        return len(self.user_to_idx)

    @property
    def num_computers(self) -> int:
        return len(self.comp_to_idx)

    @property
    def num_edges(self) -> int:
        e1 = self.edge_index_user_source.size(1) if self.edge_index_user_source.numel() > 0 else 0
        e2 = self.edge_index_user_dest.size(1) if self.edge_index_user_dest.numel() > 0 else 0
        e3 = self.edge_index_host_host.size(1) if self.edge_index_host_host.numel() > 0 else 0
        return e1 + e2 + e3

