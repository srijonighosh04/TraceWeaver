"""Graph construction and snapshot representations for lateral movement detection."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch
from src.data.loader import AuthRecord


@dataclass
class GraphSnapshot:
    """Represents a graph snapshot over a temporal evaluation window.

    Attributes:
        nodes: Mapping from node identifier string to integer index.
        node_types: Mapping from node identifier to node type ('computer', 'user').
        edge_index: LongTensor of shape [2, num_edges] indicating (source, destination).
        edge_attr: FloatTensor of shape [num_edges, num_features].
        edge_labels: FloatTensor of shape [num_edges] (1.0 for lateral movement, 0.0 benign).
        edge_times: LongTensor of shape [num_edges] storing event timestamps.
        meta: Auxiliary metadata dictionary.
    """
    nodes: Dict[str, int]
    node_types: Dict[str, str]
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    edge_labels: torch.Tensor
    edge_times: torch.Tensor
    meta: Dict[str, int] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return self.edge_index.size(1) if self.edge_index.numel() > 0 else 0

    @property
    def num_malicious_edges(self) -> int:
        return int((self.edge_labels > 0.5).sum().item())


def build_host_graph(records: List[AuthRecord]) -> GraphSnapshot:
    """Build a host-to-host interaction graph from authentication records.

    Nodes: Unique computers involved as source or destination.
    Edges: Directed authentication events between source and destination hosts.
    Edge attributes: One-hot encoded logon_type, auth_type, orientation, result.
    Edge labels: 1.0 if event is marked as lateral movement, 0.0 otherwise.
    """
    node_to_idx: Dict[str, int] = {}
    node_types: Dict[str, str] = {}

    def get_or_add_host(host_id: str) -> int:
        if host_id not in node_to_idx:
            idx = len(node_to_idx)
            node_to_idx[host_id] = idx
            node_types[host_id] = "computer"
        return node_to_idx[host_id]

    # Predefined categorical feature mappings
    auth_types = ["Kerberos", "NTLM", "Negotiate", "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0", "?"]
    logon_types = ["Interactive", "Network", "Batch", "Service", "Unlock", "NetworkCleartext"]

    src_indices: List[int] = []
    dst_indices: List[int] = []
    features_list: List[List[float]] = []
    labels_list: List[float] = []
    times_list: List[int] = []

    for r in records:
        src_idx = get_or_add_host(r.source_computer)
        dst_idx = get_or_add_host(r.dest_computer)

        src_indices.append(src_idx)
        dst_indices.append(dst_idx)
        times_list.append(r.time)
        labels_list.append(1.0 if r.is_lateral_movement else 0.0)

        # Build feature vector:
        # [auth_type one-hot, logon_type one-hot, is_logon, is_success, is_cross_host]
        feat = [1.0 if r.auth_type == at else 0.0 for at in auth_types]
        feat.extend([1.0 if r.logon_type == lt else 0.0 for lt in logon_types])
        feat.append(1.0 if r.auth_orientation.lower() == "logon" else 0.0)
        feat.append(1.0 if r.logon_result.lower() == "success" else 0.0)
        feat.append(1.0 if r.source_computer != r.dest_computer else 0.0)

        features_list.append(feat)

    if src_indices:
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        edge_attr = torch.tensor(features_list, dtype=torch.float32)
        edge_labels = torch.tensor(labels_list, dtype=torch.float32)
        edge_times = torch.tensor(times_list, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(auth_types) + len(logon_types) + 3), dtype=torch.float32)
        edge_labels = torch.empty((0,), dtype=torch.float32)
        edge_times = torch.empty((0,), dtype=torch.long)

    return GraphSnapshot(
        nodes=node_to_idx,
        node_types=node_types,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_labels=edge_labels,
        edge_times=edge_times,
        meta={"total_records": len(records)},
    )
