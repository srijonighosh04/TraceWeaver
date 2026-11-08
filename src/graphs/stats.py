"""Comprehensive graph structural statistics and topological metrics for TraceWeaver."""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Tuple
import networkx as nx
import numpy as np
import torch

from src.graphs.snapshot import TemporalGraphSnapshot


def compute_graph_statistics(snapshot: TemporalGraphSnapshot) -> Dict[str, Any]:
    """Compute rigorous topological, temporal, and label statistics for a graph snapshot."""
    num_nodes = snapshot.num_nodes
    num_edges = snapshot.num_edges

    stats: Dict[str, Any] = {
        "window_name": snapshot.window_name,
        "window_start": snapshot.window_start,
        "window_end": snapshot.window_end,
        "temporal_duration_seconds": max(0, snapshot.window_end - snapshot.window_start),
        "temporal_duration_days": round((snapshot.window_end - snapshot.window_start) / 86400.0, 2),
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "node_types": ["computer"],
        "edge_types": ["auth_event"],
    }

    if num_nodes == 0 or num_edges == 0:
        stats.update({
            "graph_density": 0.0,
            "isolated_nodes_count": num_nodes,
            "duplicate_interactions_count": 0,
            "in_degree": {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "std": 0.0},
            "out_degree": {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "std": 0.0},
            "connected_components": {
                "weakly_connected": 0,
                "strongly_connected": 0,
                "giant_component_nodes": 0,
                "giant_component_fraction": 0.0,
            },
            "label_distribution": {
                "malicious_edges_count": 0,
                "benign_edges_count": 0,
                "imbalance_ratio": 0.0,
            },
        })
        return stats

    # 1. Degree distributions
    in_degrees = np.zeros(num_nodes, dtype=np.int64)
    out_degrees = np.zeros(num_nodes, dtype=np.int64)

    src_arr = snapshot.edge_index[0].cpu().numpy()
    dst_arr = snapshot.edge_index[1].cpu().numpy()

    np.add.at(out_degrees, src_arr, 1)
    np.add.at(in_degrees, dst_arr, 1)

    stats["in_degree"] = {
        "min": int(np.min(in_degrees)),
        "max": int(np.max(in_degrees)),
        "mean": float(np.mean(in_degrees)),
        "median": float(np.median(in_degrees)),
        "std": float(np.std(in_degrees)),
    }
    stats["out_degree"] = {
        "min": int(np.min(out_degrees)),
        "max": int(np.max(out_degrees)),
        "mean": float(np.mean(out_degrees)),
        "median": float(np.median(out_degrees)),
        "std": float(np.std(out_degrees)),
    }

    # Isolated nodes (zero in-degree and zero out-degree)
    isolated_mask = (in_degrees == 0) & (out_degrees == 0)
    stats["isolated_nodes_count"] = int(np.sum(isolated_mask))

    # Graph density: E / (V * (V - 1))
    if num_nodes > 1:
        stats["graph_density"] = float(num_edges / (num_nodes * (num_nodes - 1)))
    else:
        stats["graph_density"] = 0.0

    # 2. Duplicate interactions (repeated parallel edges between exact same ordered pair)
    edge_pairs = collections.Counter(zip(src_arr, dst_arr))
    duplicate_edges = sum(count - 1 for count in edge_pairs.values() if count > 1)
    stats["duplicate_interactions_count"] = duplicate_edges
    stats["unique_host_pairs_count"] = len(edge_pairs)

    # 3. Connected components using NetworkX DiGraph
    nx_digraph = nx.DiGraph()
    nx_digraph.add_nodes_from(range(num_nodes))
    nx_digraph.add_edges_from(zip(src_arr, dst_arr))

    wcc = list(nx.weakly_connected_components(nx_digraph))
    scc = list(nx.strongly_connected_components(nx_digraph))
    giant_comp_size = max(len(c) for c in wcc) if wcc else 0

    stats["connected_components"] = {
        "weakly_connected": len(wcc),
        "strongly_connected": len(scc),
        "giant_component_nodes": giant_comp_size,
        "giant_component_fraction": float(giant_comp_size / num_nodes) if num_nodes > 0 else 0.0,
    }

    # 4. Label distribution
    labels_arr = snapshot.edge_labels.cpu().numpy()
    malicious_count = int(np.sum(labels_arr > 0.5))
    benign_count = int(len(labels_arr) - malicious_count)
    imbalance = (malicious_count / num_edges) if num_edges > 0 else 0.0

    stats["label_distribution"] = {
        "malicious_edges_count": malicious_count,
        "benign_edges_count": benign_count,
        "imbalance_ratio": float(imbalance),
    }

    return stats

