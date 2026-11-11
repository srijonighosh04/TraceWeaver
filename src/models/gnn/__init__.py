"""Graph Neural Network architectures and training workflows for TraceWeaver."""

from src.models.gnn.base import BaseEdgeGNN, EdgeMLPDecoder
from src.models.gnn.neighborhood_baseline import NeighborhoodBaselineDetector
from src.models.gnn.gcn import GCNEdgeDetector
from src.models.gnn.gat import GATEdgeDetector
from src.models.gnn.sage import GraphSAGEEdgeDetector
from src.models.gnn.dataset import (
    TemporalGNNSplits,
    compute_class_pos_weight,
    snapshot_to_pyg_data,
)
from src.models.gnn.trainer import GNNTrainer

__all__ = [
    "BaseEdgeGNN",
    "EdgeMLPDecoder",
    "NeighborhoodBaselineDetector",
    "GCNEdgeDetector",
    "GATEdgeDetector",
    "GraphSAGEEdgeDetector",
    "TemporalGNNSplits",
    "compute_class_pos_weight",
    "snapshot_to_pyg_data",
    "GNNTrainer",
]
