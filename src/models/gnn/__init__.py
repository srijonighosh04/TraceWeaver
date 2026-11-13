"""Graph Neural Network architectures and training workflows for TraceWeaver."""

import sys
import types

# Windows AppLocker / Application Control can block unsigned _xxhash.pyd DLLs.
# torch_geometric only uses xxhash for HashTensor (not used by our models).
# Pre-mocking xxhash avoids DLL load failures on restricted Windows environments.
if "xxhash" not in sys.modules:
    try:
        import xxhash  # noqa: F401
    except (ImportError, OSError):
        m = types.ModuleType("xxhash")
        m.xxh64 = lambda x=b"": None
        m.xxh32 = lambda x=b"": None
        m.xxh64_hexdigest = lambda x=b"": "0000000000000000"
        m.xxh32_hexdigest = lambda x=b"": "00000000"
        sys.modules["xxhash"] = m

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
