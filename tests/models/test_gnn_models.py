"""Unit tests verifying GNN model architectures, tensor dimensions, and training mechanics."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.models.gnn import (
    NeighborhoodBaselineDetector,
    GCNEdgeDetector,
    GATEdgeDetector,
    GraphSAGEEdgeDetector,
    GNNTrainer,
    compute_class_pos_weight,
    snapshot_to_pyg_data,
)


@pytest.fixture
def synthetic_graph():
    """Generates small deterministic graph fixture with 10 nodes and 20 edges."""
    torch.manual_seed(42)
    num_nodes = 10
    num_edges = 20
    in_node_dim = 6
    in_edge_dim = 22

    x = torch.randn((num_nodes, in_node_dim), dtype=torch.float32)
    src = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    dst = torch.randint(0, num_nodes, (num_edges,), dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    edge_attr = torch.randn((num_edges, in_edge_dim), dtype=torch.float32)
    # 2 positive attack edges
    edge_labels = torch.zeros((num_edges,), dtype=torch.float32)
    edge_labels[0] = 1.0
    edge_labels[5] = 1.0

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=edge_labels,
        num_nodes=num_nodes,
    )


@pytest.mark.parametrize(
    "model_cls",
    [NeighborhoodBaselineDetector, GCNEdgeDetector, GATEdgeDetector, GraphSAGEEdgeDetector],
)
def test_tensor_dimensions_and_forward(model_cls, synthetic_graph):
    """Verify forward pass output dimensions and finite values across all models."""
    model = model_cls(
        in_node_dim=6,
        in_edge_dim=22,
        hidden_dim=32,
        out_node_dim=16,
        dropout=0.1,
    )

    # 1. Check node encoding dimensions
    h_nodes = model.encode_nodes(synthetic_graph.x, synthetic_graph.edge_index, synthetic_graph.edge_attr)
    assert h_nodes.shape == (synthetic_graph.num_nodes, 16)
    assert not torch.isnan(h_nodes).any()

    # 2. Check edge decoding / forward pass dimensions
    logits = model(synthetic_graph.x, synthetic_graph.edge_index, synthetic_graph.edge_attr)
    assert logits.shape == (synthetic_graph.edge_index.size(1),)
    assert not torch.isnan(logits).any()


@pytest.mark.parametrize(
    "model_cls",
    [NeighborhoodBaselineDetector, GCNEdgeDetector, GATEdgeDetector, GraphSAGEEdgeDetector],
)
def test_loss_calculation_and_backpropagation(model_cls, synthetic_graph):
    """Verify loss computation with class-weighting and valid gradient backpropagation."""
    torch.manual_seed(42)
    model = model_cls(
        in_node_dim=6,
        in_edge_dim=22,
        hidden_dim=32,
        out_node_dim=16,
    )

    pos_weight = compute_class_pos_weight(synthetic_graph.y)
    assert pos_weight > 1.0

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    logits = model(synthetic_graph.x, synthetic_graph.edge_index, synthetic_graph.edge_attr)
    loss = criterion(logits, synthetic_graph.y)

    assert not torch.isnan(loss)
    assert loss.item() > 0.0

    # Backprop
    loss.backward()

    # Check gradients exist and are finite
    has_grad = False
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has None grad"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} grad has NaN"
            if torch.abs(param.grad).sum() > 0:
                has_grad = True

    assert has_grad, "At least one parameter must have non-zero gradient"


@pytest.mark.parametrize(
    "model_cls",
    [NeighborhoodBaselineDetector, GCNEdgeDetector, GATEdgeDetector, GraphSAGEEdgeDetector],
)
def test_inference_and_predict_proba(model_cls, synthetic_graph):
    """Verify predict_proba outputs valid probability bounds in [0.0, 1.0]."""
    model = model_cls(
        in_node_dim=6,
        in_edge_dim=22,
        hidden_dim=32,
        out_node_dim=16,
    )
    probs = model.predict_proba(
        synthetic_graph.x, synthetic_graph.edge_index, synthetic_graph.edge_attr
    )

    assert isinstance(probs, np.ndarray)
    assert probs.shape == (synthetic_graph.edge_index.size(1),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert not np.isnan(probs).any()


@pytest.mark.parametrize(
    "model_cls",
    [NeighborhoodBaselineDetector, GCNEdgeDetector, GATEdgeDetector, GraphSAGEEdgeDetector],
)
def test_missing_and_isolated_nodes(model_cls):
    """Verify robust operation when graph contains isolated/disconnected nodes."""
    num_nodes = 8
    in_node_dim = 6
    in_edge_dim = 22

    x = torch.randn((num_nodes, in_node_dim))
    # Only 2 edges between node 0 and node 1; nodes 2-7 are completely isolated
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_attr = torch.randn((2, in_edge_dim))

    model = model_cls(
        in_node_dim=in_node_dim,
        in_edge_dim=in_edge_dim,
        hidden_dim=32,
        out_node_dim=16,
    )

    # Node encoding should handle degree-0 nodes without NaNs
    h_nodes = model.encode_nodes(x, edge_index, edge_attr)
    assert h_nodes.shape == (num_nodes, 16)
    assert not torch.isnan(h_nodes).any()

    # Forward logits should compute cleanly
    logits = model(x, edge_index, edge_attr)
    assert logits.shape == (2,)
    assert not torch.isnan(logits).any()


@pytest.mark.parametrize(
    "model_cls",
    [NeighborhoodBaselineDetector, GCNEdgeDetector, GATEdgeDetector, GraphSAGEEdgeDetector],
)
def test_evaluation_edge_masking(model_cls, synthetic_graph):
    """Verify model can compute node embeddings on one topology while evaluating target edges."""
    model = model_cls(
        in_node_dim=6,
        in_edge_dim=22,
        hidden_dim=32,
        out_node_dim=16,
    )

    # Message passing topology (first 15 edges)
    mp_edges = synthetic_graph.edge_index[:, :15]
    mp_attr = synthetic_graph.edge_attr[:15]

    # Evaluation edges (remaining 5 edges)
    eval_edges = synthetic_graph.edge_index[:, 15:]
    eval_attr = synthetic_graph.edge_attr[15:]

    logits = model(
        x=synthetic_graph.x,
        edge_index=mp_edges,
        edge_attr=mp_attr,
        eval_edge_index=eval_edges,
        eval_edge_attr=eval_attr,
    )

    assert logits.shape == (5,)
    assert not torch.isnan(logits).any()


def test_reproducibility():
    """Verify that identical random seed produces identical weights and predictions."""
    torch.manual_seed(12345)
    model1 = GCNEdgeDetector(in_node_dim=6, in_edge_dim=22, hidden_dim=32, out_node_dim=16)

    torch.manual_seed(12345)
    model2 = GCNEdgeDetector(in_node_dim=6, in_edge_dim=22, hidden_dim=32, out_node_dim=16)

    x = torch.randn((5, 6))
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_attr = torch.randn((3, 22))

    p1 = model1.predict_proba(x, edge_index, edge_attr)
    p2 = model2.predict_proba(x, edge_index, edge_attr)

    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-6)


def test_checkpoint_save_and_load(tmp_path, synthetic_graph):
    """Verify saving and restoring model checkpoint."""
    model = GATEdgeDetector(in_node_dim=6, in_edge_dim=22, hidden_dim=32, out_node_dim=16)
    ckpt_path = tmp_path / "gat_checkpoint.pt"

    model.save_checkpoint(ckpt_path, meta={"val_auprc": 0.85})
    assert ckpt_path.exists()

    restored = GATEdgeDetector(in_node_dim=6, in_edge_dim=22, hidden_dim=32, out_node_dim=16)
    meta = restored.load_checkpoint(ckpt_path)

    assert meta["val_auprc"] == 0.85

    p_orig = model.predict_proba(synthetic_graph.x, synthetic_graph.edge_index, synthetic_graph.edge_attr)
    p_restored = restored.predict_proba(synthetic_graph.x, synthetic_graph.edge_index, synthetic_graph.edge_attr)

    np.testing.assert_allclose(p_orig, p_restored, rtol=1e-5, atol=1e-6)

