"""Unit tests for the explainability module."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
import torch

from src.data.features import FEATURE_NAMES
from src.explainability.tabular_explainer import TabularExplainer
from src.explainability.gnn_explainer import EdgeGNNExplainer, EdgeGNNExplanation
from src.explainability.faithfulness import (
    compute_tabular_fidelity,
    compute_gnn_edge_fidelity,
    compute_tabular_stability,
    compute_gnn_stability,
)
from src.models.gnn.gcn import GCNEdgeDetector
from src.models.gnn.gat import GATEdgeDetector


@pytest.fixture
def mock_tabular_data():
    """Create synthetic tabular data with known ground-truth correlation."""
    rng = np.random.RandomState(42)
    N = 100
    D = len(FEATURE_NAMES)
    X = rng.randn(N, D)
    # Feature 0 and feature 13 (is_success) strongly determine label
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 13] + 0.5 * rng.randn(N)
    y = (logits > 0).astype(int)
    return X, y


@pytest.fixture
def mock_graph_data():
    """Create a minimal graph with known edge connections."""
    num_nodes = 8
    in_node_dim = 6
    in_edge_dim = 22

    torch.manual_seed(42)
    x = torch.randn(num_nodes, in_node_dim)
    # Directed ring plus cross-links
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 5, 0, 2, 4],
        [1, 2, 3, 4, 5, 0, 3, 5, 1],
    ], dtype=torch.long)
    edge_attr = torch.randn(edge_index.size(1), in_edge_dim)
    return x, edge_index, edge_attr


def test_tabular_global_importance(mock_tabular_data):
    """Test global feature importance extraction from Random Forest."""
    X, y = mock_tabular_data
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    explainer = TabularExplainer(rf, feature_names=FEATURE_NAMES)

    df_imp = explainer.get_global_feature_importance()
    assert len(df_imp) == len(FEATURE_NAMES)
    assert "feature" in df_imp.columns
    assert "importance" in df_imp.columns
    assert "importance_pct" in df_imp.columns
    assert np.isclose(df_imp["importance_pct"].sum(), 100.0, atol=1e-3)
    # Ensure descending sort
    assert df_imp["importance"].iloc[0] >= df_imp["importance"].iloc[-1]


def test_tabular_instance_shap(mock_tabular_data):
    """Test local instance SHAP attribution."""
    X, y = mock_tabular_data
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    explainer = TabularExplainer(rf, feature_names=FEATURE_NAMES, background_data=X[:20])

    exp = explainer.explain_instance(X[0], top_k=3)
    assert "shap_values" in exp
    assert len(exp["shap_values"]) == len(FEATURE_NAMES)
    assert len(exp["top_positive_features"]) <= 3
    assert len(exp["top_negative_features"]) <= 3


def test_tabular_fidelity_and_stability(mock_tabular_data):
    """Test tabular fidelity and perturbation stability calculations."""
    X, y = mock_tabular_data
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    explainer = TabularExplainer(rf, feature_names=FEATURE_NAMES)

    fid = compute_tabular_fidelity(explainer, X[0], max_k=3)
    assert "fidelity_plus" in fid
    assert "fidelity_minus" in fid
    assert len(fid["fidelity_plus"]) == 3

    stab = compute_tabular_stability(explainer, X[0], noise_scale=0.01, n_trials=3)
    assert "mean_spearman_rho" in stab
    assert -1.0 <= stab["mean_spearman_rho"] <= 1.0


def test_gnn_edge_counterfactual_explanation(mock_graph_data):
    """Test GNN counterfactual edge ablation explanation."""
    x, edge_index, edge_attr = mock_graph_data
    model = GCNEdgeDetector(in_node_dim=x.size(1), in_edge_dim=edge_attr.size(1), hidden_dim=16, out_node_dim=8)
    explainer = EdgeGNNExplainer(model, num_hops=2)

    exp = explainer.explain_edge_counterfactual(x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=0)
    assert isinstance(exp, EdgeGNNExplanation)
    assert exp.target_edge_idx == 0
    assert 0.0 <= exp.predicted_prob <= 1.0
    assert len(exp.edge_importance) == exp.subgraph_edge_index.shape[1]

    top_edges = exp.get_top_explanatory_edges(top_k=2)
    assert len(top_edges) <= 2
    assert "global_edge_idx" in top_edges[0]
    assert "importance_score" in top_edges[0]


def test_gat_attention_weights_extraction(mock_graph_data):
    """Test GAT attention weights inspection within explanation."""
    x, edge_index, edge_attr = mock_graph_data
    model = GATEdgeDetector(in_node_dim=x.size(1), in_edge_dim=edge_attr.size(1), hidden_dim=16, out_node_dim=8, num_heads=2)
    explainer = EdgeGNNExplainer(model, num_hops=2)

    exp = explainer.explain_edge_counterfactual(x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=1)
    assert exp.attention_weights is not None
    assert "conv1_alpha" in exp.attention_weights


def test_gnn_edge_mask_optimization(mock_graph_data):
    """Test continuous GNNExplainer mask optimization."""
    x, edge_index, edge_attr = mock_graph_data
    model = GCNEdgeDetector(in_node_dim=x.size(1), in_edge_dim=edge_attr.size(1), hidden_dim=16, out_node_dim=8)
    explainer = EdgeGNNExplainer(model, num_hops=2)

    exp = explainer.explain_edge_mask(x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=0, epochs=10)
    assert exp.method == "gnn_explainer_mask"
    assert len(exp.edge_importance) == exp.subgraph_edge_index.shape[1]
    # Mask weights must be in [0, 1]
    assert np.all(exp.edge_importance >= 0.0) and np.all(exp.edge_importance <= 1.0)


def test_gnn_fidelity_and_stability(mock_graph_data):
    """Test GNN fidelity curves and decoy perturbation stability."""
    x, edge_index, edge_attr = mock_graph_data
    model = GCNEdgeDetector(in_node_dim=x.size(1), in_edge_dim=edge_attr.size(1), hidden_dim=16, out_node_dim=8)
    explainer = EdgeGNNExplainer(model, num_hops=2)

    fid = compute_gnn_edge_fidelity(explainer, x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=0, max_k=2)
    assert "fidelity_plus" in fid
    assert "fidelity_minus" in fid

    stab = compute_gnn_stability(explainer, x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=0, n_trials=2)
    assert "mean_spearman_rho" in stab

