"""Explainability and attribution module for TraceWeaver.

Provides:
- TabularExplainer: Tree feature importances, permutation importance, and SHAP attributions.
- EdgeGNNExplainer: Subgraph extraction, counterfactual edge ablation, and GNNExplainer masks.
- compute_tabular_fidelity / compute_gnn_edge_fidelity: Faithfulness evaluation (Fidelity+, Fidelity-).
- compute_tabular_stability / compute_gnn_stability: Stability analysis under controlled perturbation.
"""

from src.explainability.tabular_explainer import TabularExplainer
from src.explainability.gnn_explainer import EdgeGNNExplainer, EdgeGNNExplanation
from src.explainability.faithfulness import (
    compute_tabular_fidelity,
    compute_gnn_edge_fidelity,
    compute_tabular_stability,
    compute_gnn_stability,
)

__all__ = [
    "TabularExplainer",
    "EdgeGNNExplainer",
    "EdgeGNNExplanation",
    "compute_tabular_fidelity",
    "compute_gnn_edge_fidelity",
    "compute_tabular_stability",
    "compute_gnn_stability",
]

