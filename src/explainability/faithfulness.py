"""Faithfulness and stability evaluation framework for explainability methods.

Computes:
1. Fidelity+ (Sufficiency drop): Drop in model confidence when top explanatory elements are masked.
2. Fidelity- (Necessity preservation): Discrepancy when non-explanatory background elements are removed.
3. Stability: Rank correlation and Jaccard similarity of explanations under controlled input perturbations.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.stats import spearmanr
import torch

from src.models.gnn.base import BaseEdgeGNN
from src.explainability.gnn_explainer import EdgeGNNExplainer, EdgeGNNExplanation
from src.explainability.tabular_explainer import TabularExplainer


def _get_tabular_pos_prob(model: Any, X: np.ndarray) -> float:
    """Helper to safely extract the positive-class probability from any tabular model."""
    if hasattr(model, "wrapper_model") and hasattr(model.wrapper_model, "predict_proba"):
        probs = model.wrapper_model.predict_proba(X)
    elif hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
    elif hasattr(model, "raw_estimator") and hasattr(model.raw_estimator, "predict_proba"):
        probs = model.raw_estimator.predict_proba(X)
    else:
        raise ValueError("Model has no valid predict_proba method.")
    probs = np.asarray(probs)
    if probs.ndim == 2 and probs.shape[1] >= 2:
        return float(probs[0, 1])
    elif probs.ndim == 2 and probs.shape[1] == 1:
        return float(probs[0, 0])
    return float(probs.flatten()[0])


def compute_tabular_fidelity(
    explainer: TabularExplainer,
    x: np.ndarray,
    baseline_values: Optional[np.ndarray] = None,
    max_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate Fidelity+ and Fidelity- curves for a tabular instance.

    Args:
        explainer: TabularExplainer instance.
        x: 1D feature array of shape [num_features].
        baseline_values: Optional reference values to replace masked features (defaults to zeros).
        max_k: Maximum number of top features to sequentially ablate.

    Returns:
        Dictionary containing fidelity_plus, fidelity_minus, and auc_fidelity.
    """
    x = x.reshape(1, -1)
    if baseline_values is None:
        baseline_values = np.zeros_like(x)
    else:
        baseline_values = baseline_values.reshape(1, -1)

    # Original probability
    p_orig = _get_tabular_pos_prob(explainer, x)

    # Compute SHAP
    shap_vals = explainer.compute_shap_values(x)[0]
    ranked_indices = np.argsort(np.abs(shap_vals))[::-1]

    fidelity_plus = []
    fidelity_minus = []

    k_range = list(range(1, min(max_k + 1, len(ranked_indices) + 1)))

    for k in k_range:
        top_k_indices = ranked_indices[:k]

        # 1. Fidelity+ (Mask top-k features -> measure drop)
        x_plus = x.copy()
        x_plus[0, top_k_indices] = baseline_values[0, top_k_indices]
        p_plus = _get_tabular_pos_prob(explainer, x_plus)
        drop = p_orig - p_plus
        fidelity_plus.append(drop)

        # 2. Fidelity- (Retain ONLY top-k features, mask rest -> measure deviation from p_orig)
        x_minus = baseline_values.copy()
        x_minus[0, top_k_indices] = x[0, top_k_indices]
        p_minus = _get_tabular_pos_prob(explainer, x_minus)
        dev = abs(p_orig - p_minus)
        fidelity_minus.append(dev)

    auc_fid = float(np.mean(fidelity_plus)) if len(fidelity_plus) > 0 else 0.0

    return {
        "k_range": k_range,
        "p_original": p_orig,
        "fidelity_plus": fidelity_plus,
        "fidelity_minus": fidelity_minus,
        "auc_fidelity_plus": auc_fid,
    }


def compute_gnn_edge_fidelity(
    explainer: EdgeGNNExplainer,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: Optional[torch.Tensor],
    target_idx: int,
    max_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate edge-level Fidelity+ and Fidelity- on GNN computational subgraphs.

    Args:
        explainer: EdgeGNNExplainer instance.
        x: Node feature tensor [N, D_x].
        edge_index: Topology [2, |E|].
        edge_attr: Optional edge attributes [|E|, D_e].
        target_idx: Index of target evaluation edge.
        max_k: Max top edges to mask.

    Returns:
        Dictionary containing fidelity curves.
    """
    explanation = explainer.explain_edge_counterfactual(
        x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=target_idx
    )
    p_orig = explanation.predicted_prob

    # Subgraph data
    sub_x = torch.from_numpy(x.cpu().numpy()[explanation.subgraph_nodes]).to(explainer.device)
    sub_ei = torch.from_numpy(explanation.subgraph_edge_index).to(explainer.device)
    sub_ea = None
    if edge_attr is not None:
        sub_ea = torch.from_numpy(
            edge_attr.cpu().numpy()[explanation.subgraph_global_edge_indices]
        ).to(explainer.device)

    # Target edge coordinates in subgraph
    # Locate where global index == target_idx
    matches = np.where(explanation.subgraph_global_edge_indices == target_idx)[0]
    if len(matches) > 0:
        target_local_idx = matches[0]
        u_local = int(sub_ei[0, target_local_idx].item())
        v_local = int(sub_ei[1, target_local_idx].item())
    else:
        u_local = int(explanation.target_src)
        v_local = int(explanation.target_dst)

    eval_edge = torch.tensor([[u_local], [v_local]], device=explainer.device)
    eval_attr = edge_attr[[target_idx]].to(explainer.device) if edge_attr is not None else None

    # Rank edges in subgraph by importance (excluding the target evaluation edge itself)
    num_edges = sub_ei.size(1)
    edge_scores = explanation.edge_importance.copy()
    if len(matches) > 0:
        edge_scores[target_local_idx] = -1e9  # Do not mask the evaluation target itself in neighbor ablation

    ranked_sub_edges = np.argsort(edge_scores)[::-1]
    valid_ranked = [idx for idx in ranked_sub_edges if edge_scores[idx] > -1e8]

    k_range = list(range(1, min(max_k + 1, len(valid_ranked) + 1)))
    fidelity_plus = []
    fidelity_minus = []

    explainer.model.eval()
    with torch.no_grad():
        for k in k_range:
            top_k_edges = set(valid_ranked[:k])

            # 1. Fidelity+ : remove top-k edges from computational subgraph
            keep_plus = [j for j in range(num_edges) if j not in top_k_edges]
            if len(keep_plus) > 0:
                sub_ei_plus = sub_ei[:, keep_plus]
                sub_ea_plus = sub_ea[keep_plus] if sub_ea is not None else None
                logit_plus = explainer.model(
                    x=sub_x,
                    edge_index=sub_ei_plus,
                    edge_attr=sub_ea_plus,
                    eval_edge_index=eval_edge,
                    eval_edge_attr=eval_attr,
                )
                p_plus = float(torch.sigmoid(logit_plus).item())
            else:
                p_plus = 0.5  # Neutral fallback if all edges removed

            fidelity_plus.append(p_orig - p_plus)

            # 2. Fidelity- : retain ONLY top-k edges (plus target edge)
            keep_minus = list(top_k_edges)
            if len(matches) > 0 and target_local_idx not in keep_minus:
                keep_minus.append(target_local_idx)

            sub_ei_minus = sub_ei[:, keep_minus]
            sub_ea_minus = sub_ea[keep_minus] if sub_ea is not None else None
            logit_minus = explainer.model(
                x=sub_x,
                edge_index=sub_ei_minus,
                edge_attr=sub_ea_minus,
                eval_edge_index=eval_edge,
                eval_edge_attr=eval_attr,
            )
            p_minus = float(torch.sigmoid(logit_minus).item())
            fidelity_minus.append(abs(p_orig - p_minus))

    auc_fid = float(np.mean(fidelity_plus)) if len(fidelity_plus) > 0 else 0.0

    return {
        "k_range": k_range,
        "p_original": p_orig,
        "fidelity_plus": fidelity_plus,
        "fidelity_minus": fidelity_minus,
        "auc_fidelity_plus": auc_fid,
    }


def compute_tabular_stability(
    explainer: TabularExplainer,
    x: np.ndarray,
    noise_scale: float = 0.05,
    n_trials: int = 5,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Measure explanation stability under small continuous feature perturbation."""
    rng = np.random.RandomState(random_seed)
    x_2d = x.reshape(1, -1)
    base_shap = explainer.compute_shap_values(x_2d)[0]

    correlations = []
    top_3_jaccards = []

    for _ in range(n_trials):
        noise = rng.normal(0.0, noise_scale, size=x_2d.shape)
        x_noisy = x_2d + noise
        noisy_shap = explainer.compute_shap_values(x_noisy)[0]

        # Spearman rank correlation
        rho, _ = spearmanr(base_shap, noisy_shap)
        if not np.isnan(rho):
            correlations.append(float(rho))

        # Top-3 feature overlap (Jaccard similarity)
        top_base = set(np.argsort(np.abs(base_shap))[-3:])
        top_noisy = set(np.argsort(np.abs(noisy_shap))[-3:])
        jaccard = len(top_base & top_noisy) / max(1, len(top_base | top_noisy))
        top_3_jaccards.append(jaccard)

    return {
        "mean_spearman_rho": float(np.mean(correlations)) if correlations else 1.0,
        "std_spearman_rho": float(np.std(correlations)) if correlations else 0.0,
        "mean_top3_jaccard": float(np.mean(top_3_jaccards)) if top_3_jaccards else 1.0,
    }


def compute_gnn_stability(
    explainer: EdgeGNNExplainer,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: Optional[torch.Tensor],
    target_idx: int,
    n_trials: int = 3,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Measure GNN edge attribution stability when minor benign decoy edges are added to background."""
    rng = np.random.RandomState(random_seed)
    base_exp = explainer.explain_edge_counterfactual(
        x=x, edge_index=edge_index, edge_attr=edge_attr, target_idx=target_idx
    )
    base_sub_edges = set(base_exp.subgraph_global_edge_indices)
    base_scores = base_exp.edge_importance

    correlations = []
    num_nodes = x.size(0)

    for _ in range(n_trials):
        # Inject 2 random decoy background edges away from target endpoints
        decoy_u = rng.randint(0, num_nodes)
        decoy_v = rng.randint(0, num_nodes)
        decoy_edge = torch.tensor([[decoy_u, decoy_v], [decoy_v, decoy_u]], device=x.device)
        pert_ei = torch.cat([edge_index, decoy_edge], dim=1)

        pert_ea = None
        if edge_attr is not None:
            decoy_attr = edge_attr[:2].clone()
            pert_ea = torch.cat([edge_attr, decoy_attr], dim=0)

        pert_exp = explainer.explain_edge_counterfactual(
            x=x, edge_index=pert_ei, edge_attr=pert_ea, target_idx=target_idx
        )

        # Compute rank correlation over overlapping edges
        pert_global = pert_exp.subgraph_global_edge_indices
        common_edges = list(base_sub_edges.intersection(set(pert_global)))

        if len(common_edges) >= 3:
            base_map = {base_exp.subgraph_global_edge_indices[i]: base_exp.edge_importance[i] for i in range(len(base_exp.subgraph_global_edge_indices))}
            pert_map = {pert_exp.subgraph_global_edge_indices[i]: pert_exp.edge_importance[i] for i in range(len(pert_exp.subgraph_global_edge_indices))}

            vec_base = [base_map[e] for e in common_edges]
            vec_pert = [pert_map[e] for e in common_edges]

            rho, _ = spearmanr(vec_base, vec_pert)
            if not np.isnan(rho):
                correlations.append(float(rho))

    return {
        "mean_spearman_rho": float(np.mean(correlations)) if correlations else 1.0,
        "std_spearman_rho": float(np.std(correlations)) if correlations else 0.0,
    }
