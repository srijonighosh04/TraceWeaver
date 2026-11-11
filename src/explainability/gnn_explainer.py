"""Edge-level Graph Neural Network explainer for TraceWeaver.

Provides computational subgraph extraction, counterfactual edge ablation, continuous
GNNExplainer mask optimization, attention-weight inspection, and gradient-based feature attribution
for edge-level lateral-movement detectors.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph

from src.models.gnn.base import BaseEdgeGNN
from src.models.gnn.gat import GATEdgeDetector


@dataclasses.dataclass
class EdgeGNNExplanation:
    """Encapsulates the attribution outputs and structural context for an edge prediction."""

    target_edge_idx: int
    target_src: int
    target_dst: int
    predicted_prob: float
    subgraph_nodes: np.ndarray
    subgraph_edge_index: np.ndarray
    subgraph_global_edge_indices: np.ndarray
    edge_importance: np.ndarray
    node_feature_importance: Optional[np.ndarray] = None
    edge_feature_importance: Optional[np.ndarray] = None
    attention_weights: Optional[Dict[str, np.ndarray]] = None
    method: str = "counterfactual_ablation"

    def get_top_explanatory_edges(self, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the top-k most influential neighboring edges in the computational graph."""
        order = np.argsort(self.edge_importance)[::-1]
        top_edges = []
        for rank, idx in enumerate(order[:top_k]):
            src_node = int(self.subgraph_edge_index[0, idx])
            dst_node = int(self.subgraph_edge_index[1, idx])
            score = float(self.edge_importance[idx])
            global_idx = int(self.subgraph_global_edge_indices[idx])
            top_edges.append({
                "rank": rank + 1,
                "subgraph_edge_idx": int(idx),
                "global_edge_idx": global_idx,
                "src_node": src_node,
                "dst_node": dst_node,
                "importance_score": score,
            })
        return top_edges


class EdgeGNNExplainer:
    """Explains edge-level GNN predictions through subgraph attribution and feature saliency."""

    def __init__(
        self,
        model: BaseEdgeGNN,
        num_hops: int = 2,
        device: str = "cpu",
    ):
        """Args:
            model: Trained BaseEdgeGNN instance.
            num_hops: Number of message passing layers (computational receptive field).
            device: Computing device ('cpu' or 'cuda').
        """
        self.model = model.to(device)
        self.num_hops = num_hops
        self.device = device
        self.model.eval()

    def explain_edge_counterfactual(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        target_idx: int = 0,
    ) -> EdgeGNNExplanation:
        """Compute exact leave-one-out counterfactual edge attributions on the 2-hop computational subgraph.

        For each neighboring edge e_k in the computational subgraph:
            Delta P_k = P(target | G_comp) - P(target | G_comp \\ {e_k})
        """
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(self.device)

        u_target = int(edge_index[0, target_idx].item())
        v_target = int(edge_index[1, target_idx].item())

        # 1. Extract 2-hop computational subgraph
        subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=[u_target, v_target],
            num_hops=self.num_hops,
            edge_index=edge_index,
            relabel_nodes=True,
        )

        sub_x = x[subset]
        sub_edge_attr = edge_attr[edge_mask] if edge_attr is not None else None
        global_indices = torch.where(edge_mask)[0].cpu().numpy()

        u_local = int(mapping[0].item())
        v_local = int(mapping[1].item())
        eval_edge = torch.tensor([[u_local], [v_local]], device=self.device)
        eval_attr = edge_attr[[target_idx]] if edge_attr is not None else None

        # Baseline prediction on the computational subgraph
        with torch.no_grad():
            base_logit = self.model(
                x=sub_x,
                edge_index=sub_edge_index,
                edge_attr=sub_edge_attr,
                eval_edge_index=eval_edge,
                eval_edge_attr=eval_attr,
            )
            base_prob = float(torch.sigmoid(base_logit).item())

        # 2. Leave-one-out edge ablation over all computational edges
        num_sub_edges = sub_edge_index.size(1)
        edge_importances = np.zeros(num_sub_edges, dtype=float)

        with torch.no_grad():
            for j in range(num_sub_edges):
                # Mask out edge j from message passing topology
                keep_mask = torch.ones(num_sub_edges, dtype=torch.bool, device=self.device)
                keep_mask[j] = False
                ablated_ei = sub_edge_index[:, keep_mask]
                ablated_ea = sub_edge_attr[keep_mask] if sub_edge_attr is not None else None

                ablated_logit = self.model(
                    x=sub_x,
                    edge_index=ablated_ei,
                    edge_attr=ablated_ea,
                    eval_edge_index=eval_edge,
                    eval_edge_attr=eval_attr,
                )
                ablated_prob = float(torch.sigmoid(ablated_logit).item())
                # Impact: positive means edge j increased the malicious score
                edge_importances[j] = base_prob - ablated_prob

        # 3. Feature-level attributions via Gradient x Input
        node_feat_attr, edge_feat_attr = self._compute_feature_attributions(
            sub_x=sub_x,
            sub_edge_index=sub_edge_index,
            sub_edge_attr=sub_edge_attr,
            eval_edge=eval_edge,
            eval_attr=eval_attr,
            u_local=u_local,
            v_local=v_local,
        )

        # 4. Attention weights inspection if model is GAT
        attn_dict = self._extract_attention_weights(sub_x, sub_edge_index)

        return EdgeGNNExplanation(
            target_edge_idx=target_idx,
            target_src=u_target,
            target_dst=v_target,
            predicted_prob=base_prob,
            subgraph_nodes=subset.cpu().numpy(),
            subgraph_edge_index=sub_edge_index.cpu().numpy(),
            subgraph_global_edge_indices=global_indices,
            edge_importance=edge_importances,
            node_feature_importance=node_feat_attr,
            edge_feature_importance=edge_feat_attr,
            attention_weights=attn_dict,
            method="counterfactual_ablation",
        )

    def explain_edge_mask(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        target_idx: int = 0,
        epochs: int = 100,
        lr: float = 0.05,
        sparsity_weight: float = 0.005,
        entropy_weight: float = 0.1,
    ) -> EdgeGNNExplanation:
        """Continuous GNNExplainer mask optimization over the computational subgraph.

        Optimizes soft edge mask parameter z in R^{|E_sub|} minimizing:
            L = -y log sigma(f(M(z))) + alpha_1 ||M(z)||_1 + alpha_2 H(M(z))
        """
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(self.device)

        u_target = int(edge_index[0, target_idx].item())
        v_target = int(edge_index[1, target_idx].item())

        subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=[u_target, v_target],
            num_hops=self.num_hops,
            edge_index=edge_index,
            relabel_nodes=True,
        )

        sub_x = x[subset].detach()
        sub_edge_attr = edge_attr[edge_mask].detach() if edge_attr is not None else None
        global_indices = torch.where(edge_mask)[0].cpu().numpy()

        u_local = int(mapping[0].item())
        v_local = int(mapping[1].item())
        eval_edge = torch.tensor([[u_local], [v_local]], device=self.device)
        eval_attr = edge_attr[[target_idx]].detach() if edge_attr is not None else None

        # Baseline target label/prediction
        with torch.no_grad():
            base_logit = self.model(
                x=sub_x,
                edge_index=sub_edge_index,
                edge_attr=sub_edge_attr,
                eval_edge_index=eval_edge,
                eval_edge_attr=eval_attr,
            )
            base_prob = float(torch.sigmoid(base_logit).item())
            target_label = 1.0 if base_prob >= 0.5 else 0.0

        # Initialize mask parameter
        num_sub_edges = sub_edge_index.size(1)
        z = nn.Parameter(torch.randn(num_sub_edges, device=self.device) * 0.1)
        optimizer = torch.optim.Adam([z], lr=lr)

        for _ in range(epochs):
            optimizer.zero_grad()
            mask = torch.sigmoid(z)

            # Node features scaled by incident edge masks
            # For general message passing, scale input representations by incident mask sum
            inc_src = sub_edge_index[0]
            inc_dst = sub_edge_index[1]
            node_weights = torch.ones(sub_x.size(0), 1, device=self.device)
            # Scatter edge mask weights to nodes
            node_weights = node_weights.scatter_add(0, inc_dst.unsqueeze(-1), mask.unsqueeze(-1))
            norm_node_weights = torch.clamp(node_weights / (torch.max(node_weights) + 1e-6), 0.1, 1.0)

            masked_x = sub_x * norm_node_weights

            logit = self.model(
                x=masked_x,
                edge_index=sub_edge_index,
                edge_attr=sub_edge_attr,
                eval_edge_index=eval_edge,
                eval_edge_attr=eval_attr,
            )
            pred = torch.sigmoid(logit)

            # Binary cross entropy with target label
            target_t = torch.tensor([target_label], device=self.device, dtype=torch.float)
            loss_bce = F.binary_cross_entropy(pred.view(-1), target_t.view(-1))

            # Regularization: sparsity and entropy
            loss_sparsity = torch.mean(mask) * sparsity_weight
            loss_entropy = -torch.mean(mask * torch.log(mask + 1e-8) + (1 - mask) * torch.log(1 - mask + 1e-8)) * entropy_weight

            total_loss = loss_bce + loss_sparsity + loss_entropy
            total_loss.backward()
            optimizer.step()

        final_mask = torch.sigmoid(z).detach().cpu().numpy()

        return EdgeGNNExplanation(
            target_edge_idx=target_idx,
            target_src=u_target,
            target_dst=v_target,
            predicted_prob=base_prob,
            subgraph_nodes=subset.cpu().numpy(),
            subgraph_edge_index=sub_edge_index.cpu().numpy(),
            subgraph_global_edge_indices=global_indices,
            edge_importance=final_mask,
            method="gnn_explainer_mask",
        )

    def _compute_feature_attributions(
        self,
        sub_x: torch.Tensor,
        sub_edge_index: torch.Tensor,
        sub_edge_attr: Optional[torch.Tensor],
        eval_edge: torch.Tensor,
        eval_attr: Optional[torch.Tensor],
        u_local: int,
        v_local: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Compute Gradient x Input feature attributions for target incident nodes and edge."""
        x_req = sub_x.clone().detach().requires_grad_(True)
        ea_req = eval_attr.clone().detach().requires_grad_(True) if eval_attr is not None else None

        logit = self.model(
            x=x_req,
            edge_index=sub_edge_index,
            edge_attr=sub_edge_attr,
            eval_edge_index=eval_edge,
            eval_edge_attr=ea_req,
        )
        prob = torch.sigmoid(logit)
        prob.backward()

        # Node feature attribution (average across source and destination nodes)
        grad_u = x_req.grad[u_local].cpu().numpy()
        val_u = sub_x[u_local].detach().cpu().numpy()
        grad_v = x_req.grad[v_local].cpu().numpy()
        val_v = sub_x[v_local].detach().cpu().numpy()
        node_attr = 0.5 * (grad_u * val_u + grad_v * val_v)

        edge_attr_val = None
        if ea_req is not None and ea_req.grad is not None:
            edge_attr_val = (ea_req.grad[0] * eval_attr[0]).detach().cpu().numpy()

        return node_attr, edge_attr_val

    def _extract_attention_weights(
        self, sub_x: torch.Tensor, sub_edge_index: torch.Tensor
    ) -> Optional[Dict[str, np.ndarray]]:
        """Extract multi-head attention weights if model is a GATEdgeDetector."""
        if not isinstance(self.model, GATEdgeDetector):
            return None

        attns = {}
        try:
            # Layer 1 attention
            _, (_, alpha1) = self.model.conv1(
                sub_x, sub_edge_index, return_attention_weights=True
            )
            attns["conv1_alpha"] = alpha1.detach().cpu().numpy()
        except Exception:
            pass

        return attns if len(attns) > 0 else None
