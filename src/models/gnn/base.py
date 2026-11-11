"""Base class and common components for edge-level Graph Neural Networks in TraceWeaver."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeMLPDecoder(nn.Module):
    """Decodes edge representations from concatenated node embeddings and edge features.

    Given source node embedding h_src, destination node embedding h_dst, and
    edge attribute vector e_attr:
        z_e = [h_src || h_dst || e_attr]
        logit_e = MLP(z_e)
    """

    def __init__(
        self,
        node_embed_dim: int,
        edge_attr_dim: int = 0,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.node_embed_dim = node_embed_dim
        self.edge_attr_dim = edge_attr_dim
        in_dim = 2 * node_embed_dim + edge_attr_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        h_nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode edge representations to scalar logits.

        Args:
            h_nodes: Node embeddings [num_nodes, node_embed_dim]
            edge_index: Directed edge tensor [2, num_edges]
            edge_attr: Optional edge attributes [num_edges, edge_attr_dim]

        Returns:
            Logits tensor of shape [num_edges]
        """
        src, dst = edge_index[0], edge_index[1]
        h_src = h_nodes[src]
        h_dst = h_nodes[dst]

        if edge_attr is not None and self.edge_attr_dim > 0:
            if edge_attr.size(1) != self.edge_attr_dim:
                raise ValueError(
                    f"Expected edge_attr dim {self.edge_attr_dim}, got {edge_attr.size(1)}"
                )
            z = torch.cat([h_src, h_dst, edge_attr], dim=-1)
        else:
            z = torch.cat([h_src, h_dst], dim=-1)

        logits = self.mlp(z).squeeze(-1)
        return logits


class BaseEdgeGNN(nn.Module, abc.ABC):
    """Abstract base class for edge-level GNN architectures for lateral-movement detection."""

    def __init__(
        self,
        in_node_dim: int,
        in_edge_dim: int,
        hidden_dim: int = 64,
        out_node_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_node_dim = in_node_dim
        self.in_edge_dim = in_edge_dim
        self.hidden_dim = hidden_dim
        self.out_node_dim = out_node_dim
        self.dropout_rate = dropout

        self.edge_decoder = EdgeMLPDecoder(
            node_embed_dim=out_node_dim,
            edge_attr_dim=in_edge_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    @abc.abstractmethod
    def encode_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute node representations via message passing.

        Args:
            x: Node features [num_nodes, in_node_dim]
            edge_index: Graph topology [2, num_mp_edges]
            edge_attr: Optional edge attributes for message passing

        Returns:
            Node representations [num_nodes, out_node_dim]
        """
        pass

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        eval_edge_index: Optional[torch.Tensor] = None,
        eval_edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass computing edge classification logits.

        If eval_edge_index is provided, node representations are computed over
        edge_index (message-passing topology), and predictions are evaluated
        specifically on eval_edge_index (evaluation edges), preventing leakage.
        """
        # 1. Message passing to compute node embeddings
        h_nodes = self.encode_nodes(x, edge_index, edge_attr)

        # 2. Decode target edges
        target_edges = eval_edge_index if eval_edge_index is not None else edge_index
        target_attrs = eval_edge_attr if eval_edge_index is not None else edge_attr

        logits = self.edge_decoder(h_nodes, target_edges, target_attrs)
        return logits

    @torch.no_grad()
    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        eval_edge_index: Optional[torch.Tensor] = None,
        eval_edge_attr: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Inference mode computing calibrated sigmoid probabilities."""
        self.eval()
        logits = self.forward(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            eval_edge_index=eval_edge_index,
            eval_edge_attr=eval_edge_attr,
        )
        probs = torch.sigmoid(logits).cpu().numpy()
        return probs

    def count_parameters(self) -> int:
        """Return total number of trainable model parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(self, path: Union[str, Path], meta: Optional[Dict[str, Any]] = None):
        """Save model weights and metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "in_node_dim": self.in_node_dim,
            "in_edge_dim": self.in_edge_dim,
            "hidden_dim": self.hidden_dim,
            "out_node_dim": self.out_node_dim,
            "dropout_rate": self.dropout_rate,
            "meta": meta or {},
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Load model weights from checkpoint."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.load_state_dict(payload["state_dict"])
        return payload.get("meta", {})

