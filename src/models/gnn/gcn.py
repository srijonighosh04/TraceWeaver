"""Graph Convolutional Network (GCN) edge detector for TraceWeaver.

Implements multi-layer spectral graph convolutions with self-loops, layer normalization,
and an edge-level MLP decoder for lateral-movement classification.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from src.models.gnn.base import BaseEdgeGNN


class GCNEdgeDetector(BaseEdgeGNN):
    """Multi-layer Graph Convolutional Network for edge-level lateral movement detection.

    Node embeddings are updated via spectral convolutions:
        H^(l+1) = sigma( D~^(-1/2) A~ D~^(-1/2) H^(l) W^(l) )
    And edges are decoded via:
        z_e = [h_src || h_dst || e_attr]
        logit_e = EdgeMLP(z_e)
    """

    def __init__(
        self,
        in_node_dim: int = 6,
        in_edge_dim: int = 22,
        hidden_dim: int = 64,
        out_node_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__(
            in_node_dim=in_node_dim,
            in_edge_dim=in_edge_dim,
            hidden_dim=hidden_dim,
            out_node_dim=out_node_dim,
            dropout=dropout,
        )
        self.num_layers = num_layers

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # Layer 1
        self.convs.append(GCNConv(in_node_dim, hidden_dim, add_self_loops=True))
        self.norms.append(nn.LayerNorm(hidden_dim))

        # Intermediate layers if num_layers > 2
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Final layer to out_node_dim
        self.convs.append(GCNConv(hidden_dim, out_node_dim, add_self_loops=True))
        self.norms.append(nn.LayerNorm(out_node_dim))

        # Skip connection projection if input and output dims differ
        self.input_proj = (
            nn.Linear(in_node_dim, out_node_dim)
            if in_node_dim != out_node_dim
            else nn.Identity()
        )

    def encode_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Propagate graph convolutions over node features.

        Args:
            x: Node features [num_nodes, in_node_dim]
            edge_index: Directed graph edges [2, num_edges]
            edge_attr: Optional edge attributes (not used by standard GCN conv)

        Returns:
            Node representations [num_nodes, out_node_dim]
        """
        # If no edges, fall back to self projection
        if edge_index.size(1) == 0:
            return F.relu(self.input_proj(x))

        h = x
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = conv(h, edge_index)
            h = norm(h)
            h = F.relu(h)
            if i < len(self.convs) - 1:
                h = F.dropout(h, p=self.dropout_rate, training=self.training)

        # Residual connection from input projection
        h = h + self.input_proj(x)
        return h

