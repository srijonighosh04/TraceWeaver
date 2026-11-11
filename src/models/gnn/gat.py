"""Graph Attention Network (GAT) edge detector for TraceWeaver.

Implements multi-head masked self-attention over graph neighborhoods with attention dropout,
layer normalization, and an edge-level MLP decoder for lateral-movement classification.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from src.models.gnn.base import BaseEdgeGNN


class GATEdgeDetector(BaseEdgeGNN):
    """Multi-head Graph Attention Network for edge-level lateral movement detection.

    Node embeddings are dynamically weighted via attention:
        alpha_uv = Softmax_v( LeakyReLU( a^T [W h_u || W h_v] ) )
        h_u^(l+1) = sigma( sum_{v in N(u)} alpha_uv W h_v )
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
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__(
            in_node_dim=in_node_dim,
            in_edge_dim=in_edge_dim,
            hidden_dim=hidden_dim,
            out_node_dim=out_node_dim,
            dropout=dropout,
        )
        self.num_heads = num_heads

        # Ensure hidden_dim is divisible by num_heads for multi-head concatenation
        head_dim = max(1, hidden_dim // num_heads)
        actual_hidden = head_dim * num_heads

        # Layer 1: Multi-head attention (outputs actual_hidden via concat)
        self.conv1 = GATConv(
            in_channels=in_node_dim,
            out_channels=head_dim,
            heads=num_heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm1 = nn.LayerNorm(actual_hidden)

        # Layer 2: Single-head attention to out_node_dim
        self.conv2 = GATConv(
            in_channels=actual_hidden,
            out_channels=out_node_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm2 = nn.LayerNorm(out_node_dim)

        # Skip connection from input to output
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
        """Propagate graph attention convolutions over node features.

        Args:
            x: Node features [num_nodes, in_node_dim]
            edge_index: Directed graph edges [2, num_edges]
            edge_attr: Optional edge attributes

        Returns:
            Node representations [num_nodes, out_node_dim]
        """
        if edge_index.size(1) == 0:
            return F.elu(self.input_proj(x))

        # Layer 1
        h1 = self.conv1(x, edge_index)
        h1 = self.norm1(h1)
        h1 = F.elu(h1)
        h1 = F.dropout(h1, p=self.dropout_rate, training=self.training)

        # Layer 2
        h2 = self.conv2(h1, edge_index)
        h2 = self.norm2(h2)
        h2 = F.elu(h2)

        # Residual connection from input
        out = h2 + self.input_proj(x)
        return out

