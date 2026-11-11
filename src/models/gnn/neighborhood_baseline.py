"""Simple 1-hop Neighborhood Aggregation Graph Baseline for TraceWeaver.

Isolates whether sophisticated multi-hop convolutions (GCN) or attention (GAT)
provide measurable detection advantage over simple local neighbor pooling.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.gnn.base import BaseEdgeGNN


class NeighborhoodBaselineDetector(BaseEdgeGNN):
    """Simple graph-based baseline computing mean 1-hop neighborhood features.

    For node u:
        m_u = mean_{v in N_in(u)} (x_v)
        h_u = MLP([x_u || m_u])
    Then decodes edge predictions using EdgeMLPDecoder.
    """

    def __init__(
        self,
        in_node_dim: int = 6,
        in_edge_dim: int = 22,
        hidden_dim: int = 64,
        out_node_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__(
            in_node_dim=in_node_dim,
            in_edge_dim=in_edge_dim,
            hidden_dim=hidden_dim,
            out_node_dim=out_node_dim,
            dropout=dropout,
        )

        # Node projection taking [x_u || neighbor_mean]
        self.node_projector = nn.Sequential(
            nn.Linear(2 * in_node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_node_dim),
            nn.LayerNorm(out_node_dim),
            nn.ReLU(),
        )

    def encode_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute node representations via 1-hop mean neighborhood aggregation.

        Args:
            x: Node features [num_nodes, in_node_dim]
            edge_index: Directed edge indices [2, num_edges] (src, dst)
            edge_attr: Optional edge attributes (not used in neighbor pooling)

        Returns:
            Node representations [num_nodes, out_node_dim]
        """
        num_nodes = x.size(0)
        device = x.device

        # If graph has no edges, neighbor aggregation defaults to zeros
        if edge_index.size(1) == 0:
            neigh_mean = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]

            # Inbound neighbor feature sum: accumulate x[src] at dst positions
            neigh_sum = torch.zeros((num_nodes, self.in_node_dim), device=device, dtype=x.dtype)
            neigh_sum.index_add_(0, dst, x[src])

            # Inbound degree count
            in_degrees = torch.zeros((num_nodes, 1), device=device, dtype=x.dtype)
            ones = torch.ones((edge_index.size(1), 1), device=device, dtype=x.dtype)
            in_degrees.index_add_(0, dst, ones)

            # Avoid division by zero for isolated nodes
            in_degrees_clamped = torch.clamp(in_degrees, min=1.0)
            neigh_mean = neigh_sum / in_degrees_clamped

            # Zero out neighbor mean for truly isolated nodes (degree == 0)
            isolated_mask = (in_degrees == 0).expand(-1, self.in_node_dim)
            neigh_mean = neigh_mean.masked_fill(isolated_mask, 0.0)

        # Combine self features and neighbor summary
        combined = torch.cat([x, neigh_mean], dim=-1)
        h_nodes = self.node_projector(combined)
        return h_nodes

