"""Graph visualization utilities for TraceWeaver.

Renders clear topological diagrams distinguishing benign and adversarial interactions,
with strict separation between synthetic illustrations and operational data visualizations.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Optional, Set
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from src.graphs.snapshot import TemporalGraphSnapshot


def visualize_graph_topology(
    snapshot: TemporalGraphSnapshot,
    output_path: str | Path,
    max_nodes: int = 40,
    is_synthetic: bool = False,
    title: Optional[str] = None,
) -> Path:
    """Visualize a representative sample of the host interaction graph.

    Highlights confirmed lateral-movement edges in red and compromised hosts in orange.
    Clearly marks whether the visualization is a synthetic illustration or real operational data.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to NetworkX directed graph
    G = nx.DiGraph()

    src_arr = snapshot.edge_index[0].cpu().numpy()
    dst_arr = snapshot.edge_index[1].cpu().numpy()
    labels_arr = snapshot.edge_labels.cpu().numpy()

    # Identify compromised hosts (nodes incident to malicious edges)
    malicious_edge_indices = np.where(labels_arr > 0.5)[0]
    compromised_nodes: Set[int] = set()
    for idx in malicious_edge_indices:
        compromised_nodes.add(int(src_arr[idx]))
        compromised_nodes.add(int(dst_arr[idx]))

    # Prioritize nodes: compromised nodes first, then highest degree nodes
    num_nodes = snapshot.num_nodes
    degrees = np.zeros(num_nodes, dtype=int)
    np.add.at(degrees, src_arr, 1)
    np.add.at(degrees, dst_arr, 1)

    sorted_by_degree = np.argsort(-degrees)
    selected_nodes = set(compromised_nodes)
    for n in sorted_by_degree:
        if len(selected_nodes) >= max_nodes:
            break
        selected_nodes.add(int(n))

    # Add selected nodes and incident edges
    for n in selected_nodes:
        name = snapshot.idx_to_node.get(n, f"Node_{n}")
        G.add_node(n, label=name, compromised=(n in compromised_nodes))

    edge_colors = []
    edge_weights = []
    for i in range(len(src_arr)):
        u = int(src_arr[i])
        v = int(dst_arr[i])
        if u in selected_nodes and v in selected_nodes:
            is_mal = bool(labels_arr[i] > 0.5)
            G.add_edge(u, v, malicious=is_mal)

    # Setup matplotlib figure
    plt.figure(figsize=(12, 9), dpi=300)
    plt.clf()

    pos = nx.spring_layout(G, seed=42, k=0.5 / (len(selected_nodes) ** 0.5 + 1e-5))

    # Node colors: orange for compromised hosts, light blue for benign
    node_colors = [
        "#ff7f0e" if G.nodes[n].get("compromised", False) else "#1f77b4"
        for n in G.nodes()
    ]
    node_sizes = [
        700 if G.nodes[n].get("compromised", False) else 450
        for n in G.nodes()
    ]

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9, edgecolors="#333333"
    )

    # Separate benign and malicious edges
    benign_edges = [(u, v) for u, v, d in G.edges(data=True) if not d.get("malicious", False)]
    malicious_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("malicious", False)]

    # Draw benign edges (thin semi-transparent gray)
    if benign_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=benign_edges,
            edge_color="#888888",
            alpha=0.35,
            width=1.0,
            arrows=True,
            arrowsize=10,
            connectionstyle="arc3,rad=0.1",
        )

    # Draw malicious edges (bold red)
    if malicious_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=malicious_edges,
            edge_color="#d62728",
            alpha=0.95,
            width=2.5,
            arrows=True,
            arrowsize=16,
            connectionstyle="arc3,rad=0.15",
        )

    # Draw node labels
    labels = {n: G.nodes[n].get("label", str(n)) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, font_family="sans-serif")

    # Header and provenance badge
    badge = "[SYNTHETIC TEST ILLUSTRATION]" if is_synthetic else "[OPERATIONAL ENTERPRISE TELEMETRY]"
    plot_title = title or f"Enterprise Host Interaction Graph ({snapshot.window_name})"
    plt.title(
        f"{plot_title}\n{badge} | Nodes: {len(G.nodes())} / {num_nodes} | Edges: {len(G.edges())} ({len(malicious_edges)} Lateral Movement)",
        fontsize=11,
        fontweight="bold",
        pad=15,
    )

    # Custom legend
    plt.plot([], [], marker="o", color="#ff7f0e", linestyle="None", markersize=10, label="Compromised Computer")
    plt.plot([], [], marker="o", color="#1f77b4", linestyle="None", markersize=8, label="Benign Computer")
    plt.plot([], [], color="#d62728", linewidth=2.5, label="Confirmed Lateral Movement Edge (y=1)")
    plt.plot([], [], color="#888888", linewidth=1.0, label="Benign Authentication Edge (y=0)")
    plt.legend(loc="lower right", frameon=True, fontsize=9)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path

