"""Unit tests for TraceWeaver graph construction, temporal leakage prevention, and statistics."""

import math
from pathlib import Path
import pytest
import torch

from src.data.schema import LabelCategory, ProcessedAuthEvent
from src.graphs.builder import HostGraphBuilder, HeteroGraphBuilder
from src.graphs.snapshot import TemporalGraphSnapshot, HeteroGraphSnapshot
from src.graphs.stats import compute_graph_statistics


def create_mock_event(
    time_sec: int,
    src_c: str,
    dst_c: str,
    user: str = "U1@DOM1",
    label_cat: LabelCategory = LabelCategory.BENIGN,
    auth_type: str = "Kerberos",
    logon_type: str = "Network",
    result: str = "Success",
) -> ProcessedAuthEvent:
    """Helper to generate a mock ProcessedAuthEvent."""
    is_lm = (label_cat == LabelCategory.CONFIRMED_LATERAL_MOVEMENT)
    return ProcessedAuthEvent(
        record_id=f"test:{time_sec}:{src_c}:{dst_c}",
        line_number=1,
        source_file="test_auth.txt.gz",
        time_seconds=time_sec,
        day=(time_sec - 1) // 86400 + 1,
        hour_of_day=((time_sec - 1) % 86400) // 3600,
        minute_of_day=((time_sec - 1) % 86400) // 60,
        second_of_day=(time_sec - 1) % 86400,
        source_user=user,
        dest_user=user,
        source_computer=src_c,
        dest_computer=dst_c,
        is_cross_host=(src_c != dst_c),
        is_machine_account=False,
        auth_type=auth_type,
        logon_type=logon_type,
        auth_orientation="LogOn",
        logon_result=result,
        label_category=label_cat,
        is_lateral_movement=is_lm,
        binary_label=1 if is_lm else 0,
    )


def test_node_and_edge_identity():
    """Verify that node IDs and directed edge endpoints map correctly."""
    events = [
        create_mock_event(100, "C1", "C2"),
        create_mock_event(200, "C2", "C3"),
        create_mock_event(300, "C1", "C3"),
    ]
    builder = HostGraphBuilder()
    snap = builder.build_snapshot(events)

    assert snap.num_nodes == 3
    assert snap.num_edges == 3
    assert set(snap.node_to_idx.keys()) == {"C1", "C2", "C3"}

    # Check edge endpoints: C1 -> C2
    src_0 = snap.idx_to_node[snap.edge_index[0, 0].item()]
    dst_0 = snap.idx_to_node[snap.edge_index[1, 0].item()]
    assert src_0 == "C1"
    assert dst_0 == "C2"

    # Check edge endpoints: C2 -> C3
    src_1 = snap.idx_to_node[snap.edge_index[0, 1].item()]
    dst_1 = snap.idx_to_node[snap.edge_index[1, 1].item()]
    assert src_1 == "C2"
    assert dst_1 == "C3"


def test_timestamp_preservation():
    """Verify timestamps are preserved in order in the edge_times tensor."""
    times = [500, 1000, 1500, 2000]
    events = [create_mock_event(t, "C1", "C2") for t in times]

    builder = HostGraphBuilder()
    snap = builder.build_snapshot(events)

    assert snap.edge_times.tolist() == times


def test_label_mapping():
    """Verify edge labels are 1.0 only for confirmed lateral movement."""
    events = [
        create_mock_event(100, "C1", "C2", label_cat=LabelCategory.BENIGN),
        create_mock_event(200, "C1", "C2", label_cat=LabelCategory.OTHER_MALICIOUS),
        create_mock_event(300, "C1", "C2", label_cat=LabelCategory.AMBIGUOUS_COMPROMISED_CONTEXT),
        create_mock_event(400, "C1", "C2", label_cat=LabelCategory.CONFIRMED_LATERAL_MOVEMENT),
    ]

    builder = HostGraphBuilder()
    snap = builder.build_snapshot(events)

    # Only event 4 (CONFIRMED_LATERAL_MOVEMENT) should be labeled 1.0
    expected_labels = [0.0, 0.0, 0.0, 1.0]
    assert snap.edge_labels.tolist() == expected_labels
    assert snap.num_malicious_edges == 1


def test_graph_window_boundaries():
    """Verify that events outside [window_start, window_end] are strictly excluded."""
    events = [
        create_mock_event(50, "C1", "C2"),    # Before window
        create_mock_event(100, "C1", "C2"),   # Inside
        create_mock_event(150, "C2", "C3"),   # Inside
        create_mock_event(200, "C3", "C4"),   # Inside
        create_mock_event(250, "C4", "C5"),   # After window
    ]

    builder = HostGraphBuilder()
    snap = builder.build_snapshot(events, window_start=100, window_end=200)

    assert snap.num_edges == 3
    assert snap.edge_times.min().item() == 100
    assert snap.edge_times.max().item() == 200
    assert "C5" not in snap.node_to_idx


def test_deterministic_construction():
    """Verify identical input sequence yields identical tensor content and indices."""
    events = [
        create_mock_event(100, "C1", "C2"),
        create_mock_event(200, "C2", "C3"),
        create_mock_event(300, "C3", "C1"),
    ]

    builder1 = HostGraphBuilder()
    snap1 = builder1.build_snapshot(events)

    builder2 = HostGraphBuilder()
    snap2 = builder2.build_snapshot(events)

    assert snap1.node_to_idx == snap2.node_to_idx
    assert torch.equal(snap1.edge_index, snap2.edge_index)
    assert torch.equal(snap1.edge_attr, snap2.edge_attr)
    assert torch.equal(snap1.edge_labels, snap2.edge_labels)
    assert torch.equal(snap1.edge_times, snap2.edge_times)
    assert torch.equal(snap1.node_features, snap2.node_features)


def test_absence_of_future_information():
    """Verify Zero Temporal Leakage: future events do not alter historical graph or node features."""
    past_events = [
        create_mock_event(100, "C1", "C2"),
        create_mock_event(200, "C2", "C3"),
    ]
    future_events = [
        create_mock_event(5000, "C1", "C3"),
        create_mock_event(6000, "C3", "C4"),
    ]

    # Build snapshot 1: using only past events within window [0, 1000]
    builder1 = HostGraphBuilder()
    snap1 = builder1.build_snapshot(past_events, window_start=0, window_end=1000)

    # Build snapshot 2: feed stream containing past + future events, but bounded by window [0, 1000]
    builder2 = HostGraphBuilder()
    all_events = past_events + future_events
    snap2 = builder2.build_snapshot(all_events, window_start=0, window_end=1000)

    # Verify snap2 contains exactly the same edges, times, and features as snap1
    assert snap1.num_edges == snap2.num_edges
    assert torch.equal(snap1.edge_index, snap2.edge_index)
    assert torch.equal(snap1.edge_attr, snap2.edge_attr)
    assert torch.equal(snap1.edge_times, snap2.edge_times)
    assert torch.equal(snap1.node_features, snap2.node_features)
    assert "C4" not in snap2.node_to_idx  # Future node should not exist in past snapshot


def test_graph_statistics_computation():
    """Verify accuracy of graph statistics computation."""
    events = [
        create_mock_event(100, "C1", "C2"),
        create_mock_event(200, "C2", "C3"),
        create_mock_event(300, "C1", "C2"),  # Duplicate interaction between C1 and C2
    ]
    builder = HostGraphBuilder()
    snap = builder.build_snapshot(events)
    stats = compute_graph_statistics(snap)

    assert stats["num_nodes"] == 3
    assert stats["num_edges"] == 3
    assert stats["duplicate_interactions_count"] == 1
    assert stats["unique_host_pairs_count"] == 2
    assert stats["in_degree"]["max"] == 2  # C2 receives 2 edges from C1
    assert stats["out_degree"]["max"] == 2  # C1 sends 2 edges to C2
    assert stats["connected_components"]["weakly_connected"] == 1
    assert stats["connected_components"]["giant_component_nodes"] == 3


def test_heterogeneous_graph_builder():
    """Verify construction and tensor shapes for heterogeneous ablation snapshot."""
    events = [
        create_mock_event(100, "C1", "C2", user="U1@DOM1"),
        create_mock_event(200, "C2", "C3", user="U2@DOM1"),
    ]
    builder = HeteroGraphBuilder()
    hetero_snap = builder.build_snapshot(events)

    assert isinstance(hetero_snap, HeteroGraphSnapshot)
    assert hetero_snap.num_users == 2
    assert hetero_snap.num_computers == 3
    assert hetero_snap.edge_index_user_source.shape == (2, 2)
    assert hetero_snap.edge_index_user_dest.shape == (2, 2)
    assert hetero_snap.edge_index_host_host.shape == (2, 2)

