"""Graph builders for host interaction multigraphs and heterogeneous networks."""

from __future__ import annotations

import collections
import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import torch

from src.data.schema import LabelCategory, ProcessedAuthEvent
from src.data.loader import AuthRecord
from src.graphs.snapshot import HeteroGraphSnapshot, TemporalGraphSnapshot

# Backwards compatibility alias
GraphSnapshot = TemporalGraphSnapshot


AUTH_TYPE_CATEGORIES = [
    "Kerberos",
    "NTLM",
    "Negotiate",
    "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0",
    "Other",
    "UNKNOWN",
]

LOGON_TYPE_CATEGORIES = [
    "Network",
    "Interactive",
    "RemoteInteractive",
    "Batch",
    "Service",
    "Unlock",
    "Other",
    "UNKNOWN",
]

ORIENTATION_CATEGORIES = [
    "LogOn",
    "LogOff",
    "TGS",
    "UNKNOWN",
]


class HostGraphBuilder:
    """Constructs directed, edge-attributed host interaction multigraph snapshots.

    Guarantees strict Zero Temporal Leakage:
    - Edges are strictly bounded within [window_start, window_end].
    - Node causal features aggregate only historical events up to the window timestamp.
    """

    def __init__(self):
        # Historical causal accumulators (host -> stat)
        self.host_historical_in_degree: Dict[str, int] = collections.defaultdict(int)
        self.host_historical_out_degree: Dict[str, int] = collections.defaultdict(int)
        self.host_historical_cross_host: Dict[str, int] = collections.defaultdict(int)
        self.host_historical_failures: Dict[str, int] = collections.defaultdict(int)
        self.host_historical_total: Dict[str, int] = collections.defaultdict(int)

        # Tracking pairwise last interaction timestamp for delta features
        self.pair_last_timestamp: Dict[Tuple[str, str], int] = {}

    def _encode_edge_features(
        self, ev: ProcessedAuthEvent, prev_pair_time: Optional[int]
    ) -> List[float]:
        """Compute 22-dimensional edge feature vector."""
        feat: List[float] = []

        # 1. auth_type one-hot (6 dims)
        at = ev.auth_type if ev.auth_type in AUTH_TYPE_CATEGORIES else "Other"
        feat.extend([1.0 if at == cat else 0.0 for cat in AUTH_TYPE_CATEGORIES])

        # 2. logon_type one-hot (8 dims)
        lt = ev.logon_type if ev.logon_type in LOGON_TYPE_CATEGORIES else "Other"
        feat.extend([1.0 if lt == cat else 0.0 for cat in LOGON_TYPE_CATEGORIES])

        # 3. orientation one-hot (4 dims)
        ori = ev.auth_orientation if ev.auth_orientation in ORIENTATION_CATEGORIES else "UNKNOWN"
        feat.extend([1.0 if ori == cat else 0.0 for cat in ORIENTATION_CATEGORIES])

        # 4. Binary and numerical scalars (4 dims)
        feat.append(1.0 if ev.logon_result == "Success" else 0.0)
        feat.append(1.0 if ev.is_cross_host else 0.0)

        # Diurnal normalized position [0, 1]
        time_of_day_norm = (ev.time_seconds % 86400) / 86400.0
        feat.append(time_of_day_norm)

        # Log-scaled inter-event delta to previous authentication between this exact pair
        if prev_pair_time is not None and ev.time_seconds >= prev_pair_time:
            delta_sec = ev.time_seconds - prev_pair_time
            time_delta_norm = math.log1p(delta_sec) / 10.0  # scaled
        else:
            time_delta_norm = 0.0
        feat.append(time_delta_norm)

        return feat

    def build_snapshot(
        self,
        events: Iterable[ProcessedAuthEvent],
        window_start: Optional[int] = None,
        window_end: Optional[int] = None,
        window_name: str = "snapshot",
        update_historical_state: bool = True,
    ) -> TemporalGraphSnapshot:
        """Construct a temporal graph snapshot from an iterable of preprocessed events.

        Args:
            events: Stream or list of ProcessedAuthEvent objects.
            window_start: Minimum timestamp for edge inclusion (inclusive).
            window_end: Maximum timestamp for edge inclusion (inclusive).
            window_name: Descriptive name for snapshot (e.g., 'day_1').
            update_historical_state: Whether to persist causal stats for subsequent snapshots.
        """
        node_to_idx: Dict[str, int] = {}
        idx_to_node: Dict[int, str] = {}

        def get_or_add_node(name: str) -> int:
            if name not in node_to_idx:
                idx = len(node_to_idx)
                node_to_idx[name] = idx
                idx_to_node[idx] = name
            return node_to_idx[name]

        src_indices: List[int] = []
        dst_indices: List[int] = []
        edge_attrs: List[List[float]] = []
        edge_labels: List[float] = []
        edge_times: List[int] = []
        edge_ids: List[str] = []
        label_categories: List[str] = []

        active_nodes_in_window: Set[str] = set()

        # Temporary window-local historical updates
        window_in_deg: Dict[str, int] = collections.defaultdict(int)
        window_out_deg: Dict[str, int] = collections.defaultdict(int)
        window_cross: Dict[str, int] = collections.defaultdict(int)
        window_fail: Dict[str, int] = collections.defaultdict(int)
        window_total: Dict[str, int] = collections.defaultdict(int)
        window_pair_times: Dict[Tuple[str, str], int] = {}

        for ev in events:
            # Enforce strict temporal window boundaries (Zero Temporal Leakage)
            if window_start is not None and ev.time_seconds < window_start:
                continue
            if window_end is not None and ev.time_seconds > window_end:
                # Events beyond window_end are strictly forbidden from entering this graph
                continue

            src = ev.source_computer
            dst = ev.dest_computer

            src_idx = get_or_add_node(src)
            dst_idx = get_or_add_node(dst)
            active_nodes_in_window.add(src)
            active_nodes_in_window.add(dst)

            src_indices.append(src_idx)
            dst_indices.append(dst_idx)
            edge_times.append(ev.time_seconds)
            edge_ids.append(ev.record_id)
            label_categories.append(ev.label_category.value)

            # Label assignment: 1.0 only for confirmed lateral movement
            is_malicious = 1.0 if ev.label_category == LabelCategory.CONFIRMED_LATERAL_MOVEMENT else 0.0
            edge_labels.append(is_malicious)

            # Retrieve prior interaction time for this host pair
            pair_key = (src, dst)
            prev_t = window_pair_times.get(
                pair_key, self.pair_last_timestamp.get(pair_key, None)
            )

            # Encode edge feature vector
            feat = self._encode_edge_features(ev, prev_t)
            edge_attrs.append(feat)

            # Update window-local stats
            window_out_deg[src] += 1
            window_in_deg[dst] += 1
            window_total[src] += 1
            window_total[dst] += 1
            if ev.is_cross_host:
                window_cross[src] += 1
            if ev.logon_result != "Success":
                window_fail[src] += 1
                window_fail[dst] += 1
            window_pair_times[pair_key] = ev.time_seconds

        # Build causal node feature matrix (6 dimensions)
        # [causal_in_degree, causal_out_degree, degree_ratio, cross_host_ratio, failure_ratio, is_active]
        num_nodes = len(node_to_idx)
        node_feat_list: List[List[float]] = []

        for idx in range(num_nodes):
            host = idx_to_node[idx]
            hist_in = self.host_historical_in_degree.get(host, 0)
            hist_out = self.host_historical_out_degree.get(host, 0)
            hist_cross = self.host_historical_cross_host.get(host, 0)
            hist_fail = self.host_historical_failures.get(host, 0)
            hist_tot = self.host_historical_total.get(host, 0)

            # Ratio computations with smoothing
            deg_ratio = (hist_out + 1.0) / (hist_in + 1.0)
            cross_ratio = (hist_cross / hist_tot) if hist_tot > 0 else 0.0
            fail_ratio = (hist_fail / hist_tot) if hist_tot > 0 else 0.0
            is_active = 1.0 if host in active_nodes_in_window else 0.0

            node_feat = [
                math.log1p(hist_in),
                math.log1p(hist_out),
                deg_ratio,
                cross_ratio,
                fail_ratio,
                is_active,
            ]
            node_feat_list.append(node_feat)

        # Persist causal state for subsequent snapshots if requested
        if update_historical_state:
            for h, v in window_in_deg.items():
                self.host_historical_in_degree[h] += v
            for h, v in window_out_deg.items():
                self.host_historical_out_degree[h] += v
            for h, v in window_cross.items():
                self.host_historical_cross_host[h] += v
            for h, v in window_fail.items():
                self.host_historical_failures[h] += v
            for h, v in window_total.items():
                self.host_historical_total[h] += v
            for pair, t in window_pair_times.items():
                self.pair_last_timestamp[pair] = t

        # Convert to PyG tensor structures
        if src_indices:
            edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
            edge_labels_t = torch.tensor(edge_labels, dtype=torch.float32)
            edge_times_t = torch.tensor(edge_times, dtype=torch.long)
            node_features_t = torch.tensor(node_feat_list, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 22), dtype=torch.float32)
            edge_labels_t = torch.empty((0,), dtype=torch.float32)
            edge_times_t = torch.empty((0,), dtype=torch.long)
            node_features_t = torch.empty((num_nodes, 6), dtype=torch.float32)

        actual_start = min(edge_times) if edge_times else (window_start or 0)
        actual_end = max(edge_times) if edge_times else (window_end or 0)

        return TemporalGraphSnapshot(
            node_to_idx=node_to_idx,
            idx_to_node=idx_to_node,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_labels=edge_labels_t,
            edge_times=edge_times_t,
            node_features=node_features_t,
            window_start=actual_start,
            window_end=actual_end,
            window_name=window_name,
            edge_record_ids=edge_ids,
            label_categories=label_categories,
            meta={"num_events_ingested": len(edge_ids)},
        )


class HeteroGraphBuilder:
    """Constructs bipartite/tripartite heterogeneous User-Host graphs for ablation studies."""

    def build_snapshot(
        self,
        events: Iterable[ProcessedAuthEvent],
        window_start: Optional[int] = None,
        window_end: Optional[int] = None,
    ) -> HeteroGraphSnapshot:
        """Build heterogeneous snapshot with User and Computer node sets."""
        user_to_idx: Dict[str, int] = {}
        comp_to_idx: Dict[str, int] = {}

        def get_user_idx(u: str) -> int:
            if u not in user_to_idx:
                user_to_idx[u] = len(user_to_idx)
            return user_to_idx[u]

        def get_comp_idx(c: str) -> int:
            if c not in comp_to_idx:
                comp_to_idx[c] = len(comp_to_idx)
            return comp_to_idx[c]

        u_src_list: List[int] = []
        comp_src_list: List[int] = []

        u_dst_list: List[int] = []
        comp_dst_list: List[int] = []

        host_src_list: List[int] = []
        host_dst_list: List[int] = []

        host_labels: List[float] = []
        host_times: List[int] = []
        host_attrs: List[List[float]] = []

        for ev in events:
            if window_start is not None and ev.time_seconds < window_start:
                continue
            if window_end is not None and ev.time_seconds > window_end:
                continue

            u_idx = get_user_idx(ev.source_user)
            src_c_idx = get_comp_idx(ev.source_computer)
            dst_c_idx = get_comp_idx(ev.dest_computer)

            # Relation 1: (user -> source_computer)
            u_src_list.append(u_idx)
            comp_src_list.append(src_c_idx)

            # Relation 2: (user -> dest_computer)
            u_dst_list.append(u_idx)
            comp_dst_list.append(dst_c_idx)

            # Relation 3: (source_computer -> dest_computer)
            host_src_list.append(src_c_idx)
            host_dst_list.append(dst_c_idx)

            is_mal = 1.0 if ev.label_category == LabelCategory.CONFIRMED_LATERAL_MOVEMENT else 0.0
            host_labels.append(is_mal)
            host_times.append(ev.time_seconds)

            # Basic host edge attribute: is_cross_host, is_success, diurnal
            host_attrs.append([
                1.0 if ev.is_cross_host else 0.0,
                1.0 if ev.logon_result == "Success" else 0.0,
                (ev.time_seconds % 86400) / 86400.0,
            ])

        if u_src_list:
            e_user_src = torch.tensor([u_src_list, comp_src_list], dtype=torch.long)
            e_user_dst = torch.tensor([u_dst_list, comp_dst_list], dtype=torch.long)
            e_host_host = torch.tensor([host_src_list, host_dst_list], dtype=torch.long)
            h_attr = torch.tensor(host_attrs, dtype=torch.float32)
            h_labels = torch.tensor(host_labels, dtype=torch.float32)
            h_times = torch.tensor(host_times, dtype=torch.long)
        else:
            e_user_src = torch.empty((2, 0), dtype=torch.long)
            e_user_dst = torch.empty((2, 0), dtype=torch.long)
            e_host_host = torch.empty((2, 0), dtype=torch.long)
            h_attr = torch.empty((0, 3), dtype=torch.float32)
            h_labels = torch.empty((0,), dtype=torch.float32)
            h_times = torch.empty((0,), dtype=torch.long)

        # Simple initial one-hot or random identity node features
        u_feat = torch.ones((len(user_to_idx), 4), dtype=torch.float32)
        c_feat = torch.ones((len(comp_to_idx), 4), dtype=torch.float32)

        return HeteroGraphSnapshot(
            user_to_idx=user_to_idx,
            comp_to_idx=comp_to_idx,
            edge_index_user_source=e_user_src,
            edge_index_user_dest=e_user_dst,
            edge_index_host_host=e_host_host,
            host_edge_attr=h_attr,
            host_edge_labels=h_labels,
            host_edge_times=h_times,
            user_features=u_feat,
            comp_features=c_feat,
            window_start=window_start or 0,
            window_end=window_end or 0,
        )


def build_host_graph(records: List[AuthRecord]) -> TemporalGraphSnapshot:
    """Convenience and backwards-compatible function for constructing host graphs from AuthRecord objects."""
    processed_events: List[ProcessedAuthEvent] = []
    for idx, r in enumerate(records, start=1):
        is_lm = r.is_lateral_movement
        cat = LabelCategory.CONFIRMED_LATERAL_MOVEMENT if is_lm else LabelCategory.BENIGN
        ev = ProcessedAuthEvent(
            record_id=f"record:{idx}",
            line_number=idx,
            source_file="auth_record_stream",
            time_seconds=r.time,
            day=(r.time - 1) // 86400 + 1,
            hour_of_day=((r.time - 1) % 86400) // 3600,
            minute_of_day=((r.time - 1) % 86400) // 60,
            second_of_day=(r.time - 1) % 86400,
            source_user=r.source_user,
            dest_user=r.dest_user,
            source_computer=r.source_computer,
            dest_computer=r.dest_computer,
            is_cross_host=(r.source_computer != r.dest_computer),
            is_machine_account=r.source_user.endswith("$"),
            auth_type=r.auth_type,
            logon_type=r.logon_type,
            auth_orientation=r.auth_orientation,
            logon_result=r.logon_result,
            label_category=cat,
            is_lateral_movement=is_lm,
            binary_label=1 if is_lm else 0,
        )
        processed_events.append(ev)

    builder = HostGraphBuilder()
    return builder.build_snapshot(processed_events, window_name="synthetic_snapshot")

