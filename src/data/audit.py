"""Ground-truth label auditing, coverage analysis, and path reconstruction for TraceWeaver."""

from __future__ import annotations

import collections
import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.data.normalizer import normalize_computer_id, normalize_user_id
from src.data.schema import LabelCategory, RedTeamEvent


@dataclass
class LabelAuditSummary:
    """Quantitative summary of ground-truth red-team events and label coverage."""
    total_redteam_events: int = 0
    cross_host_lateral_movement_events: int = 0
    local_compromise_events: int = 0
    unique_attacker_users: int = 0
    unique_compromised_computers: int = 0
    first_attack_timestamp: int = 0
    last_attack_timestamp: int = 0
    attack_span_days: float = 0.0

    # Cross-reference with authentication logs
    auth_events_inspected: int = 0
    matched_lateral_movement_in_auth: int = 0
    matched_local_in_auth: int = 0
    unmatched_redteam_events: int = 0
    ambiguous_collateral_events_in_auth: int = 0
    benign_events_in_auth: int = 0

    # Imbalance metrics
    imbalance_ratio: float = 0.0

    # Attack path trajectories
    reconstructed_paths: List[List[str]] = field(default_factory=list)
    attacks_by_day: Dict[int, int] = field(default_factory=dict)
    attacks_by_user: Dict[str, int] = field(default_factory=dict)
    attacks_by_source_host: Dict[str, int] = field(default_factory=dict)
    attacks_by_dest_host: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert audit summary to dictionary."""
        return {
            "total_redteam_events": self.total_redteam_events,
            "cross_host_lateral_movement_events": self.cross_host_lateral_movement_events,
            "local_compromise_events": self.local_compromise_events,
            "unique_attacker_users": self.unique_attacker_users,
            "unique_compromised_computers": self.unique_compromised_computers,
            "first_attack_timestamp": self.first_attack_timestamp,
            "last_attack_timestamp": self.last_attack_timestamp,
            "attack_span_days": round(self.attack_span_days, 2),
            "auth_events_inspected": self.auth_events_inspected,
            "matched_lateral_movement_in_auth": self.matched_lateral_movement_in_auth,
            "matched_local_in_auth": self.matched_local_in_auth,
            "unmatched_redteam_events": self.unmatched_redteam_events,
            "ambiguous_collateral_events_in_auth": self.ambiguous_collateral_events_in_auth,
            "benign_events_in_auth": self.benign_events_in_auth,
            "imbalance_ratio": self.imbalance_ratio,
            "attacks_by_day": self.attacks_by_day,
            "attacks_by_user": self.attacks_by_user,
            "reconstructed_path_count": len(self.reconstructed_paths),
        }


class LabelAuditor:
    """Performs rigorous ground-truth label audits against authentication telemetry."""

    def __init__(self, redteam_path: str | Path):
        self.redteam_path = Path(redteam_path)
        self.redteam_events: List[RedTeamEvent] = []
        self._load_and_index_redteam()

    def _load_and_index_redteam(self) -> None:
        """Parse, normalize, and index redteam.txt.gz."""
        if not self.redteam_path.exists():
            raise FileNotFoundError(f"Red team file not found: {self.redteam_path.resolve()}")

        open_fn = gzip.open if self.redteam_path.suffix == ".gz" else open
        with open_fn(self.redteam_path, "rt", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) >= 4:
                    try:
                        t = int(parts[0])
                        u = normalize_user_id(parts[1])
                        src_c = normalize_computer_id(parts[2])
                        dst_c = normalize_computer_id(parts[3])
                        self.redteam_events.append(
                            RedTeamEvent(
                                time=t,
                                user=u,
                                source_computer=src_c,
                                dest_computer=dst_c,
                                line_number=idx,
                                is_multi_hop_candidate=(src_c != dst_c),
                            )
                        )
                    except ValueError:
                        continue

        # Sort red team events chronologically
        self.redteam_events.sort(key=lambda x: x.time)

    def reconstruct_attack_trajectories(
        self, max_idle_time_seconds: int = 7200
    ) -> List[List[str]]:
        """Reconstruct multi-hop lateral movement traversal paths (e.g., C1 -> C2 -> C3).

        Chains sequential cross-host compromise events by the same user where dest_host == next_src_host
        within a bounded temporal threshold.
        """
        user_events: Dict[str, List[RedTeamEvent]] = collections.defaultdict(list)
        for ev in self.redteam_events:
            if ev.is_multi_hop_candidate:
                user_events[ev.user].append(ev)

        trajectories: List[List[str]] = []

        for user, events in user_events.items():
            curr_path: List[str] = []
            prev_event: Optional[RedTeamEvent] = None

            for ev in events:
                if prev_event is None:
                    curr_path = [ev.source_computer, ev.dest_computer]
                else:
                    time_diff = ev.time - prev_event.time
                    # If this step begins where the previous step ended within idle limit
                    if ev.source_computer == prev_event.dest_computer and 0 <= time_diff <= max_idle_time_seconds:
                        curr_path.append(ev.dest_computer)
                    else:
                        if len(curr_path) >= 2:
                            trajectories.append(curr_path)
                        curr_path = [ev.source_computer, ev.dest_computer]
                prev_event = ev

            if len(curr_path) >= 2:
                trajectories.append(curr_path)

        return trajectories

    def audit_against_auth_stream(
        self, auth_path: str | Path, max_events: Optional[int] = None
    ) -> LabelAuditSummary:
        """Cross-reference red-team ground truth against authentication events."""
        path = Path(auth_path)
        if not path.exists():
            raise FileNotFoundError(f"Auth file not found: {path.resolve()}")

        summary = LabelAuditSummary()
        summary.total_redteam_events = len(self.redteam_events)

        if not self.redteam_events:
            return summary

        # 1. Structural red-team stats
        summary.first_attack_timestamp = self.redteam_events[0].time
        summary.last_attack_timestamp = self.redteam_events[-1].time
        span_sec = max(1, summary.last_attack_timestamp - summary.first_attack_timestamp)
        summary.attack_span_days = span_sec / 86400.0

        users: Set[str] = set()
        computers: Set[str] = set()
        matched_rt_keys: Set[Tuple[int, str, str, str]] = set()

        for ev in self.redteam_events:
            users.add(ev.user)
            computers.add(ev.source_computer)
            computers.add(ev.dest_computer)

            if ev.source_computer != ev.dest_computer:
                summary.cross_host_lateral_movement_events += 1
            else:
                summary.local_compromise_events += 1

            day = max(1, (ev.time - 1) // 86400 + 1)
            summary.attacks_by_day[day] = summary.attacks_by_day.get(day, 0) + 1
            summary.attacks_by_user[ev.user] = summary.attacks_by_user.get(ev.user, 0) + 1
            summary.attacks_by_source_host[ev.source_computer] = (
                summary.attacks_by_source_host.get(ev.source_computer, 0) + 1
            )
            summary.attacks_by_dest_host[ev.dest_computer] = (
                summary.attacks_by_dest_host.get(ev.dest_computer, 0) + 1
            )

        summary.unique_attacker_users = len(users)
        summary.unique_compromised_computers = len(computers)
        summary.reconstructed_paths = self.reconstruct_attack_trajectories()

        # 2. Fast lookup index for 4-tuple matching
        rt_lookup = {
            (ev.time, ev.user, ev.source_computer, ev.dest_computer): ev
            for ev in self.redteam_events
        }

        # 3. Stream auth file and cross-reference
        open_in = gzip.open if path.suffix == ".gz" else open
        count = 0

        with open_in(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if max_events is not None and count >= max_events:
                    break

                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split(",")
                if len(parts) < 9:
                    continue

                try:
                    t = int(parts[0])
                    u = normalize_user_id(parts[1])
                    src_c = normalize_computer_id(parts[3])
                    dst_c = normalize_computer_id(parts[4])

                    key = (t, u, src_c, dst_c)
                    if key in rt_lookup:
                        matched_rt_keys.add(key)
                        if src_c != dst_c:
                            summary.matched_lateral_movement_in_auth += 1
                        else:
                            summary.matched_local_in_auth += 1
                    else:
                        if src_c in computers or dst_c in computers or u in users:
                            summary.ambiguous_collateral_events_in_auth += 1
                        else:
                            summary.benign_events_in_auth += 1

                    count += 1
                except (ValueError, IndexError):
                    continue

        summary.auth_events_inspected = count
        summary.unmatched_redteam_events = (
            summary.total_redteam_events - len(matched_rt_keys)
        )
        if count > 0:
            summary.imbalance_ratio = summary.matched_lateral_movement_in_auth / count

        return summary

