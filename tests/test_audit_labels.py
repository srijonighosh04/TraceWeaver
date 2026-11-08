"""Unit tests for ground-truth label auditing and attack path reconstruction."""

import gzip
from pathlib import Path
import pytest

from src.data.audit import LabelAuditor
from src.data.loader import generate_synthetic_auth_events


@pytest.fixture
def test_audit_fixture(tmp_path):
    """Create test audit files with a known 3-hop attack path: C1 -> C2 -> C3 -> C4."""
    rt_file = tmp_path / "test_fixture_redteam.txt.gz"
    auth_file = tmp_path / "test_fixture_auth.txt.gz"

    # Known attack hops
    attacker = "U_ATTACKER@DOM1"
    rt_lines = [
        f"1000,{attacker},C1,C2\n",
        f"1300,{attacker},C2,C3\n",
        f"1600,{attacker},C3,C4\n",
        f"2000,{attacker},C4,C4\n",  # Local compromise
    ]
    with gzip.open(rt_file, "wt", encoding="utf-8") as f:
        f.writelines(rt_lines)

    # Auth lines: include the 4 attacks + benign events
    with gzip.open(auth_file, "wt", encoding="utf-8") as f:
        # Attacks
        f.write(f"1000,{attacker},{attacker},C1,C2,Kerberos,Network,LogOn,Success\n")
        f.write(f"1300,{attacker},{attacker},C2,C3,Kerberos,Network,LogOn,Success\n")
        f.write(f"1600,{attacker},{attacker},C3,C4,Kerberos,Network,LogOn,Success\n")
        f.write(f"2000,{attacker},{attacker},C4,C4,Kerberos,Interactive,LogOn,Success\n")
        # Collateral event on C2 during attack
        f.write(f"1200,U_BENIGN@DOM1,U_BENIGN@DOM1,C2,C2,Negotiate,Interactive,LogOn,Success\n")
        # Unrelated benign event
        f.write(f"5000,U_USER1@DOM1,U_USER1@DOM1,C80,C90,Kerberos,Network,LogOn,Success\n")

    return rt_file, auth_file


def test_label_auditor_loading(test_audit_fixture):
    """Verify loading and structural properties of red team events."""
    rt_file, _ = test_audit_fixture
    auditor = LabelAuditor(rt_file)

    assert len(auditor.redteam_events) == 4
    cross_host = [e for e in auditor.redteam_events if e.is_multi_hop_candidate]
    assert len(cross_host) == 3


def test_reconstruct_attack_trajectories(test_audit_fixture):
    """Verify reconstruction of multi-hop attack paths."""
    rt_file, _ = test_audit_fixture
    auditor = LabelAuditor(rt_file)

    trajectories = auditor.reconstruct_attack_trajectories(max_idle_time_seconds=3600)
    assert len(trajectories) == 1
    path = trajectories[0]
    # Path should chain C1 -> C2 -> C3 -> C4
    assert path == ["C1", "C2", "C3", "C4"]


def test_audit_against_auth_stream(test_audit_fixture):
    """Verify auditing and cross-referencing against auth telemetry."""
    rt_file, auth_file = test_audit_fixture
    auditor = LabelAuditor(rt_file)

    summary = auditor.audit_against_auth_stream(auth_file)
    assert summary.total_redteam_events == 4
    assert summary.cross_host_lateral_movement_events == 3
    assert summary.local_compromise_events == 1
    assert summary.matched_lateral_movement_in_auth == 3
    assert summary.matched_local_in_auth == 1
    assert summary.ambiguous_collateral_events_in_auth == 1
    assert summary.benign_events_in_auth == 1
    assert summary.unmatched_redteam_events == 0
    assert summary.auth_events_inspected == 6
    assert summary.imbalance_ratio == 3 / 6

