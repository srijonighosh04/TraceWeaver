"""Data loading and streaming interfaces for TraceWeaver."""

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Set, Tuple


@dataclass(frozen=True)
class AuthRecord:
    """Represents a single Windows authentication event (LANL schema)."""
    time: int
    source_user: str
    dest_user: str
    source_computer: str
    dest_computer: str
    auth_type: str
    logon_type: str
    auth_orientation: str
    logon_result: str
    is_lateral_movement: bool = False


@dataclass(frozen=True)
class RedTeamRecord:
    """Represents a ground-truth red-team malicious activity entry."""
    time: int
    user: str
    source_computer: str
    dest_computer: str


def load_redteam_events(redteam_path: str | Path) -> Set[Tuple[int, str, str, str]]:
    """Load ground-truth red-team compromise events into a fast lookup set.

    Schema: time, user@domain, source_computer, dest_computer

    Returns:
        A set of tuples (time, user, source_computer, dest_computer).
    """
    path = Path(redteam_path)
    if not path.exists():
        raise FileNotFoundError(f"Red team ground-truth file not found: {path.resolve()}")

    redteam_set: Set[Tuple[int, str, str, str]] = set()
    open_fn = gzip.open if path.suffix == ".gz" else open

    with open_fn(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) >= 4:
                try:
                    t = int(parts[0])
                    u = parts[1]
                    src = parts[2]
                    dst = parts[3]
                    redteam_set.add((t, u, src, dst))
                except ValueError:
                    continue

    return redteam_set


def stream_auth_events(
    auth_path: str | Path,
    redteam_events: Optional[Set[Tuple[int, str, str, str]]] = None,
    filter_machine_accounts: bool = True,
    max_events: Optional[int] = None,
) -> Generator[AuthRecord, None, None]:
    """Memory-efficient streaming generator for authentication logs.

    Schema:
    time, source_user@domain, dest_user@domain, source_computer,
    dest_computer, auth_type, logon_type, auth_orientation, logon_result
    """
    path = Path(auth_path)
    if not path.exists():
        raise FileNotFoundError(f"Auth file not found: {path.resolve()}")

    open_fn = gzip.open if path.suffix == ".gz" else open
    count = 0

    with open_fn(path, "rt", encoding="utf-8", errors="replace") as f:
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
                src_user = parts[1]
                dst_user = parts[2]
                src_comp = parts[3]
                dst_comp = parts[4]
                auth_type = parts[5]
                logon_type = parts[6]
                orientation = parts[7]
                result = parts[8]

                # Filter out machine accounts if requested (typically end in $)
                if filter_machine_accounts and (
                    src_user.endswith("$")
                    or dst_user.endswith("$")
                    or src_user.split("@")[0].endswith("$")
                    or dst_user.split("@")[0].endswith("$")
                ):
                    continue

                is_lm = False
                if redteam_events is not None:
                    # Match on time, source_user, source_computer, dest_computer
                    if (t, src_user, src_comp, dst_comp) in redteam_events:
                        is_lm = True

                yield AuthRecord(
                    time=t,
                    source_user=src_user,
                    dest_user=dst_user,
                    source_computer=src_comp,
                    dest_computer=dst_comp,
                    auth_type=auth_type,
                    logon_type=logon_type,
                    auth_orientation=orientation,
                    logon_result=result,
                    is_lateral_movement=is_lm,
                )
                count += 1
            except (ValueError, IndexError):
                continue


def generate_synthetic_auth_events(
    num_events: int = 500,
    num_users: int = 10,
    num_computers: int = 8,
    red_team_ratio: float = 0.02,
    seed: int = 42,
) -> Tuple[List[AuthRecord], List[RedTeamRecord]]:
    """Generate small synthetic authentication logs with an injected multi-hop lateral movement path.

    Used for unit testing, CI pipelines, and CPU-based verification without external downloads.
    """
    import random
    rng = random.Random(seed)

    users = [f"U{i}@DOM1" for i in range(1, num_users + 1)]
    computers = [f"C{i}" for i in range(1, num_computers + 1)]
    auth_types = ["Kerberos", "NTLM", "Negotiate", "?"]
    logon_types = ["Network", "Interactive", "Service", "Batch"]
    orientations = ["LogOn", "LogOff"]
    results = ["Success", "Success", "Success", "Failure"]

    records: List[AuthRecord] = []
    redteam_records: List[RedTeamRecord] = []

    # Inject a deterministic lateral movement path:
    # Attacker U9 moves from C1 -> C2 -> C3 -> C4 over time
    attacker = "U9@DOM1"
    compromised_hosts = ["C1", "C2", "C3", "C4"]
    attack_times = [1000 + i * 300 for i in range(len(compromised_hosts) - 1)]

    for idx, t in enumerate(attack_times):
        src_c = compromised_hosts[idx]
        dst_c = compromised_hosts[idx + 1]
        rt = RedTeamRecord(time=t, user=attacker, source_computer=src_c, dest_computer=dst_c)
        redteam_records.append(rt)

    rt_lookup = {(r.time, r.user, r.source_computer, r.dest_computer) for r in redteam_records}

    # Generate background benign traffic
    curr_time = 1
    for i in range(num_events):
        curr_time += rng.randint(1, 60)
        u = rng.choice(users[:-1]) # exclude attacker from regular background
        src_c = rng.choice(computers)
        dst_c = rng.choice(computers) if rng.random() > 0.4 else src_c
        rec = AuthRecord(
            time=curr_time,
            source_user=u,
            dest_user=u,
            source_computer=src_c,
            dest_computer=dst_c,
            auth_type=rng.choice(auth_types),
            logon_type=rng.choice(logon_types),
            auth_orientation=rng.choice(orientations),
            logon_result=rng.choice(results),
            is_lateral_movement=False,
        )
        records.append(rec)

    # Insert attack records into chronological stream
    for rt in redteam_records:
        rec = AuthRecord(
            time=rt.time,
            source_user=rt.user,
            dest_user=rt.user,
            source_computer=rt.source_computer,
            dest_computer=rt.dest_computer,
            auth_type="Kerberos",
            logon_type="Network",
            auth_orientation="LogOn",
            logon_result="Success",
            is_lateral_movement=True,
        )
        records.append(rec)

    records.sort(key=lambda x: x.time)
    return records, redteam_records
