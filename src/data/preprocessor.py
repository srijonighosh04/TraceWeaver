"""Streaming data preprocessing and validation pipeline for TraceWeaver."""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Tuple

from src.data.normalizer import (
    AUTH_TYPE_MAP,
    LOGON_TYPE_MAP,
    ORIENTATION_MAP,
    RESULT_MAP,
    is_machine_account,
    normalize_categorical,
    normalize_computer_id,
    normalize_timestamp,
    normalize_user_id,
)
from src.data.schema import (
    LabelCategory,
    ProcessedAuthEvent,
    RedTeamEvent,
    ValidationReport,
)


class DataPreprocessor:
    """Production-grade, memory-efficient streaming preprocessor for authentication logs."""

    def __init__(
        self,
        filter_machine_accounts: bool = True,
        filter_failed_logons_only: bool = False,
        allowed_orientations: Optional[Set[str]] = None,
        deduplicate_events: bool = True,
        dedup_window_size: int = 50000,
        max_events: Optional[int] = None,
    ):
        self.filter_machine_accounts = filter_machine_accounts
        self.filter_failed_logons_only = filter_failed_logons_only
        self.allowed_orientations = allowed_orientations
        self.deduplicate_events = deduplicate_events
        self.dedup_window_size = dedup_window_size
        self.max_events = max_events

        # Ground truth data structures
        self.redteam_lookup: Dict[Tuple[int, str, str, str], RedTeamEvent] = {}
        self.compromised_hosts: Set[str] = set()
        self.compromised_users: Set[str] = set()
        self.host_compromise_windows: Dict[str, Tuple[int, int]] = {}

        # De-duplication ring buffer / set
        self._recent_event_hashes: collections.deque[str] = collections.deque(
            maxlen=dedup_window_size
        )
        self._hash_set: Set[str] = set()

        # Validation & Quality metrics accumulator
        self.report = ValidationReport()
        self._unique_computers: Set[str] = set()
        self._unique_users: Set[str] = set()

    def load_redteam_ground_truth(self, redteam_path: str | Path) -> int:
        """Load and index red-team compromise events into fast lookup tables.

        Tracks exact 4-tuples as well as host compromise time windows for
        ambiguous collateral activity attribution.
        """
        path = Path(redteam_path)
        if not path.exists():
            raise FileNotFoundError(f"Red team file not found: {path.resolve()}")

        open_fn = gzip.open if path.suffix == ".gz" else open
        count = 0

        with open_fn(path, "rt", encoding="utf-8", errors="replace") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split(",")
                if len(parts) < 4:
                    continue

                try:
                    t = int(parts[0])
                    u = normalize_user_id(parts[1])
                    src_c = normalize_computer_id(parts[2])
                    dst_c = normalize_computer_id(parts[3])

                    is_multihop = src_c != dst_c
                    rt_event = RedTeamEvent(
                        time=t,
                        user=u,
                        source_computer=src_c,
                        dest_computer=dst_c,
                        line_number=line_idx,
                        is_multi_hop_candidate=is_multihop,
                    )
                    self.redteam_lookup[(t, u, src_c, dst_c)] = rt_event
                    self.compromised_hosts.add(src_c)
                    self.compromised_hosts.add(dst_c)
                    self.compromised_users.add(u)

                    # Update compromise temporal envelope for source host
                    for host in (src_c, dst_c):
                        if host not in self.host_compromise_windows:
                            self.host_compromise_windows[host] = (t, t)
                        else:
                            min_t, max_t = self.host_compromise_windows[host]
                            self.host_compromise_windows[host] = (
                                min(min_t, t),
                                max(max_t, t),
                            )
                    count += 1
                except (ValueError, IndexError):
                    continue

        return count

    def _compute_event_fingerprint(
        self,
        t: int,
        src_u: str,
        dst_u: str,
        src_c: str,
        dst_c: str,
        auth_type: str,
        logon_type: str,
        orientation: str,
        result: str,
    ) -> str:
        """Compute compact string signature for duplicate detection."""
        return f"{t}|{src_u}|{dst_u}|{src_c}|{dst_c}|{auth_type}|{logon_type}|{orientation}|{result}"

    def process_raw_line(
        self, line_number: int, line_text: str, source_file: str = "auth.txt.gz"
    ) -> Optional[ProcessedAuthEvent]:
        """Validate, normalize, and label a single raw authentication log line.

        Returns ProcessedAuthEvent if accepted, or None if filtered/rejected.
        """
        self.report.total_records_read += 1

        line = line_text.strip()
        if not line or line.startswith("#"):
            return None

        parts = line.split(",")
        if len(parts) != 9:
            self.report.schema_errors_count += 1
            return None

        # 1. Parse and validate timestamp
        try:
            raw_time_str = parts[0].strip()
            t_sec, day, hour, minute, second = normalize_timestamp(raw_time_str)
        except (ValueError, TypeError):
            self.report.schema_errors_count += 1
            return None

        # 2. Normalize entities
        src_u = normalize_user_id(parts[1])
        dst_u = normalize_user_id(parts[2])
        src_c = normalize_computer_id(parts[3])
        dst_c = normalize_computer_id(parts[4])

        is_cross_host = src_c != dst_c
        machine_acct = is_machine_account(src_u) or is_machine_account(dst_u)

        # 3. Apply machine account filter
        if self.filter_machine_accounts and machine_acct:
            self.report.filtered_records_count += 1
            return None

        # 4. Normalize categorical attributes
        missing_fields: List[str] = []
        auth_type = normalize_categorical(parts[5], AUTH_TYPE_MAP, "auth_type", missing_fields)
        logon_type = normalize_categorical(parts[6], LOGON_TYPE_MAP, "logon_type", missing_fields)
        orientation = normalize_categorical(parts[7], ORIENTATION_MAP, "auth_orientation", missing_fields)
        result = normalize_categorical(parts[8], RESULT_MAP, "logon_result", missing_fields)

        # 5. Apply orientation filter if configured
        if self.allowed_orientations and orientation not in self.allowed_orientations:
            self.report.filtered_records_count += 1
            return None

        # 6. Apply outcome filter if configured
        if self.filter_failed_logons_only and result != "Failure":
            self.report.filtered_records_count += 1
            return None

        # 7. Duplicate event detection
        if self.deduplicate_events:
            fp = self._compute_event_fingerprint(
                t_sec, src_u, dst_u, src_c, dst_c, auth_type, logon_type, orientation, result
            )
            if fp in self._hash_set:
                self.report.duplicate_records_count += 1
                return None
            else:
                if len(self._recent_event_hashes) >= self.dedup_window_size:
                    oldest = self._recent_event_hashes.popleft()
                    self._hash_set.discard(oldest)
                self._recent_event_hashes.append(fp)
                self._hash_set.add(fp)

        # 8. Ground-truth label mapping & provenance attribution
        rt_match = self.redteam_lookup.get((t_sec, src_u, src_c, dst_c))
        if rt_match is not None:
            if is_cross_host:
                label_cat = LabelCategory.CONFIRMED_LATERAL_MOVEMENT
                is_lm = True
                binary_label = 1
                rule = "redteam_exact_4tuple_cross_host"
                self.report.confirmed_lateral_movement_count += 1
            else:
                label_cat = LabelCategory.OTHER_MALICIOUS
                is_lm = False
                binary_label = 1
                rule = "redteam_exact_4tuple_local_host"
                self.report.other_malicious_count += 1
            matched_rt_str = (
                f"time={rt_match.time}|user={rt_match.user}|"
                f"src={rt_match.source_computer}|dst={rt_match.dest_computer}|"
                f"rt_line={rt_match.line_number}"
            )
        else:
            # Check if this event occurs on a compromised host within its active compromise window
            in_compromised_context = False
            for host in (src_c, dst_c):
                if host in self.host_compromise_windows:
                    w_min, w_max = self.host_compromise_windows[host]
                    # Within 24h window of documented attack on host
                    if (w_min - 86400) <= t_sec <= (w_max + 86400):
                        in_compromised_context = True
                        break

            if in_compromised_context:
                label_cat = LabelCategory.AMBIGUOUS_COMPROMISED_CONTEXT
                is_lm = False
                binary_label = 0  # Not confirmed lateral movement
                rule = "collateral_event_on_compromised_host"
                matched_rt_str = None
                self.report.ambiguous_count += 1
            else:
                label_cat = LabelCategory.BENIGN
                is_lm = False
                binary_label = 0
                rule = "verified_benign_background"
                matched_rt_str = None
                self.report.benign_count += 1

        # 9. Update dataset statistics
        self.report.valid_records_processed += 1
        for mf in missing_fields:
            self.report.missing_by_field[mf] = self.report.missing_by_field.get(mf, 0) + 1

        self.report.auth_type_counts[auth_type] = (
            self.report.auth_type_counts.get(auth_type, 0) + 1
        )
        self.report.logon_type_counts[logon_type] = (
            self.report.logon_type_counts.get(logon_type, 0) + 1
        )
        self.report.orientation_counts[orientation] = (
            self.report.orientation_counts.get(orientation, 0) + 1
        )
        self.report.result_counts[result] = (
            self.report.result_counts.get(result, 0) + 1
        )

        self.report.events_by_day[day] = self.report.events_by_day.get(day, 0) + 1
        self.report.events_by_hour[hour] = self.report.events_by_hour.get(hour, 0) + 1

        self._unique_computers.add(src_c)
        self._unique_computers.add(dst_c)
        self._unique_users.add(src_u)
        self._unique_users.add(dst_u)

        record_id = f"{source_file}:{line_number}"

        return ProcessedAuthEvent(
            record_id=record_id,
            line_number=line_number,
            source_file=source_file,
            time_seconds=t_sec,
            day=day,
            hour_of_day=hour,
            minute_of_day=minute,
            second_of_day=second,
            source_user=src_u,
            dest_user=dst_u,
            source_computer=src_c,
            dest_computer=dst_c,
            is_cross_host=is_cross_host,
            is_machine_account=machine_acct,
            auth_type=auth_type,
            logon_type=logon_type,
            auth_orientation=orientation,
            logon_result=result,
            missing_fields=missing_fields,
            label_category=label_cat,
            is_lateral_movement=is_lm,
            binary_label=binary_label,
            label_rule=rule,
            matched_redteam_record=matched_rt_str,
        )

    def stream_preprocess(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
    ) -> Generator[ProcessedAuthEvent, None, None]:
        """Stream and preprocess input file line-by-line, optionally writing to compressed JSONL."""
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path.resolve()}")

        source_file_name = path.name
        open_in = gzip.open if path.suffix == ".gz" else open

        out_f = None
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_f = gzip.open(out_p, "wt", encoding="utf-8") if str(output_path).endswith(".gz") else open(out_p, "wt", encoding="utf-8")

        count = 0
        try:
            with open_in(path, "rt", encoding="utf-8", errors="replace") as in_f:
                for line_idx, line in enumerate(in_f, start=1):
                    if self.max_events is not None and count >= self.max_events:
                        break

                    processed = self.process_raw_line(
                        line_number=line_idx,
                        line_text=line,
                        source_file=source_file_name,
                    )
                    if processed is not None:
                        if out_f is not None:
                            out_f.write(json.dumps(processed.to_dict()) + "\n")
                        yield processed
                        count += 1
        finally:
            if out_f is not None:
                out_f.close()

            # Finalize unique entity counts
            self.report.unique_computers = len(self._unique_computers)
            self.report.unique_users = len(self._unique_users)

