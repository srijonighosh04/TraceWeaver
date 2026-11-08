"""Schema definitions, enumerations, and data contracts for TraceWeaver."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class LabelCategory(str, Enum):
    """Fine-grained classification of event ground-truth labels.

    Explicitly distinguishes lateral movement traversals from local compromise,
    ambiguous background noise on compromised hosts, and verified benign traffic.
    """
    CONFIRMED_LATERAL_MOVEMENT = "confirmed_lateral_movement"
    OTHER_MALICIOUS = "other_malicious"
    AMBIGUOUS_COMPROMISED_CONTEXT = "ambiguous_compromised_context"
    BENIGN = "benign"
    UNDETERMINED = "undetermined"


class AuthType(str, Enum):
    """Authentication protocol enumeration."""
    KERBEROS = "Kerberos"
    NTLM = "NTLM"
    NEGOTIATE = "Negotiate"
    MICROSOFT_AUTH_PKG = "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"
    OTHER = "Other"
    UNKNOWN = "UNKNOWN"


class LogonType(str, Enum):
    """Windows logon method enumeration."""
    NETWORK = "Network"
    INTERACTIVE = "Interactive"
    REMOTE_INTERACTIVE = "RemoteInteractive"
    BATCH = "Batch"
    SERVICE = "Service"
    UNLOCK = "Unlock"
    NETWORK_CLEARTEXT = "NetworkCleartext"
    NEW_CREDENTIALS = "NewCredentials"
    CACHED_INTERACTIVE = "CachedInteractive"
    OTHER = "Other"
    UNKNOWN = "UNKNOWN"


class AuthOrientation(str, Enum):
    """Authentication lifecycle phase enumeration."""
    LOGON = "LogOn"
    LOGOFF = "LogOff"
    TGS = "TGS"
    AUTHMAP = "AuthMap"
    UNKNOWN = "UNKNOWN"


class LogonResult(str, Enum):
    """Logon outcome enumeration."""
    SUCCESS = "Success"
    FAILURE = "Failure"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class RedTeamEvent:
    """Ground-truth malicious compromise event recorded during penetration testing."""
    time: int
    user: str
    source_computer: str
    dest_computer: str
    line_number: int = 0
    is_multi_hop_candidate: bool = False


@dataclass(frozen=True)
class RawAuthEvent:
    """Raw unnormalized authentication record directly parsed from CSV line."""
    line_number: int
    time_raw: str
    source_user_raw: str
    dest_user_raw: str
    source_computer_raw: str
    dest_computer_raw: str
    auth_type_raw: str
    logon_type_raw: str
    auth_orientation_raw: str
    logon_result_raw: str


@dataclass
class ProcessedAuthEvent:
    """Normalized, validated, and enriched authentication event with complete provenance."""
    record_id: str
    line_number: int
    source_file: str

    # Normalized timestamps
    time_seconds: int
    day: int
    hour_of_day: int
    minute_of_day: int
    second_of_day: int

    # Normalized entity identifiers
    source_user: str
    dest_user: str
    source_computer: str
    dest_computer: str
    is_cross_host: bool
    is_machine_account: bool

    # Normalized categorical attributes
    auth_type: str
    logon_type: str
    auth_orientation: str
    logon_result: str

    # Missing value indicators
    missing_fields: List[str] = field(default_factory=list)

    # Ground-truth label & provenance
    label_category: LabelCategory = LabelCategory.BENIGN
    is_lateral_movement: bool = False
    binary_label: int = 0
    label_rule: str = "benign_default"
    matched_redteam_record: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "record_id": self.record_id,
            "line_number": self.line_number,
            "source_file": self.source_file,
            "time_seconds": self.time_seconds,
            "day": self.day,
            "hour_of_day": self.hour_of_day,
            "minute_of_day": self.minute_of_day,
            "second_of_day": self.second_of_day,
            "source_user": self.source_user,
            "dest_user": self.dest_user,
            "source_computer": self.source_computer,
            "dest_computer": self.dest_computer,
            "is_cross_host": self.is_cross_host,
            "is_machine_account": self.is_machine_account,
            "auth_type": self.auth_type,
            "logon_type": self.logon_type,
            "auth_orientation": self.auth_orientation,
            "logon_result": self.logon_result,
            "missing_fields": self.missing_fields,
            "label_category": self.label_category.value,
            "is_lateral_movement": self.is_lateral_movement,
            "binary_label": self.binary_label,
            "label_rule": self.label_rule,
            "matched_redteam_record": self.matched_redteam_record,
        }


@dataclass
class ValidationReport:
    """Summary of data quality, missingness, and schema validation metrics."""
    total_records_read: int = 0
    valid_records_processed: int = 0
    schema_errors_count: int = 0
    duplicate_records_count: int = 0
    filtered_records_count: int = 0

    # Label distribution counts
    confirmed_lateral_movement_count: int = 0
    other_malicious_count: int = 0
    ambiguous_count: int = 0
    benign_count: int = 0
    undetermined_count: int = 0

    # Missing value counters by field
    missing_by_field: Dict[str, int] = field(default_factory=dict)

    # Categorical distributions
    auth_type_counts: Dict[str, int] = field(default_factory=dict)
    logon_type_counts: Dict[str, int] = field(default_factory=dict)
    orientation_counts: Dict[str, int] = field(default_factory=dict)
    result_counts: Dict[str, int] = field(default_factory=dict)

    # Temporal counts
    events_by_day: Dict[int, int] = field(default_factory=dict)
    events_by_hour: Dict[int, int] = field(default_factory=dict)

    # Entity counts
    unique_computers: int = 0
    unique_users: int = 0

    def calculate_imbalance_ratio(self) -> float:
        """Calculate confirmed lateral movement positive ratio."""
        if self.valid_records_processed == 0:
            return 0.0
        return self.confirmed_lateral_movement_count / self.valid_records_processed

