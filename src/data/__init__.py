"""Data ingestion, schema validation, normalization, feature engineering, and splitting for TraceWeaver."""

from src.data.config import TraceWeaverConfig, load_config
from src.data.loader import (
    AuthRecord,
    RedTeamRecord,
    stream_auth_events,
    load_redteam_events,
    generate_synthetic_auth_events,
)
from src.data.schema import (
    LabelCategory,
    AuthType,
    LogonType,
    AuthOrientation,
    LogonResult,
    RawAuthEvent,
    ProcessedAuthEvent,
    RedTeamEvent,
    ValidationReport,
)
from src.data.normalizer import (
    normalize_timestamp,
    normalize_computer_id,
    normalize_user_id,
    is_machine_account,
)
from src.data.preprocessor import DataPreprocessor
from src.data.audit import LabelAuditor, LabelAuditSummary
from src.data.features import (
    CausalFeatureExtractor,
    TabularFeatureTransformer,
    extract_features_from_events,
    FEATURE_NAMES,
)
from src.data.splits import (
    DatasetSplits,
    ChronologicalSplitter,
    InductiveHostSplitter,
    compute_class_imbalance_weights,
    verify_chronological_leakage,
    verify_inductive_isolation,
    save_split_manifest,
)

__all__ = [
    "TraceWeaverConfig",
    "load_config",
    "AuthRecord",
    "RedTeamRecord",
    "stream_auth_events",
    "load_redteam_events",
    "generate_synthetic_auth_events",
    "LabelCategory",
    "AuthType",
    "LogonType",
    "AuthOrientation",
    "LogonResult",
    "RawAuthEvent",
    "ProcessedAuthEvent",
    "RedTeamEvent",
    "ValidationReport",
    "normalize_timestamp",
    "normalize_computer_id",
    "normalize_user_id",
    "is_machine_account",
    "DataPreprocessor",
    "LabelAuditor",
    "LabelAuditSummary",
    "CausalFeatureExtractor",
    "TabularFeatureTransformer",
    "extract_features_from_events",
    "FEATURE_NAMES",
    "DatasetSplits",
    "ChronologicalSplitter",
    "InductiveHostSplitter",
    "compute_class_imbalance_weights",
    "verify_chronological_leakage",
    "verify_inductive_isolation",
    "save_split_manifest",
]
