"""Causal feature engineering and normalization pipeline for TraceWeaver.

Computes point-in-time protocol attributes, causal behavioral interaction frequencies,
user-host relationship metrics, and training-graph topological features without lookahead leakage.
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import numpy as np

from src.data.schema import LabelCategory, ProcessedAuthEvent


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
    "UNKNOWN",
]

FEATURE_NAMES = [
    # Point-in-time Protocol features (15 dims)
    "auth_type_Kerberos",
    "auth_type_NTLM",
    "auth_type_Negotiate",
    "auth_type_MICROSOFT_AUTH_PKG",
    "auth_type_Other",
    "auth_type_UNKNOWN",
    "logon_type_Network",
    "logon_type_Interactive",
    "logon_type_RemoteInteractive",
    "logon_type_Batch",
    "logon_type_Service",
    "logon_type_UNKNOWN",
    "is_logon_orientation",
    "is_success",
    "is_cross_host",
    # Causal Behavioral & Interaction features (6 dims)
    "diurnal_sin",
    "diurnal_cos",
    "time_delta_pair",
    "is_first_contact_pair",
    "src_historical_out_volume",
    "dst_historical_in_volume",
    # Historical User-Host Relationship features (2 dims)
    "is_new_host_for_user",
    "user_historical_host_count",
    # Graph-derived topological features (2 dims)
    "src_training_out_degree",
    "dst_training_in_degree",
]


class CausalFeatureExtractor:
    """Extracts strictly causal tabular feature vectors from streaming authentication events."""

    def __init__(self, training_degrees: Optional[Dict[str, Tuple[float, float]]] = None):
        """Args:

        training_degrees: Optional dictionary mapping host -> (out_degree, in_degree)
                          computed strictly from the training graph snapshot.
        """
        self.training_degrees = training_degrees or {}

        # Causal state trackers
        self.pair_last_time: Dict[Tuple[str, str], int] = {}
        self.host_out_counts: Dict[str, int] = collections.defaultdict(int)
        self.host_in_counts: Dict[str, int] = collections.defaultdict(int)
        self.user_seen_hosts: Dict[str, Set[str]] = collections.defaultdict(set)

    def extract_features(
        self, ev: ProcessedAuthEvent, update_state: bool = True
    ) -> List[float]:
        """Compute the 25-dimensional feature vector for an authentication event.

        Strictly prevents lookahead leakage: features are evaluated against historical
        state prior to recording the current event.
        """
        feat: List[float] = []

        # 1. auth_type one-hot (6 dims)
        at = ev.auth_type
        if at == "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0":
            mapped_at = "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"
        elif at in ["Kerberos", "NTLM", "Negotiate", "UNKNOWN"]:
            mapped_at = at
        else:
            mapped_at = "Other"
        feat.extend([1.0 if mapped_at == cat else 0.0 for cat in AUTH_TYPE_CATEGORIES])

        # 2. logon_type one-hot (6 dims)
        lt = ev.logon_type if ev.logon_type in ["Network", "Interactive", "RemoteInteractive", "Batch", "Service", "UNKNOWN"] else "UNKNOWN"
        feat.extend([1.0 if lt == cat else 0.0 for cat in LOGON_TYPE_CATEGORIES])

        # 3. Protocol flags (3 dims)
        feat.append(1.0 if ev.auth_orientation == "LogOn" else 0.0)
        feat.append(1.0 if ev.logon_result == "Success" else 0.0)
        feat.append(1.0 if ev.is_cross_host else 0.0)

        # 4. Circular Diurnal Features (2 dims)
        second_of_day = ev.second_of_day
        angle = (2.0 * math.pi * second_of_day) / 86400.0
        feat.append(math.sin(angle))
        feat.append(math.cos(angle))

        # 5. Causal Pair Interaction Features (2 dims)
        pair_key = (ev.source_computer, ev.dest_computer)
        if pair_key in self.pair_last_time:
            prev_t = self.pair_last_time[pair_key]
            delta_sec = max(0, ev.time_seconds - prev_t)
            feat.append(math.log1p(delta_sec))
            feat.append(0.0)  # is_first_contact_pair = False
        else:
            feat.append(0.0)
            feat.append(1.0)  # is_first_contact_pair = True

        # 6. Historical Host Volume Features (2 dims)
        src_out = self.host_out_counts.get(ev.source_computer, 0)
        dst_in = self.host_in_counts.get(ev.dest_computer, 0)
        feat.append(math.log1p(src_out))
        feat.append(math.log1p(dst_in))

        # 7. User-Host Relationship Features (2 dims)
        user_hosts = self.user_seen_hosts.get(ev.source_user, set())
        is_new_host = 1.0 if ev.dest_computer not in user_hosts else 0.0
        feat.append(is_new_host)
        feat.append(math.log1p(len(user_hosts)))

        # 8. Graph-Derived Topological Features (2 dims)
        src_deg = self.training_degrees.get(ev.source_computer, (0.0, 0.0))[0]
        dst_deg = self.training_degrees.get(ev.dest_computer, (0.0, 0.0))[1]
        feat.append(math.log1p(src_deg))
        feat.append(math.log1p(dst_deg))

        # Update causal state if requested
        if update_state:
            self.pair_last_time[pair_key] = ev.time_seconds
            self.host_out_counts[ev.source_computer] += 1
            self.host_in_counts[ev.dest_computer] += 1
            self.user_seen_hosts[ev.source_user].add(ev.dest_computer)

        return feat


class TabularFeatureTransformer:
    """Standardizes continuous features strictly using parameters learned from training data."""

    def __init__(self):
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.means: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.stds: np.ndarray = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.is_fitted: bool = False

        # Indices of continuous numerical features to standardize (exclude binary one-hots)
        self.continuous_indices: List[int] = [
            15, 16, 17, 19, 20, 22, 23, 24
        ]

    def fit(self, X: np.ndarray) -> TabularFeatureTransformer:
        """Compute mean and std for continuous features strictly on training data."""
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected X with shape (N, {len(self.feature_names)}), got {X.shape}")

        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)
        # Avoid division by zero
        self.stds[self.stds < 1e-6] = 1.0
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply learned standardization parameters to feature matrix."""
        if not self.is_fitted:
            raise RuntimeError("Transformer must be fitted on training data before transform.")
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected X with shape (N, {len(self.feature_names)}), got {X.shape}")

        X_norm = X.copy()
        for idx in self.continuous_indices:
            X_norm[:, idx] = (X[:, idx] - self.means[idx]) / self.stds[idx]

        return X_norm.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict[str, Any]:
        """Convert learned transformation parameters to dictionary."""
        return {
            "is_fitted": self.is_fitted,
            "feature_names": self.feature_names,
            "num_features": len(self.feature_names),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "continuous_indices": self.continuous_indices,
        }

    def save_metadata(self, output_path: str | Path) -> None:
        """Save feature transformation metadata to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_metadata(cls, input_path: str | Path) -> TabularFeatureTransformer:
        """Instantiate a transformer from serialized JSON metadata."""
        path = Path(input_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        transformer = cls()
        transformer.feature_names = data["feature_names"]
        transformer.means = np.array(data["means"], dtype=np.float32)
        transformer.stds = np.array(data["stds"], dtype=np.float32)
        transformer.continuous_indices = data["continuous_indices"]
        transformer.is_fitted = data["is_fitted"]
        return transformer


def extract_features_from_events(
    events: Iterable[ProcessedAuthEvent],
    extractor: Optional[CausalFeatureExtractor] = None,
    transformer: Optional[TabularFeatureTransformer] = None,
    fit_transformer: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract, normalize, and return feature matrix X, labels y, and record IDs.

    Args:
        events: Stream or list of ProcessedAuthEvent.
        extractor: Optional initialized CausalFeatureExtractor.
        transformer: Optional TabularFeatureTransformer.
        fit_transformer: Whether to fit the transformer on this data (train only!).

    Returns:
        (X, y, record_ids)
    """
    if extractor is None:
        extractor = CausalFeatureExtractor()

    features_list: List[List[float]] = []
    labels_list: List[float] = []
    record_ids: List[str] = []

    for ev in events:
        feat = extractor.extract_features(ev, update_state=True)
        # Binary label: 1.0 strictly for confirmed lateral movement
        label = 1.0 if ev.label_category == LabelCategory.CONFIRMED_LATERAL_MOVEMENT else 0.0

        features_list.append(feat)
        labels_list.append(label)
        record_ids.append(ev.record_id)

    if not features_list:
        X = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        y = np.empty((0,), dtype=np.float32)
        return X, y, record_ids

    X = np.array(features_list, dtype=np.float32)
    y = np.array(labels_list, dtype=np.float32)

    if transformer is not None:
        if fit_transformer:
            X = transformer.fit_transform(X)
        else:
            X = transformer.transform(X)

    return X, y, record_ids

