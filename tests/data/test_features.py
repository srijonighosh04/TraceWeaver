"""Unit tests for causal feature extraction, normalization, and metadata persistence."""

import json
from pathlib import Path
import pytest
import numpy as np

from src.data.schema import LabelCategory, ProcessedAuthEvent
from src.data.features import (
    CausalFeatureExtractor,
    TabularFeatureTransformer,
    extract_features_from_events,
    FEATURE_NAMES,
)


def create_sample_event(
    time_sec: int,
    src: str,
    dst: str,
    user: str = "U1@DOM1",
    auth_type: str = "Kerberos",
    logon_type: str = "Network",
    result: str = "Success",
) -> ProcessedAuthEvent:
    """Helper to create sample ProcessedAuthEvent."""
    return ProcessedAuthEvent(
        record_id=f"rec:{time_sec}",
        line_number=1,
        source_file="test_auth.txt.gz",
        time_seconds=time_sec,
        day=(time_sec - 1) // 86400 + 1,
        hour_of_day=((time_sec - 1) % 86400) // 3600,
        minute_of_day=((time_sec - 1) % 86400) // 60,
        second_of_day=(time_sec - 1) % 86400,
        source_user=user,
        dest_user=user,
        source_computer=src,
        dest_computer=dst,
        is_cross_host=(src != dst),
        is_machine_account=False,
        auth_type=auth_type,
        logon_type=logon_type,
        auth_orientation="LogOn",
        logon_result=result,
        label_category=LabelCategory.BENIGN,
        is_lateral_movement=False,
        binary_label=0,
    )


def test_feature_vector_dimensionality():
    """Verify that every extracted feature vector matches the 25-dimensional contract."""
    extractor = CausalFeatureExtractor()
    ev = create_sample_event(100, "C1", "C2")
    vec = extractor.extract_features(ev)

    assert len(vec) == 25
    assert len(vec) == len(FEATURE_NAMES)


def test_causal_interaction_features():
    """Verify first-contact indicator and time-delta calculation."""
    extractor = CausalFeatureExtractor()

    # First interaction between C1 and C2
    ev1 = create_sample_event(time_sec=1000, src="C1", dst="C2")
    vec1 = extractor.extract_features(ev1, update_state=True)

    # is_first_contact_pair index is 18
    first_contact_idx = FEATURE_NAMES.index("is_first_contact_pair")
    time_delta_idx = FEATURE_NAMES.index("time_delta_pair")

    assert vec1[first_contact_idx] == 1.0
    assert vec1[time_delta_idx] == 0.0

    # Second interaction between C1 and C2 at t=1050 (50 seconds later)
    ev2 = create_sample_event(time_sec=1050, src="C1", dst="C2")
    vec2 = extractor.extract_features(ev2, update_state=True)

    assert vec2[first_contact_idx] == 0.0
    assert vec2[time_delta_idx] == pytest.approx(np.log1p(50), abs=1e-4)


def test_user_host_relationship_features():
    """Verify is_new_host_for_user flag."""
    extractor = CausalFeatureExtractor()
    new_host_idx = FEATURE_NAMES.index("is_new_host_for_user")

    # User U1 connects to C2 for the first time
    ev1 = create_sample_event(100, "C1", "C2", user="U1@DOM1")
    vec1 = extractor.extract_features(ev1, update_state=True)
    assert vec1[new_host_idx] == 1.0

    # User U1 connects to C2 again
    ev2 = create_sample_event(200, "C1", "C2", user="U1@DOM1")
    vec2 = extractor.extract_features(ev2, update_state=True)
    assert vec2[new_host_idx] == 0.0


def test_tabular_transformer_fit_on_train_only():
    """Verify transformer fits strictly on training data and normalizes test data without refitting."""
    # Training data: feature with mean=100, std=10
    X_train = np.zeros((10, len(FEATURE_NAMES)), dtype=np.float32)
    delta_idx = FEATURE_NAMES.index("time_delta_pair")
    X_train[:, delta_idx] = np.array([90, 95, 100, 105, 110, 90, 95, 100, 105, 110], dtype=np.float32)

    transformer = TabularFeatureTransformer()
    X_train_norm = transformer.fit_transform(X_train)

    assert transformer.is_fitted is True
    assert pytest.approx(np.mean(X_train_norm[:, delta_idx]), abs=1e-5) == 0.0
    assert pytest.approx(np.std(X_train_norm[:, delta_idx]), abs=1e-5) == 1.0

    # Test data: normalized using training mean (100) and std
    X_test = np.zeros((2, len(FEATURE_NAMES)), dtype=np.float32)
    X_test[:, delta_idx] = [100.0, 120.0]
    X_test_norm = transformer.transform(X_test)

    # 100 should normalize to 0.0
    assert pytest.approx(X_test_norm[0, delta_idx], abs=1e-5) == 0.0
    # 120 should normalize to > 0.0
    assert X_test_norm[1, delta_idx] > 0.0


def test_transformer_metadata_persistence(tmp_path):
    """Verify serialization and reloading of feature metadata."""
    X = np.random.randn(20, len(FEATURE_NAMES)).astype(np.float32)
    transformer = TabularFeatureTransformer()
    transformer.fit(X)

    meta_file = tmp_path / "feature_metadata.json"
    transformer.save_metadata(meta_file)
    assert meta_file.exists()

    reloaded = TabularFeatureTransformer.load_metadata(meta_file)
    assert reloaded.is_fitted is True
    assert reloaded.feature_names == FEATURE_NAMES
    assert np.allclose(reloaded.means, transformer.means)
    assert np.allclose(reloaded.stds, transformer.stds)

