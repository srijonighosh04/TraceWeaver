"""Unit tests for traditional machine learning baseline detectors and experiment runners."""

from pathlib import Path
import pytest
import numpy as np

from src.models.baselines import (
    DummyDetector,
    LogisticRegressionDetector,
    RandomForestDetector,
    XGBoostDetector,
)
from src.evaluation.metrics import (
    compute_comprehensive_metrics,
    select_decision_threshold,
)
from src.experiments.config import BaselineExperimentConfig
from src.experiments.baseline_runner import BaselineExperimentRunner


@pytest.fixture
def sample_dataset():
    """Deterministic synthetic classification dataset with rare positive class."""
    rng = np.random.default_rng(42)
    N_train, N_val, N_test = 200, 50, 50
    D = 10

    # 10 features, 5% positive class
    X_train = rng.normal(0, 1, size=(N_train, D)).astype(np.float32)
    y_train = (rng.uniform(0, 1, size=N_train) < 0.05).astype(int)
    # Ensure at least 3 positives
    y_train[0:3] = 1

    X_val = rng.normal(0, 1, size=(N_val, D)).astype(np.float32)
    y_val = (rng.uniform(0, 1, size=N_val) < 0.05).astype(int)
    y_val[0:2] = 1

    X_test = rng.normal(0, 1, size=(N_test, D)).astype(np.float32)
    y_test = (rng.uniform(0, 1, size=N_test) < 0.05).astype(int)
    y_test[0:2] = 1

    feature_names = [f"feat_{i}" for i in range(D)]

    return X_train, y_train, X_val, y_val, X_test, y_test, feature_names


def test_dummy_detector(sample_dataset):
    """Verify DummyDetector runs and outputs valid probabilities."""
    X_train, y_train, _, _, X_test, _, _ = sample_dataset
    model = DummyDetector(strategy="stratified", random_seed=42)
    model.fit(X_train, y_train)

    assert model.is_fitted is True
    probs = model.predict_proba(X_test)
    assert len(probs) == len(X_test)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_logistic_regression_detector(sample_dataset):
    """Verify LogisticRegressionDetector fits, predicts, and extracts feature importances."""
    X_train, y_train, _, _, X_test, _, feat_names = sample_dataset
    model = LogisticRegressionDetector(C=1.0, random_seed=42)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    assert len(probs) == len(X_test)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    importances = model.get_feature_importance(feat_names)
    assert len(importances) == len(feat_names)
    assert all(isinstance(v, float) for v in importances.values())


def test_random_forest_detector(sample_dataset):
    """Verify RandomForestDetector fits, predicts, and extracts feature importances."""
    X_train, y_train, _, _, X_test, _, feat_names = sample_dataset
    model = RandomForestDetector(n_estimators=10, max_depth=4, random_seed=42)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    assert len(probs) == len(X_test)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    importances = model.get_feature_importance(feat_names)
    assert len(importances) == len(feat_names)
    assert np.isclose(sum(importances.values()), 1.0, atol=1e-4)


def test_xgboost_detector(sample_dataset):
    """Verify XGBoostDetector fits, predicts, and extracts feature importances."""
    X_train, y_train, _, _, X_test, _, feat_names = sample_dataset
    model = XGBoostDetector(n_estimators=10, max_depth=3, random_seed=42)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    assert len(probs) == len(X_test)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    importances = model.get_feature_importance(feat_names)
    assert len(importances) == len(feat_names)


def test_validation_threshold_selection(sample_dataset):
    """Verify decision threshold is selected strictly from validation data."""
    _, _, _, y_val, _, _, _ = sample_dataset
    # Generate mock probabilities
    val_probs = np.linspace(0.1, 0.9, len(y_val))

    th_f1 = select_decision_threshold(y_val, val_probs, method="optimal_f1")
    assert 0.0 <= th_f1 <= 1.0

    th_rec = select_decision_threshold(y_val, val_probs, method="target_recall", target_recall=0.90)
    assert 0.0 <= th_rec <= 1.0


def test_baseline_experiment_runner_end_to_end(sample_dataset, tmp_path):
    """Verify complete lifecycle run of an experiment and artifact persistence."""
    X_train, y_train, X_val, y_val, X_test, y_test, feat_names = sample_dataset

    config = BaselineExperimentConfig(
        experiment_id="test_rf_run",
        model_type="random_forest",
        model_params={"n_estimators": 10, "max_depth": 3},
        threshold_method="optimal_f1",
        random_seed=42,
    )

    runner = BaselineExperimentRunner()
    results = runner.run_experiment(
        config=config,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feat_names,
        output_dir=tmp_path,
    )

    assert "test_metrics" in results
    assert "training_time_seconds" in results
    assert "confusion_matrix" in results["test_metrics"]
    assert (tmp_path / "test_rf_run" / "config.json").exists()
    assert (tmp_path / "test_rf_run" / "metrics.json").exists()
    assert (tmp_path / "test_rf_run" / "predictions.npz").exists()

