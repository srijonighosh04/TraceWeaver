"""Unit tests for the statistical testing framework."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation.statistical_testing import (
    paired_cluster_bootstrap_ci,
    paired_permutation_test,
    mcnemars_test,
    benjamini_hochberg_correction,
    compute_effect_sizes,
    campaign_level_detection_analysis,
)


@pytest.fixture
def mock_evaluation_data():
    """Generate paired predictions and cluster labels for testing."""
    rng = np.random.RandomState(42)
    N = 100
    y_true = np.zeros(N, dtype=int)
    y_true[:10] = 1  # 10 positives

    # Model A: strong predictor (AUPRC ~ 0.9)
    scores_a = rng.uniform(0.0, 0.2, size=N)
    scores_a[:10] = rng.uniform(0.7, 0.99, size=10)

    # Model B: weaker predictor (AUPRC ~ 0.4)
    scores_b = rng.uniform(0.0, 0.4, size=N)
    scores_b[:5] = rng.uniform(0.6, 0.9, size=5)
    scores_b[5:10] = rng.uniform(0.1, 0.3, size=5)

    # Clusters: 10 clusters (e.g. host pairs)
    clusters = np.repeat(np.arange(10), 10)

    return y_true, scores_a, scores_b, clusters


def test_paired_cluster_bootstrap_ci(mock_evaluation_data):
    """Test cluster bootstrap confidence interval calculation."""
    y_true, scores_a, scores_b, clusters = mock_evaluation_data
    metric_fn = average_precision_score

    res = paired_cluster_bootstrap_ci(
        y_true=y_true,
        scores_a=scores_a,
        scores_b=scores_b,
        clusters=clusters,
        metric_fn=metric_fn,
        n_bootstraps=200,
        ci_level=0.95,
        random_seed=42,
    )

    assert "point_diff" in res
    assert "ci_lower" in res
    assert "ci_upper" in res
    assert res["point_diff"] > 0.0  # Model A is strictly better
    assert res["ci_lower"] <= res["ci_upper"]
    assert 0.0 <= res["p_value"] <= 1.0


def test_paired_permutation_test(mock_evaluation_data):
    """Test paired permutation testing under null exchangeability."""
    y_true, scores_a, scores_b, clusters = mock_evaluation_data
    metric_fn = average_precision_score

    res = paired_permutation_test(
        y_true=y_true,
        scores_a=scores_a,
        scores_b=scores_b,
        metric_fn=metric_fn,
        clusters=clusters,
        n_permutations=200,
        random_seed=42,
    )

    assert "observed_diff" in res
    assert "p_value" in res
    assert res["observed_diff"] > 0.0
    assert 0.0 <= res["p_value"] <= 1.0


def test_mcnemars_test_exact_and_chi2():
    """Test McNemar test on small sample (exact binomial) and large sample (chi-square)."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    preds_a = np.array([1, 1, 1, 0, 0, 0, 0, 0])  # 1 error
    preds_b = np.array([0, 0, 1, 0, 0, 0, 0, 1])  # 3 errors

    res_small = mcnemars_test(y_true, preds_a, preds_b)
    assert res_small["test_type"] == "exact_binomial"
    assert res_small["p_value"] > 0.0
    assert "contingency_table" in res_small

    # Large sample test
    y_large = np.zeros(100, dtype=int)
    y_large[:20] = 1
    preds_large_a = y_large.copy()
    preds_large_b = y_large.copy()
    # Create 30 discordant pairs
    preds_large_b[:15] = 0
    preds_large_b[20:35] = 1

    res_large = mcnemars_test(y_large, preds_large_a, preds_large_b)
    assert res_large["test_type"] == "continuity_corrected_chi2"
    assert res_large["chi2_statistic"] > 0.0


def test_benjamini_hochberg_correction():
    """Test FDR correction on raw p-values."""
    raw_p = [0.001, 0.01, 0.04, 0.20, 0.80]
    res = benjamini_hochberg_correction(raw_p, alpha=0.05)

    assert len(res) == len(raw_p)
    # Monotonicity of adjusted p-values
    adj_p = [r["adjusted_p_value"] for r in res]
    assert adj_p[0] <= adj_p[1] <= adj_p[2]
    assert res[0]["significant_at_alpha"] is True


def test_compute_effect_sizes(mock_evaluation_data):
    """Test Cliff's delta and Cohen's d computation."""
    _, scores_a, scores_b, _ = mock_evaluation_data
    effects = compute_effect_sizes(scores_a, scores_b)

    assert "cliffs_delta" in effects
    assert "cohens_d" in effects
    assert -1.0 <= effects["cliffs_delta"] <= 1.0


def test_campaign_level_detection():
    """Test campaign-level grouping and recall."""
    class DummyEvent:
        def __init__(self, t):
            self.time_seconds = t

    events = [DummyEvent(100), DummyEvent(200), DummyEvent(86400 * 2)]
    y_true = np.array([1, 1, 1])
    preds_dict = {
        "Model A": np.array([0, 1, 1]),  # Detects Day 1 campaign on 2nd hop, Day 3 on 1st hop
        "Model B": np.array([0, 0, 0]),  # Misses all
    }

    summary = campaign_level_detection_analysis(y_true, preds_dict, events)
    assert summary["total_attack_campaigns"] == 2
    assert summary["model_campaign_recall"]["Model A"]["campaign_recall"] == 1.0
    assert summary["model_campaign_recall"]["Model B"]["campaign_recall"] == 0.0

