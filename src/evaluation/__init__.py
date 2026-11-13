"""Evaluation metrics, statistical testing, and benchmarking utilities for TraceWeaver."""

from src.evaluation.metrics import (
    compute_all_metrics,
    compute_auprc,
    compute_auroc,
    compute_fpr_at_recall,
    compute_precision_at_k,
    compute_recall_at_k,
    select_decision_threshold,
)
from src.evaluation.statistical_testing import (
    paired_cluster_bootstrap_ci,
    paired_permutation_test,
    mcnemars_test,
    benjamini_hochberg_correction,
    compute_effect_sizes,
    campaign_level_detection_analysis,
)

__all__ = [
    "compute_all_metrics",
    "compute_auprc",
    "compute_auroc",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_fpr_at_recall",
    "select_decision_threshold",
    "paired_cluster_bootstrap_ci",
    "paired_permutation_test",
    "mcnemars_test",
    "benjamini_hochberg_correction",
    "compute_effect_sizes",
    "campaign_level_detection_analysis",
]
