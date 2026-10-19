"""Specialized evaluation metrics for rare-event lateral movement detection."""

from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Area Under the Precision-Recall Curve (Average Precision).

    Essential for evaluating rare lateral movement events with extreme class imbalance.
    """
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Area Under Receiver Operating Characteristic Curve."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def compute_precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Calculate Precision@k: fraction of true positives among the top-k highest scoring predictions."""
    if k <= 0 or len(y_score) == 0:
        return 0.0
    k = min(k, len(y_score))
    top_k_indices = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[top_k_indices]))


def compute_recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Calculate Recall@k: fraction of total positives captured in top-k highest scoring predictions."""
    total_positives = int(np.sum(y_true))
    if total_positives == 0:
        return float("nan")
    k = min(max(k, 1), len(y_score))
    top_k_indices = np.argsort(y_score)[::-1][:k]
    positives_in_top_k = int(np.sum(y_true[top_k_indices]))
    return float(positives_in_top_k / total_positives)


def compute_fpr_at_recall(
    y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.95
) -> float:
    """Compute False Positive Rate (FPR) at a specific target recall level.

    In enterprise SOCs, detection algorithms are typically operated at a high recall regime
    (e.g., 90% or 95%). A lower FPR at target recall indicates far fewer false alarms for analysts.
    """
    if len(np.unique(y_true)) < 2:
        return float("nan")

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    # Find indices where TPR >= target_recall
    valid_indices = np.where(tpr >= target_recall)[0]
    if len(valid_indices) == 0:
        return 1.0  # Cannot achieve target recall without maximum FPR
    return float(fpr[valid_indices[0]])


def compute_all_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_thresholds: Optional[List[int]] = None,
    fixed_recall_levels: Optional[List[float]] = None,
    decision_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute comprehensive performance metrics dictionary."""
    k_thresholds = k_thresholds or [10, 50, 100]
    fixed_recall_levels = fixed_recall_levels or [0.90, 0.95]

    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= decision_threshold).astype(int)

    metrics: Dict[str, float] = {
        "auprc": compute_auprc(y_true, y_score),
        "auroc": compute_auroc(y_true, y_score),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    for k in k_thresholds:
        metrics[f"precision_at_{k}"] = compute_precision_at_k(y_true, y_score, k)
        metrics[f"recall_at_{k}"] = compute_recall_at_k(y_true, y_score, k)

    for rec_target in fixed_recall_levels:
        rec_pct = int(rec_target * 100)
        metrics[f"fpr_at_{rec_pct}_recall"] = compute_fpr_at_recall(y_true, y_score, rec_target)

    return metrics
