"""Specialized evaluation metrics for rare-event lateral movement detection."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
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
    valid_indices = np.where(tpr >= target_recall)[0]
    if len(valid_indices) == 0:
        return 1.0
    return float(fpr[valid_indices[0]])


def select_decision_threshold(
    y_val: np.ndarray,
    y_val_score: np.ndarray,
    method: str = "optimal_f1",
    target_recall: float = 0.95,
) -> float:
    """Select decision threshold strictly on validation data.

    Methods:
        - 'optimal_f1': Maximizes F1 score across PR curve.
        - 'target_recall': Selects lowest threshold achieving target_recall.
        - 'fixed_05': Fixed standard threshold 0.5.
    """
    if method == "fixed_05":
        return 0.5

    y_val = np.asarray(y_val, dtype=int)
    y_val_score = np.asarray(y_val_score, dtype=float)

    if len(np.unique(y_val)) < 2:
        return 0.5

    if method == "optimal_f1":
        precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_score)
        # Avoid division by zero
        f1_scores = np.zeros_like(thresholds)
        for i in range(len(thresholds)):
            p = precisions[i]
            r = recalls[i]
            if (p + r) > 0:
                f1_scores[i] = 2.0 * (p * r) / (p + r)
        best_idx = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
        return float(thresholds[best_idx]) if len(thresholds) > 0 else 0.5

    elif method == "target_recall":
        precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_score)
        # thresholds is 1 element shorter than recalls
        valid_indices = np.where(recalls[:-1] >= target_recall)[0]
        if len(valid_indices) > 0:
            # Pick highest threshold that still maintains target recall
            best_idx = valid_indices[-1]
            return float(thresholds[best_idx])
        return 0.1

    return 0.5


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    decision_threshold: float = 0.5,
    k_thresholds: Optional[List[int]] = None,
    fixed_recall_levels: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Compute full suite of classification, ranking, and error metrics."""
    k_thresholds = k_thresholds or [10, 50, 100]
    fixed_recall_levels = fixed_recall_levels or [0.90, 0.95]

    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= decision_threshold).astype(int)

    # Confusion matrix elements
    if len(np.unique(y_true)) > 1:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    else:
        # Fallback for single-class cases
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    pos_prevalence = float(np.mean(y_true)) if len(y_true) > 0 else 0.0

    # Per-class metrics
    p_neg = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    r_neg = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_neg = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    p_pos = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    r_pos = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    metrics: Dict[str, Any] = {
        "decision_threshold": float(decision_threshold),
        "class_prevalence": pos_prevalence,
        "auprc": compute_auprc(y_true, y_score),
        "auroc": compute_auroc(y_true, y_score),
        "precision": p_pos,
        "recall": r_pos,
        "f1_score": f1_pos,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "per_class": {
            "benign_class_0": {"precision": p_neg, "recall": r_neg, "f1": f1_neg},
            "lateral_movement_class_1": {"precision": p_pos, "recall": r_pos, "f1": f1_pos},
        },
    }

    for k in k_thresholds:
        metrics[f"precision_at_{k}"] = compute_precision_at_k(y_true, y_score, k)
        metrics[f"recall_at_{k}"] = compute_recall_at_k(y_true, y_score, k)

    for rec_target in fixed_recall_levels:
        rec_pct = int(rec_target * 100)
        metrics[f"fpr_at_{rec_pct}_recall"] = compute_fpr_at_recall(y_true, y_score, rec_target)

    return metrics


def compute_all_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_thresholds: Optional[List[int]] = None,
    fixed_recall_levels: Optional[List[float]] = None,
    decision_threshold: float = 0.5,
) -> Dict[str, float]:
    """Backwards-compatible wrapper returning float dictionary."""
    full = compute_comprehensive_metrics(
        y_true, y_score, decision_threshold, k_thresholds, fixed_recall_levels
    )
    # Filter only float/int keys for backwards compatibility
    return {k: v for k, v in full.items() if isinstance(v, (float, int))}

