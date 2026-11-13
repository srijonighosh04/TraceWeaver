"""Statistical testing framework for TraceWeaver evaluations.

Provides:
- Cluster-robust paired bootstrap confidence intervals (resampling by host-pair / campaign)
- Paired permutation tests under null exchangeability
- McNemar's test with continuity correction and exact binomial calculation
- Multiple comparisons correction (Benjamini-Hochberg FDR & Holm-Bonferroni)
- Effect size measures (Cliff's delta, Cohen's d, Odds Ratios)
- Multi-hop campaign-level detection analysis
"""

from __future__ import annotations

import collections
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import scipy.stats as st
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def paired_cluster_bootstrap_ci(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    clusters: Sequence[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Compute cluster-robust paired bootstrap confidence interval for difference (A - B).

    Resamples clusters (e.g. host-pairs or user sessions) with replacement to account
    for intra-cluster event correlation and observation dependence.

    Args:
        y_true: Ground truth binary labels [N].
        scores_a: Predicted scores/probs from Model A [N].
        scores_b: Predicted scores/probs from Model B [N].
        clusters: Cluster identifier for each event [N] (e.g. host pair (src, dst)).
        metric_fn: Function metric(y_true, scores) -> float (e.g. compute_auprc).
        n_bootstraps: Number of bootstrap cluster resamples.
        ci_level: Confidence level (e.g. 0.95 for 95% CI).
        random_seed: Deterministic random seed.

    Returns:
        Dictionary with point_diff, ci_lower, ci_upper, std_err, and bootstrap p-value.
    """
    rng = np.random.RandomState(random_seed)
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)
    clusters = np.asarray(clusters)

    val_a = metric_fn(y_true, scores_a)
    val_b = metric_fn(y_true, scores_b)
    point_diff = float(val_a - val_b)

    # Group event indices by cluster
    unique_clusters = np.unique(clusters)
    num_clusters = len(unique_clusters)
    cluster_to_indices = collections.defaultdict(list)
    for idx, c in enumerate(clusters):
        cluster_to_indices[c].append(idx)

    boot_diffs = []
    for _ in range(n_bootstraps):
        sampled_clusters = rng.choice(unique_clusters, size=num_clusters, replace=True)
        sample_indices = []
        for c in sampled_clusters:
            sample_indices.extend(cluster_to_indices[c])

        sample_indices = np.array(sample_indices, dtype=int)
        y_samp = y_true[sample_indices]

        # Only evaluate if both classes are present in the sample
        if len(np.unique(y_samp)) < 2:
            continue

        sa_samp = scores_a[sample_indices]
        sb_samp = scores_b[sample_indices]

        try:
            m_a = metric_fn(y_samp, sa_samp)
            m_b = metric_fn(y_samp, sb_samp)
            boot_diffs.append(m_a - m_b)
        except Exception:
            continue

    if len(boot_diffs) < 50:
        # Fallback if too few valid resamples
        return {
            "point_diff": point_diff,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "std_err": float("nan"),
            "p_value": float("nan"),
        }

    boot_diffs = np.array(boot_diffs)
    alpha = 1.0 - ci_level
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    ci_lower = float(np.percentile(boot_diffs, lower_pct))
    ci_upper = float(np.percentile(boot_diffs, upper_pct))
    std_err = float(np.std(boot_diffs))

    # Two-sided bootstrap p-value under null diff = 0
    # Fraction of bootstrap differences on opposite side of zero
    if point_diff >= 0:
        p_val = 2.0 * np.mean(boot_diffs <= 0.0)
    else:
        p_val = 2.0 * np.mean(boot_diffs >= 0.0)
    p_val = float(np.clip(p_val, 1.0 / len(boot_diffs), 1.0))

    return {
        "point_diff": point_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std_err": std_err,
        "p_value": p_val,
    }


def paired_permutation_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    clusters: Optional[Sequence[Any]] = None,
    n_permutations: int = 2000,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Execute paired permutation test under null hypothesis of interchangeable predictions.

    If clusters are provided, scores are swapped at the cluster level.

    Args:
        y_true: Ground truth labels.
        scores_a: Predictions from Model A.
        scores_b: Predictions from Model B.
        metric_fn: Evaluation metric function.
        clusters: Optional cluster grouping.
        n_permutations: Number of random swaps.
        random_seed: Seed.

    Returns:
        Dictionary containing observed difference and two-sided p-value.
    """
    rng = np.random.RandomState(random_seed)
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)

    obs_diff = metric_fn(y_true, scores_a) - metric_fn(y_true, scores_b)

    if clusters is not None:
        clusters = np.asarray(clusters)
        unique_clusters = np.unique(clusters)
        cluster_to_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}
        unit_count = len(unique_clusters)
    else:
        unit_count = len(y_true)

    perm_diffs = []
    for _ in range(n_permutations):
        # Swap decisions with probability 0.5
        swap_mask = rng.binomial(1, 0.5, size=unit_count).astype(bool)
        perm_a = scores_a.copy()
        perm_b = scores_b.copy()

        if clusters is not None:
            for c_idx, do_swap in enumerate(swap_mask):
                if do_swap:
                    c = unique_clusters[c_idx]
                    idx = cluster_to_indices[c]
                    perm_a[idx], perm_b[idx] = scores_b[idx], scores_a[idx]
        else:
            perm_a[swap_mask], perm_b[swap_mask] = scores_b[swap_mask], scores_a[swap_mask]

        try:
            m_a = metric_fn(y_true, perm_a)
            m_b = metric_fn(y_true, perm_b)
            perm_diffs.append(m_a - m_b)
        except Exception:
            continue

    perm_diffs = np.array(perm_diffs)
    # Two-sided empirical p-value: proportion where |perm_diff| >= |obs_diff|
    p_val = float(np.mean(np.abs(perm_diffs) >= np.abs(obs_diff)))
    p_val = max(p_val, 1.0 / len(perm_diffs))

    return {
        "observed_diff": float(obs_diff),
        "perm_mean": float(np.mean(perm_diffs)),
        "perm_std": float(np.std(perm_diffs)),
        "p_value": p_val,
    }


def mcnemars_test(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
) -> Dict[str, Any]:
    """Execute McNemar's test comparing paired binary classification decisions.

    Table layout:
        b: Model A correct, Model B incorrect
        c: Model B correct, Model A incorrect

    Uses Edwards' continuity-corrected Chi-Square when (b + c) >= 25,
    and exact two-sided Binomial test when (b + c) < 25.
    """
    y_true = np.asarray(y_true, dtype=int)
    preds_a = np.asarray(preds_a, dtype=int)
    preds_b = np.asarray(preds_b, dtype=int)

    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    a = int(np.sum(correct_a & correct_b))
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    d = int(np.sum(~correct_a & ~correct_b))

    discordant = b + c
    odds_ratio = float(b / c) if c > 0 else (float("inf") if b > 0 else 1.0)

    if discordant == 0:
        return {
            "contingency_table": {"a": a, "b": b, "c": c, "d": d},
            "discordant_pairs": 0,
            "chi2_statistic": 0.0,
            "p_value": 1.0,
            "odds_ratio": 1.0,
            "test_type": "exact_binomial",
        }

    if discordant < 25:
        # Exact Binomial test under H0: p = 0.5
        # k = min(b, c) successes out of discordant trials
        k = min(b, c)
        res = st.binomtest(k, n=discordant, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
        chi2_stat = float(((abs(b - c) - 1.0) ** 2) / discordant)
        test_type = "exact_binomial"
    else:
        # Edwards' continuity-corrected Chi-Square
        chi2_stat = float(((abs(b - c) - 1.0) ** 2) / discordant)
        p_val = float(st.chi2.sf(chi2_stat, df=1))
        test_type = "continuity_corrected_chi2"

    return {
        "contingency_table": {"both_correct": a, "a_only_correct": b, "b_only_correct": c, "both_incorrect": d},
        "discordant_pairs": discordant,
        "chi2_statistic": chi2_stat,
        "p_value": p_val,
        "odds_ratio": odds_ratio,
        "test_type": test_type,
    }


def benjamini_hochberg_correction(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Apply Benjamini-Hochberg False Discovery Rate (FDR) procedure.

    Controls the expected proportion of false discoveries across multiple hypotheses.
    """
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return []

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]

    # Adjusted p-values: p_adj = min_{k >= i} (p_k * n / (k + 1))
    adj_p = np.zeros(n, dtype=float)
    running_min = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = sorted_p[i] * n / rank
        running_min = min(running_min, val)
        adj_p[i] = min(1.0, running_min)

    # Invert sorting back to original order
    orig_adj = np.zeros(n, dtype=float)
    orig_adj[order] = adj_p

    results = []
    for orig_idx, (p_orig, p_adj) in enumerate(zip(p_values, orig_adj)):
        results.append({
            "original_index": orig_idx,
            "raw_p_value": float(p_orig),
            "adjusted_p_value": float(p_adj),
            "significant_at_alpha": bool(p_adj <= alpha),
        })

    return results


def compute_effect_sizes(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> Dict[str, float]:
    """Compute parametric and non-parametric effect sizes between two prediction arrays.

    Calculates:
    - Cliff's delta: Non-parametric ordinal dominance metric in [-1, 1]
    - Cohen's d: Standardized mean difference
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    diff = a - b
    mean_diff = float(np.mean(diff))

    # Cohen's d for paired samples
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 1.0
    cohens_d = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0

    # Cliff's delta
    # delta = ( #(a > b) - #(a < b) ) / N
    greater = np.sum(a > b)
    lesser = np.sum(a < b)
    cliffs_delta = float((greater - lesser) / len(a))

    return {
        "mean_diff": mean_diff,
        "cohens_d": cohens_d,
        "cliffs_delta": cliffs_delta,
    }


def campaign_level_detection_analysis(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    test_events: List[Any],
) -> Dict[str, Any]:
    """Evaluate multi-hop campaign detection efficacy.

    Groups attack hops into contiguous multi-hop campaigns and measures whether
    each model intercepted the attack at >= 1 hop, at the first hop (perimeter ingress),
    or missed the campaign entirely.
    """
    # Group events by attack day / campaign
    campaigns = collections.defaultdict(list)
    for idx, (y, ev) in enumerate(zip(y_true, test_events)):
        if y == 1:
            day = int(ev.time_seconds // 86400) + 1
            campaigns[f"Day_{day}_Campaign"].append(idx)

    total_campaigns = len(campaigns)
    summary: Dict[str, Any] = {
        "total_attack_campaigns": total_campaigns,
        "campaign_details": {},
        "model_campaign_recall": {},
    }

    for m_name, preds in preds_dict.items():
        detected_campaigns = 0
        ingress_detected = 0

        for c_name, indices in campaigns.items():
            c_preds = preds[indices]
            if np.any(c_preds == 1):
                detected_campaigns += 1
            # Check ingress (first hop)
            if c_preds[0] == 1:
                ingress_detected += 1

        rec = detected_campaigns / total_campaigns if total_campaigns > 0 else 0.0
        ing_rec = ingress_detected / total_campaigns if total_campaigns > 0 else 0.0

        summary["model_campaign_recall"][m_name] = {
            "campaigns_detected": detected_campaigns,
            "total_campaigns": total_campaigns,
            "campaign_recall": rec,
            "ingress_hop_recall": ing_rec,
        }

    return summary

