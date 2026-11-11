"""Explainability engine for traditional tabular tree models (Random Forest, XGBoost).

Provides global feature importances (MDI, Gain, Permutation Importance) and local
instance-level attributions via SHAP (Shapley Additive Explanations).
"""

from __future__ import annotations

import collections
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.features import FEATURE_NAMES


class TabularExplainer:
    """Explains tree ensemble predictions via global importance and local SHAP values."""

    def __init__(
        self,
        model: Any,
        feature_names: Optional[List[str]] = None,
        background_data: Optional[np.ndarray] = None,
    ):
        """Args:
            model: Trained RandomForestDetector, XGBoostDetector, or raw sklearn/xgb estimator.
            feature_names: List of feature names corresponding to column indices.
            background_data: Optional background dataset for SHAP reference expectations.
        """
        self.wrapper_model = model
        # Unwrap underlying estimator if wrapped in TraceWeaver baseline class
        if hasattr(model, "model") and model.model is not None:
            self.raw_estimator = model.model
        else:
            self.raw_estimator = model

        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.background_data = background_data

        # Initialize TreeExplainer
        self._tree_explainer: Optional[shap.TreeExplainer] = None
        self._init_explainer()

    def _init_explainer(self) -> None:
        """Initialize SHAP TreeExplainer with background data if available."""
        try:
            if self.background_data is not None and len(self.background_data) > 0:
                bg = self.background_data[:100]  # Cap background to 100 samples for speed
                self._tree_explainer = shap.TreeExplainer(self.raw_estimator, data=bg)
            else:
                self._tree_explainer = shap.TreeExplainer(self.raw_estimator)
        except Exception:
            # Fallback without background
            try:
                self._tree_explainer = shap.TreeExplainer(self.raw_estimator)
            except Exception:
                self._tree_explainer = None

    def get_global_feature_importance(self) -> pd.DataFrame:
        """Compute normalized global feature importances (MDI / Gain)."""
        if hasattr(self.raw_estimator, "feature_importances_"):
            raw_imp = np.array(self.raw_estimator.feature_importances_, dtype=float)
        else:
            raw_imp = np.ones(len(self.feature_names), dtype=float) / len(self.feature_names)

        total = np.sum(raw_imp)
        norm_imp = raw_imp / total if total > 0 else raw_imp

        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": raw_imp,
            "importance_pct": norm_imp * 100.0,
        })
        df = df.sort_values(by="importance", ascending=False).reset_index(drop=True)
        return df

    def compute_permutation_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        metric: str = "auprc",
        n_repeats: int = 5,
        random_seed: int = 42,
    ) -> pd.DataFrame:
        """Compute permutation feature importance measuring performance degradation on shuffle."""
        rng = np.random.RandomState(random_seed)

        # Baseline prediction and score
        if hasattr(self.wrapper_model, "predict_proba"):
            baseline_probs = self.wrapper_model.predict_proba(X)
        else:
            baseline_probs = self.raw_estimator.predict_proba(X)[:, 1]

        if metric == "auprc":
            base_score = average_precision_score(y, baseline_probs)
        elif metric == "auroc":
            base_score = roc_auc_score(y, baseline_probs)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        importances = []
        for col_idx in range(X.shape[1]):
            drops = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                perm_indices = rng.permutation(len(X))
                X_perm[:, col_idx] = X_perm[perm_indices, col_idx]

                if hasattr(self.wrapper_model, "predict_proba"):
                    perm_probs = self.wrapper_model.predict_proba(X_perm)
                else:
                    perm_probs = self.raw_estimator.predict_proba(X_perm)[:, 1]

                if metric == "auprc":
                    score = average_precision_score(y, perm_probs)
                else:
                    score = roc_auc_score(y, perm_probs)

                drops.append(base_score - score)

            importances.append({
                "feature": self.feature_names[col_idx],
                "mean_drop": float(np.mean(drops)),
                "std_drop": float(np.std(drops)),
            })

        df = pd.DataFrame(importances).sort_values(by="mean_drop", ascending=False).reset_index(drop=True)
        return df

    def explain_instance(
        self,
        x: np.ndarray,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Compute local SHAP explanations for a single instance vector.

        Args:
            x: 1D feature array of shape [num_features] or 2D [1, num_features]
            top_k: Number of top positive and negative features to return

        Returns:
            Dictionary with base_value, shap_values, and sorted feature contributions.
        """
        x_2d = x.reshape(1, -1) if x.ndim == 1 else x
        shap_vals_matrix = self.compute_shap_values(x_2d)
        instance_shap = shap_vals_matrix[0]

        # Extract base value
        base_val = 0.0
        if self._tree_explainer is not None and hasattr(self._tree_explainer, "expected_value"):
            ev = self._tree_explainer.expected_value
            if isinstance(ev, (list, np.ndarray)) and len(ev) > 1:
                base_val = float(ev[1])
            elif isinstance(ev, (int, float, np.floating)):
                base_val = float(ev)

        # Sort contributions
        indexed_contributions = [
            (self.feature_names[i], float(instance_shap[i]), float(x_2d[0, i]))
            for i in range(len(self.feature_names))
        ]

        pos_sorted = sorted(
            [item for item in indexed_contributions if item[1] > 0],
            key=lambda t: t[1],
            reverse=True,
        )[:top_k]

        neg_sorted = sorted(
            [item for item in indexed_contributions if item[1] < 0],
            key=lambda t: t[1],
        )[:top_k]

        return {
            "base_value": base_val,
            "shap_values": instance_shap,
            "feature_names": self.feature_names,
            "feature_values": x_2d[0],
            "top_positive_features": pos_sorted,
            "top_negative_features": neg_sorted,
        }

    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values for matrix X [N, D] for the positive class (lateral movement)."""
        if self._tree_explainer is None:
            self._init_explainer()

        if self._tree_explainer is not None:
            raw_shap = self._tree_explainer.shap_values(X)
            # Handle shape variants across scikit-learn / xgboost versions
            if isinstance(raw_shap, list):
                # Standard binary sklearn output: list of [N, D] for class 0 and class 1
                if len(raw_shap) >= 2:
                    return np.array(raw_shap[1], dtype=float)
                return np.array(raw_shap[0], dtype=float)
            elif isinstance(raw_shap, np.ndarray):
                if raw_shap.ndim == 3 and raw_shap.shape[2] >= 2:
                    # Shape [N, D, 2] -> take class 1
                    return raw_shap[:, :, 1].astype(float)
                return raw_shap.astype(float)

        # Fallback: pseudo-shapley based on marginal attribution
        return self._marginal_attribution_fallback(X)

    def _marginal_attribution_fallback(self, X: np.ndarray) -> np.ndarray:
        """Deterministic baseline attribution when TreeExplainer is unavailable."""
        global_imp = self.get_global_feature_importance().set_index("feature")["importance"].to_dict()
        imp_weights = np.array([global_imp.get(fn, 1.0) for fn in self.feature_names])
        imp_weights /= (np.sum(imp_weights) + 1e-9)

        if hasattr(self.wrapper_model, "predict_proba"):
            probs = self.wrapper_model.predict_proba(X)
        else:
            probs = self.raw_estimator.predict_proba(X)
        if hasattr(probs, "ndim") and probs.ndim == 2 and probs.shape[1] >= 2:
            probs = probs[:, 1]
        probs = np.asarray(probs, dtype=float)

        # Allocate difference from 0.5 according to feature importance and normalized magnitude
        centered_p = probs - 0.5
        shap_matrix = np.zeros_like(X, dtype=float)
        for i in range(len(X)):
            shap_matrix[i] = centered_p[i] * imp_weights
        return shap_matrix
