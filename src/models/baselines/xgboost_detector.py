"""Extreme Gradient Boosting (XGBoost) baseline detector for lateral movement."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import xgboost as xgb

from src.models.base import BaseDetector


class XGBoostDetector(BaseDetector):
    """Gradient boosted decision trees optimized for extreme class imbalance in tabular telemetry."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        scale_pos_weight: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_seed: int = 42,
        n_jobs: int = -1,
        params: Optional[Dict[str, Any]] = None,
    ):
        params = params or {}
        params.update({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "scale_pos_weight": scale_pos_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_seed,
            "n_jobs": n_jobs,
            "eval_metric": "logloss",
        })
        super().__init__(name="XGBoost", params=params)
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale_pos_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_seed,
            n_jobs=n_jobs,
            eval_metric="logloss",
        )

    def fit(self, data: np.ndarray, labels: np.ndarray) -> XGBoostDetector:
        """Fit gradient boosted trees."""
        self.model.fit(data, labels)
        self.is_fitted = True
        return self

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """Return positive class lateral-movement probabilities."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = self.model.predict_proba(data)
        if probs.shape[1] > 1:
            return probs[:, 1]
        return np.zeros(len(data), dtype=float)

    def get_feature_importance(self, feature_names: list[str]) -> Dict[str, float]:
        """Extract gain-based feature importances."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting feature importance.")
        importances = self.model.feature_importances_
        return {
            name: float(importances[i]) for i, name in enumerate(feature_names[:len(importances)])
        }

