"""Random Forest ensemble detector for lateral movement."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.models.base import BaseDetector


class RandomForestDetector(BaseDetector):
    """Ensemble of decision trees with balanced bootstrapping for rare attack events."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = 15,
        min_samples_split: int = 5,
        class_weight: Optional[str] = "balanced",
        random_seed: int = 42,
        n_jobs: int = -1,
        params: Optional[Dict[str, Any]] = None,
    ):
        params = params or {}
        params.update({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "class_weight": class_weight,
            "random_state": random_seed,
            "n_jobs": n_jobs,
        })
        super().__init__(name="RandomForest", params=params)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight=class_weight,
            random_state=random_seed,
            n_jobs=n_jobs,
        )

    def fit(self, data: np.ndarray, labels: np.ndarray) -> RandomForestDetector:
        """Fit random forest ensemble."""
        self.model.fit(data, labels)
        self.is_fitted = True
        return self

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """Return positive class probability."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = self.model.predict_proba(data)
        if probs.shape[1] > 1:
            return probs[:, 1]
        return np.zeros(len(data), dtype=float)

    def get_feature_importance(self, feature_names: list[str]) -> Dict[str, float]:
        """Extract Gini impurity feature importances."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting feature importance.")
        importances = self.model.feature_importances_
        return {
            name: float(importances[i]) for i, name in enumerate(feature_names[:len(importances)])
        }

