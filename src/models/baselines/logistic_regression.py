"""Regularized Logistic Regression baseline detector."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.base import BaseDetector


class LogisticRegressionDetector(BaseDetector):
    """Linear baseline for lateral movement detection with L2 regularization and class reweighting."""

    def __init__(
        self,
        C: float = 1.0,
        class_weight: Optional[str] = "balanced",
        max_iter: int = 1000,
        random_seed: int = 42,
        params: Optional[Dict[str, Any]] = None,
    ):
        params = params or {}
        params.update({
            "C": C,
            "class_weight": class_weight,
            "max_iter": max_iter,
            "random_state": random_seed,
            "solver": "lbfgs",
        })
        super().__init__(name="LogisticRegression", params=params)
        self.model = LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=random_seed,
            solver="lbfgs",
        )

    def fit(self, data: np.ndarray, labels: np.ndarray) -> LogisticRegressionDetector:
        """Fit logistic regression model on normalized features."""
        self.model.fit(data, labels)
        self.is_fitted = True
        return self

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """Return predicted probability of lateral movement."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = self.model.predict_proba(data)
        if probs.shape[1] > 1:
            return probs[:, 1]
        return np.zeros(len(data), dtype=float)

    def get_feature_importance(self, feature_names: list[str]) -> Dict[str, float]:
        """Extract learned linear coefficients per feature."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before extracting feature importance.")
        coefs = self.model.coef_[0]
        return {
            name: float(coefs[i]) for i, name in enumerate(feature_names[:len(coefs)])
        }

