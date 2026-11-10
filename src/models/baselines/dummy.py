"""Sanity DummyClassifier baseline for lateral movement detection."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
from sklearn.dummy import DummyClassifier

from src.models.base import BaseDetector


class DummyDetector(BaseDetector):
    """Sanity baseline that predicts class labels without learning feature patterns.

    Validates whether learned models exceed simple empirical class prevalence guessing.
    """

    def __init__(
        self,
        strategy: str = "stratified",
        random_seed: int = 42,
        params: Optional[Dict[str, Any]] = None,
    ):
        params = params or {}
        params.update({"strategy": strategy, "random_state": random_seed})
        super().__init__(name="DummyClassifier", params=params)
        self.model = DummyClassifier(strategy=strategy, random_state=random_seed)

    def fit(self, data: np.ndarray, labels: np.ndarray) -> DummyDetector:
        """Fit dummy model on training data."""
        self.model.fit(data, labels)
        self.is_fitted = True
        return self

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """Return predicted probability for positive lateral-movement class."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = self.model.predict_proba(data)
        # Return probability of class 1 if binary, else column 0
        if probs.shape[1] > 1:
            return probs[:, 1]
        return np.zeros(len(data), dtype=float)

