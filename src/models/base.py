"""Abstract base detector interface for tabular and graph-based models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseDetector(ABC):
    """Abstract interface that all lateral movement detectors must implement.

    Ensures consistent API across traditional tabular models (Random Forest, XGBoost)
    and graph neural networks (GCN, GAT, GraphSAGE).
    """

    def __init__(self, name: str, params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.params = params or {}
        self.is_fitted = False

    @abstractmethod
    def fit(self, data: Any, labels: Any) -> "BaseDetector":
        """Fit detector on training data.

        Args:
            data: Feature matrix (tabular) or GraphSnapshot (graph).
            labels: Binary labels indicating lateral movement.

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict_proba(self, data: Any) -> np.ndarray:
        """Predict anomalous/lateral-movement probability for each sample or edge.

        Args:
            data: Feature matrix or GraphSnapshot.

        Returns:
            1D numpy array of probabilities in [0.0, 1.0].
        """
        pass

    def predict(self, data: Any, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels given a decision threshold."""
        probs = self.predict_proba(data)
        return (probs >= threshold).astype(int)
