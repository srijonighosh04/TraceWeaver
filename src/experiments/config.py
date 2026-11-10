"""Declarative configuration models for lateral movement baseline experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


@dataclass
class BaselineExperimentConfig:
    """Configurable experiment specification for traditional tabular baselines."""
    experiment_id: str
    model_type: str                   # 'dummy', 'logistic_regression', 'random_forest', 'xgboost'
    dataset_version: str = "lanl_cyber1_dev"
    feature_set: str = "all_25_features"
    split_manifest: str = "data/manifests/split_manifest.json"
    random_seed: int = 42
    class_weight_strategy: str = "balanced"   # 'balanced', 'scale_pos_weight', 'none'
    threshold_method: str = "optimal_f1"     # 'optimal_f1', 'target_recall', 'fixed_05'
    target_recall: float = 0.95
    model_params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

