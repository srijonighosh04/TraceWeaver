"""Experiment runners, tracking, and evaluation orchestrators for TraceWeaver."""

from src.experiments.runner import ExperimentResult, ExperimentRunner
from src.experiments.config import BaselineExperimentConfig
from src.experiments.baseline_runner import BaselineExperimentRunner, instantiate_detector

__all__ = [
    "ExperimentRunner",
    "ExperimentResult",
    "BaselineExperimentConfig",
    "BaselineExperimentRunner",
    "instantiate_detector",
]
