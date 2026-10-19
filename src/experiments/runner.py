"""Experiment execution and result tracking abstractions for TraceWeaver."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from src.data.config import TraceWeaverConfig


@dataclass
class ExperimentResult:
    """Stores the execution metadata, configuration, and computed metrics for a run."""
    experiment_id: str
    model_name: str
    split_type: str
    metrics: Dict[str, float]
    config: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None

    def save(self, output_dir: str | Path) -> Path:
        """Serialize experiment results to JSON."""
        out_path = Path(output_dir) / f"{self.experiment_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return out_path


class ExperimentRunner:
    """Manages the lifecycle of TraceWeaver experiments: config validation, seed setting, and logging."""

    def __init__(self, config: TraceWeaverConfig):
        self.config = config
        self._set_random_seed(self.config.project.random_seed)

    @staticmethod
    def _set_random_seed(seed: int) -> None:
        """Ensure full reproducibility across random number generators."""
        import random
        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
