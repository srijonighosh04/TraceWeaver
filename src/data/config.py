"""Configuration models and loader for TraceWeaver experiments."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field, field_validator


class ProjectSettings(BaseModel):
    name: str = "TraceWeaver"
    version: str = "0.1.0"
    random_seed: int = 42
    device: str = "cpu"
    output_dir: str = "results"
    logging_level: str = "INFO"

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        valid = ["cpu", "cuda", "auto"]
        if v.lower() not in valid and not v.startswith("cuda:"):
            raise ValueError(f"device must be one of {valid} or a specific cuda device, got: {v}")
        return v.lower()


class PreprocessingSettings(BaseModel):
    filter_machine_accounts: bool = True
    filter_failed_logons_only: bool = False
    time_window_seconds: int = 86400
    min_event_threshold: int = 5


class SplitSettings(BaseModel):
    type: str = "temporal"
    train_days: List[int] = Field(default_factory=lambda: [1, 14])
    val_days: List[int] = Field(default_factory=lambda: [15, 21])
    test_days: List[int] = Field(default_factory=lambda: [22, 58])
    unseen_host_fraction: float = 0.2


class DatasetSettings(BaseModel):
    name: str = "lanl_cyber1"
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    sources: Dict[str, str] = Field(
        default_factory=lambda: {
            "auth_file": "auth.txt.gz",
            "redteam_file": "redteam.txt.gz",
        }
    )
    preprocessing: PreprocessingSettings = Field(default_factory=PreprocessingSettings)
    split: SplitSettings = Field(default_factory=SplitSettings)


class GraphFeaturesSettings(BaseModel):
    node_degree_features: bool = True
    temporal_features: bool = True
    authentication_type_onehot: bool = True
    logon_type_onehot: bool = True
    node_embedding_dim: int = 32
    edge_feature_dim: int = 16


class GraphPerturbationSettings(BaseModel):
    enabled: bool = False
    missing_edge_rates: List[float] = Field(default_factory=lambda: [0.05, 0.10, 0.20, 0.50])
    missing_node_rates: List[float] = Field(default_factory=lambda: [0.05, 0.10, 0.20])


class GraphSettings(BaseModel):
    representation: str = "heterogeneous_dynamic"
    node_types: List[str] = Field(default_factory=lambda: ["user", "computer"])
    edge_types: List[str] = Field(default_factory=lambda: ["auth_event"])
    directed: bool = True
    features: GraphFeaturesSettings = Field(default_factory=GraphFeaturesSettings)
    perturbation: GraphPerturbationSettings = Field(default_factory=GraphPerturbationSettings)


class ModelSettings(BaseModel):
    baselines: Dict[str, Any] = Field(default_factory=dict)
    gnn: Dict[str, Any] = Field(default_factory=dict)


class InterpretabilitySettings(BaseModel):
    enabled: bool = True
    method: str = "gnn_explainer"
    num_hops: int = 2
    faithfulness_fidelity_sparsity: bool = True


class EvaluationSettings(BaseModel):
    metrics: List[str] = Field(
        default_factory=lambda: [
            "auprc",
            "auroc",
            "f1_score",
            "precision_at_k",
            "recall_at_k",
            "fpr_at_fixed_recall",
        ]
    )
    k_thresholds: List[int] = Field(default_factory=lambda: [10, 50, 100, 500])
    fixed_recall_levels: List[float] = Field(default_factory=lambda: [0.90, 0.95, 0.99])
    interpretability: InterpretabilitySettings = Field(default_factory=InterpretabilitySettings)


class TraceWeaverConfig(BaseModel):
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    graph: GraphSettings = Field(default_factory=GraphSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)


def load_config(config_path: str | Path) -> TraceWeaverConfig:
    """Load and validate configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Validated TraceWeaverConfig instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If YAML parsing or validation fails.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f)

    if not isinstance(raw_dict, dict):
        raise ValueError(f"Invalid YAML content in {path}; root must be a mapping.")

    return TraceWeaverConfig(**raw_dict)


def save_config(config: TraceWeaverConfig, output_path: str | Path) -> None:
    """Save a validated configuration to a YAML file.

    Args:
        config: TraceWeaverConfig instance.
        output_path: Path where YAML should be saved.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config.model_dump(), f, default_flow_style=False, sort_keys=False)
