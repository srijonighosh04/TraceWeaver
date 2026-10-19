"""Tests for TraceWeaver configuration loading and validation."""

from pathlib import Path
import pytest
import yaml
from pydantic import ValidationError

from src.data.config import TraceWeaverConfig, load_config, save_config


def test_default_config_exists_and_loads():
    """Verify that configs/default_config.yaml exists and loads into a valid TraceWeaverConfig."""
    root_dir = Path(__file__).resolve().parent.parent
    config_path = root_dir / "configs" / "default_config.yaml"
    assert config_path.exists(), f"Configuration file not found at {config_path}"

    config = load_config(config_path)
    assert isinstance(config, TraceWeaverConfig)
    assert config.project.name == "TraceWeaver"
    assert config.project.random_seed == 42
    assert config.project.device in ["cpu", "cuda", "auto"]
    assert config.dataset.name == "lanl_cyber1"
    assert config.dataset.preprocessing.time_window_seconds == 86400
    assert len(config.evaluation.metrics) > 0


def test_config_invalid_device_raises_error():
    """Verify that unsupported device names fail Pydantic validation."""
    with pytest.raises(ValidationError):
        TraceWeaverConfig(project={"device": "tpu_v4"})


def test_config_file_not_found():
    """Verify FileNotFoundError on non-existent config path."""
    with pytest.raises(FileNotFoundError):
        load_config("non_existent_config_file.yaml")


def test_config_save_and_reload(tmp_path):
    """Verify that config can be saved to YAML and reloaded without loss."""
    config = TraceWeaverConfig()
    config.project.random_seed = 999
    config.project.device = "cpu"

    temp_yaml = tmp_path / "test_config.yaml"
    save_config(config, temp_yaml)

    assert temp_yaml.exists()
    reloaded = load_config(temp_yaml)
    assert reloaded.project.random_seed == 999
    assert reloaded.project.device == "cpu"
