"""Tests for configuration loading and validation."""

import os
import tempfile

import pytest
import yaml

from src.utils.config import load_config


def _write_config(cfg: dict, path: str) -> None:
    """Write a configuration dictionary to a YAML file."""
    with open(path, "w") as f:
        yaml.dump(cfg, f)


class TestLoadConfig:
    """Tests for the load_config function."""

    def test_loads_valid_config(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_config(
            {
                "base_model": "test-model",
                "datasets": [{"path": "test-dataset", "type": "chat_template"}],
            },
            str(cfg_path),
        )
        cfg = load_config(str(cfg_path))

        assert cfg["base_model"] == "test-model"
        assert cfg["is_multimodal"] is True
        assert cfg["processor_type"] == "AutoProcessor"
        assert cfg["sample_packing"] is False
        assert cfg["remove_unused_columns"] is False
        assert cfg["skip_prepare_dataset"] is True

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_raises_on_missing_base_model(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_config(
            {"datasets": [{"path": "test-dataset"}]},
            str(cfg_path),
        )
        with pytest.raises(ValueError, match="Missing required"):
            load_config(str(cfg_path))

    def test_raises_on_empty_datasets(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_config(
            {"base_model": "test-model", "datasets": []},
            str(cfg_path),
        )
        with pytest.raises(ValueError, match="At least one dataset"):
            load_config(str(cfg_path))

    def test_applies_lora_defaults(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_config(
            {
                "base_model": "test-model",
                "datasets": [{"path": "ds"}],
                "adapter": "lora",
            },
            str(cfg_path),
        )
        cfg = load_config(str(cfg_path))

        assert cfg["lora_r"] == 32
        assert cfg["lora_alpha"] == 16
        assert cfg["lora_dropout"] == 0.05

    def test_preserves_explicit_values(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_config(
            {
                "base_model": "test-model",
                "datasets": [{"path": "ds"}],
                "num_epochs": 5,
                "learning_rate": 1e-4,
                "sample_packing": False,
            },
            str(cfg_path),
        )
        cfg = load_config(str(cfg_path))

        assert cfg["num_epochs"] == 5
        assert cfg["learning_rate"] == 1e-4
