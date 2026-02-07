"""
Configuration loading and validation for multimodal vision finetuning.

Loads YAML configuration files, validates required fields, and resolves
defaults for multimodal-specific settings like processor type and
image size.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Required configuration fields
REQUIRED_FIELDS = ["base_model", "datasets"]

# Multimodal-specific defaults
MULTIMODAL_DEFAULTS = {
    "processor_type": "AutoProcessor",
    "skip_prepare_dataset": True,
    "remove_unused_columns": False,
    "sample_packing": False,
    "gradient_checkpointing": True,
}


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file for multimodal training.

    Reads the YAML config, validates required fields, and applies multimodal
    defaults. The configuration follows Axolotl's format with additional
    vision-specific settings.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Validated configuration dictionary with defaults applied.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required configuration fields are missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info("Loading configuration from %s", config_path)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"Empty configuration file: {config_path}")

    _validate_config(cfg)
    _apply_multimodal_defaults(cfg)
    _resolve_paths(cfg, config_path.parent)

    logger.info("Configuration loaded successfully for model: %s", cfg["base_model"])
    return cfg


def _validate_config(cfg: dict[str, Any]) -> None:
    """Validate that all required fields are present in the configuration.

    Args:
        cfg: Raw configuration dictionary.

    Raises:
        ValueError: If required fields are missing.
    """
    missing = [field for field in REQUIRED_FIELDS if field not in cfg]
    if missing:
        raise ValueError(
            f"Missing required configuration fields: {', '.join(missing)}"
        )

    if not cfg.get("datasets"):
        raise ValueError("At least one dataset must be specified in 'datasets'")


def _apply_multimodal_defaults(cfg: dict[str, Any]) -> None:
    """Apply multimodal-specific default values to the configuration.

    Sets processor_type, disables sample_packing, and enables other
    settings required for vision-language model training.

    Args:
        cfg: Configuration dictionary to update in place.
    """
    for key, default_value in MULTIMODAL_DEFAULTS.items():
        if key not in cfg:
            cfg[key] = default_value
            logger.debug("Applied default: %s = %s", key, default_value)

    # Mark as multimodal
    cfg["is_multimodal"] = True

    # Resolve tokenizer/processor config paths
    if "tokenizer_config" not in cfg:
        cfg["tokenizer_config"] = cfg["base_model"]
    if "processor_config" not in cfg:
        cfg["processor_config"] = cfg["base_model"]

    # Default LoRA settings if adapter is lora
    if cfg.get("adapter") == "lora":
        cfg.setdefault("lora_r", 32)
        cfg.setdefault("lora_alpha", 16)
        cfg.setdefault("lora_dropout", 0.05)

    # Default training parameters
    cfg.setdefault("num_epochs", 1)
    cfg.setdefault("micro_batch_size", 1)
    cfg.setdefault("gradient_accumulation_steps", 4)
    cfg.setdefault("learning_rate", 2e-5)
    cfg.setdefault("optimizer", "adamw_torch")
    cfg.setdefault("lr_scheduler", "cosine")
    cfg.setdefault("warmup_ratio", 0.1)
    cfg.setdefault("sequence_len", 8192)
    cfg.setdefault("output_dir", "./outputs")
    cfg.setdefault("bf16", True)
    cfg.setdefault("tf32", True)
    cfg.setdefault("logging_steps", 10)
    cfg.setdefault("save_strategy", "steps")
    cfg.setdefault("save_steps", 500)
    cfg.setdefault("trust_remote_code", False)


def _resolve_paths(cfg: dict[str, Any], config_dir: Path) -> None:
    """Resolve relative paths in the configuration against the config directory.

    Args:
        cfg: Configuration dictionary to update in place.
        config_dir: Directory containing the configuration file.
    """
    path_fields = ["output_dir"]
    for field in path_fields:
        if field in cfg and not Path(cfg[field]).is_absolute():
            resolved = (config_dir / cfg[field]).resolve()
            cfg[field] = str(resolved)
