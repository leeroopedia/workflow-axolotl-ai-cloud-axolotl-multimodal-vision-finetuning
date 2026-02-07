"""
Dataset loading and preprocessing for multimodal vision-language training.

Handles loading of image-text instruction datasets from HuggingFace Hub or
local files, applying chat templates, and preparing data for the training loop.
"""

import logging
from typing import Any

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

logger = logging.getLogger(__name__)


def load_multimodal_dataset(
    cfg: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    processor: ProcessorMixin | None = None,
) -> tuple[Dataset, Dataset | None]:
    """Load and prepare multimodal datasets for training.

    Loads datasets containing image-text instruction pairs from HuggingFace Hub
    or local paths. Supports conversation-format datasets with embedded image
    references.

    Args:
        cfg: Configuration dictionary with dataset specifications.
            - datasets: List of dataset configs, each with 'path', 'type', 'split'.
            - val_set_size: Fraction or number of samples for validation.
            - sequence_len: Maximum sequence length for tokenization.
        tokenizer: Tokenizer for text processing.
        processor: Optional multimodal processor for image handling.

    Returns:
        Tuple of (train_dataset, eval_dataset). eval_dataset may be None
        if no validation split is configured.
    """
    dataset_configs = cfg.get("datasets", [])
    if not dataset_configs:
        raise ValueError("No datasets specified in configuration")

    all_train_datasets = []

    for ds_cfg in dataset_configs:
        ds_path = ds_cfg["path"]
        ds_split = ds_cfg.get("split", "train")
        ds_type = ds_cfg.get("type", "chat_template")

        logger.info("Loading dataset: %s (split: %s, type: %s)", ds_path, ds_split, ds_type)

        try:
            dataset = load_dataset(
                ds_path,
                split=ds_split,
                trust_remote_code=cfg.get("trust_remote_code", False),
            )
        except Exception as e:
            logger.error("Failed to load dataset %s: %s", ds_path, e)
            raise

        logger.info("Loaded %d samples from %s", len(dataset), ds_path)
        all_train_datasets.append(dataset)

    # Concatenate multiple datasets
    if len(all_train_datasets) == 1:
        train_dataset = all_train_datasets[0]
    else:
        from datasets import concatenate_datasets
        train_dataset = concatenate_datasets(all_train_datasets)
        logger.info("Concatenated %d datasets, total: %d samples",
                     len(all_train_datasets), len(train_dataset))

    # Create validation split
    eval_dataset = None
    val_set_size = cfg.get("val_set_size", 0)
    if val_set_size > 0:
        if isinstance(val_set_size, float) and val_set_size < 1.0:
            val_set_size = int(len(train_dataset) * val_set_size)

        split = train_dataset.train_test_split(
            test_size=int(val_set_size), seed=cfg.get("seed", 42)
        )
        train_dataset = split["train"]
        eval_dataset = split["test"]
        logger.info(
            "Split dataset: %d train, %d eval",
            len(train_dataset),
            len(eval_dataset),
        )

    return train_dataset, eval_dataset
