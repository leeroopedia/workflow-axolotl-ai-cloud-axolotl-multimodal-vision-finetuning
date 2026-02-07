"""
Tokenizer and processor loading for multimodal vision-language models.

The processor combines image preprocessing (resizing, normalization, pixel
extraction) with text tokenization, enabling unified handling of multimodal
inputs.
"""

import logging
from typing import Any

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizer,
    ProcessorMixin,
)

logger = logging.getLogger(__name__)


def load_tokenizer(cfg: dict[str, Any]) -> PreTrainedTokenizer:
    """Load and configure the tokenizer for the vision-language model.

    Loads the tokenizer from the specified config path, applies special tokens,
    and configures chat templates if specified.

    Args:
        cfg: Configuration dictionary with tokenizer settings.
            - tokenizer_config: HuggingFace model ID or local path.
            - trust_remote_code: Whether to trust remote code.
            - special_tokens: Optional dict of special token overrides.
            - chat_template: Optional chat template name.

    Returns:
        Configured PreTrainedTokenizer instance.
    """
    tokenizer_path = cfg.get("tokenizer_config", cfg["base_model"])
    trust_remote_code = cfg.get("trust_remote_code", False)

    logger.info("Loading tokenizer from: %s", tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=trust_remote_code,
        use_fast=cfg.get("tokenizer_use_fast", True),
    )

    # Apply special tokens
    special_tokens = cfg.get("special_tokens", {})
    if special_tokens:
        special_tokens_dict = {}
        if "pad_token" in special_tokens:
            special_tokens_dict["pad_token"] = special_tokens["pad_token"]
        if "bos_token" in special_tokens:
            special_tokens_dict["bos_token"] = special_tokens["bos_token"]
        if "eos_token" in special_tokens:
            special_tokens_dict["eos_token"] = special_tokens["eos_token"]
        if special_tokens_dict:
            tokenizer.add_special_tokens(special_tokens_dict)
            logger.info("Added special tokens: %s", list(special_tokens_dict.keys()))

    # Set pad token if not set
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info("Set pad_token to eos_token: %s", tokenizer.pad_token)
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
            logger.info("Added default <pad> token")

    return tokenizer


def load_processor(
    cfg: dict[str, Any], tokenizer: PreTrainedTokenizer
) -> ProcessorMixin:
    """Load the multimodal processor for image and text preprocessing.

    The processor combines the vision encoder's image preprocessor with the
    language model's tokenizer. It handles image resizing, normalization,
    pixel value extraction, and text tokenization in a unified interface.

    Args:
        cfg: Configuration dictionary with processor settings.
            - processor_config: HuggingFace model ID or local path.
            - processor_type: Processor class name (default: "AutoProcessor").
            - trust_remote_code: Whether to trust remote code.
            - image_size: Optional image resolution override.
        tokenizer: Pre-loaded tokenizer instance.

    Returns:
        Configured processor instance (AutoProcessor or model-specific).
    """
    processor_path = cfg.get("processor_config", cfg["base_model"])
    trust_remote_code = cfg.get("trust_remote_code", False)

    logger.info("Loading processor from: %s", processor_path)
    processor = AutoProcessor.from_pretrained(
        processor_path,
        tokenizer=tokenizer,
        trust_remote_code=trust_remote_code,
    )

    # Auto-detect image size from processor
    if cfg.get("image_size") is None and hasattr(processor, "image_processor"):
        image_processor = processor.image_processor
        if hasattr(image_processor, "size"):
            size = image_processor.size
            if isinstance(size, dict):
                cfg["image_size"] = size.get("width") or size.get("shortest_edge")
            elif isinstance(size, int):
                cfg["image_size"] = size
            if cfg.get("image_size"):
                logger.info(
                    "Auto-detected image size from processor: %d", cfg["image_size"]
                )

    return processor
