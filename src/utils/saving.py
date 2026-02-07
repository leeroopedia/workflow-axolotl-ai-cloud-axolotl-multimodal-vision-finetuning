"""
Model and processor saving utilities.

Handles saving trained model weights (full or adapter-only), tokenizer,
and processor configuration for deployment.
"""

import logging
import os
from pathlib import Path
from typing import Any

from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizer, ProcessorMixin, Trainer

logger = logging.getLogger(__name__)


def save_model_and_processor(
    cfg: dict[str, Any],
    trainer: Trainer,
    model: PreTrainedModel | PeftModel,
    tokenizer: PreTrainedTokenizer,
    processor: ProcessorMixin | None = None,
) -> str:
    """Save the trained model, tokenizer, and processor.

    For LoRA-adapted models, saves only the adapter weights. The processor
    configuration is saved alongside the model to ensure correct image
    preprocessing at inference time.

    Args:
        cfg: Configuration dictionary with output settings.
        trainer: Trainer instance after training.
        model: Trained model (may be a PeftModel with adapters).
        tokenizer: Tokenizer to save.
        processor: Optional multimodal processor to save.

    Returns:
        Path to the output directory where artifacts were saved.
    """
    output_dir = cfg.get("output_dir", "./outputs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Saving model artifacts to: %s", output_dir)

    # Save model (adapter weights for LoRA, full weights otherwise)
    if isinstance(model, PeftModel):
        model.save_pretrained(output_dir)
        logger.info("Saved LoRA adapter weights to %s", output_dir)
    else:
        trainer.save_model(output_dir)
        logger.info("Saved full model weights to %s", output_dir)

    # Save tokenizer
    tokenizer.save_pretrained(output_dir)
    logger.info("Saved tokenizer to %s", output_dir)

    # Save processor (critical for multimodal inference)
    if processor is not None:
        processor.save_pretrained(output_dir)
        logger.info("Saved processor to %s", output_dir)

    # Save model config
    if hasattr(model, "config"):
        base_model = model
        if isinstance(model, PeftModel):
            base_model = model.get_base_model()
        if hasattr(base_model, "config"):
            base_model.config.save_pretrained(output_dir)

    logger.info("All artifacts saved successfully to %s", output_dir)
    return output_dir


def merge_lora_weights(
    cfg: dict[str, Any],
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    processor: ProcessorMixin | None = None,
) -> str:
    """Merge LoRA adapter weights into the base model and save.

    Creates a standalone model by merging the trained LoRA adapters into
    the base model weights, then saves the full merged model.

    Args:
        cfg: Configuration dictionary with output settings.
        model: PeftModel with trained LoRA adapters.
        tokenizer: Tokenizer to save alongside the merged model.
        processor: Optional multimodal processor to save.

    Returns:
        Path to the merged model output directory.
    """
    output_dir = cfg.get("output_dir", "./outputs")
    merged_dir = str(Path(output_dir) / "merged")
    os.makedirs(merged_dir, exist_ok=True)

    logger.info("Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload(progressbar=True)

    logger.info("Saving merged model to: %s", merged_dir)
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    if processor is not None:
        processor.save_pretrained(merged_dir)
        logger.info("Saved processor to %s", merged_dir)

    logger.info("Merged model saved successfully to %s", merged_dir)
    return merged_dir
