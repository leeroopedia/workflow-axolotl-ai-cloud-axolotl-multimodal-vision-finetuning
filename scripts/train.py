#!/usr/bin/env python3
"""
Train a vision-language model with LoRA adapters on multimodal data.

This is the main entry point for the multimodal vision finetuning workflow.
It loads configuration, prepares the dataset and processor, loads the model
with optional LoRA adapters, and runs the training loop.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/experiments/llama_vision.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_multimodal_dataset
from src.data.processor import load_processor, load_tokenizer
from src.models.loader import load_vision_language_model
from src.training.trainer import run_training
from src.utils.config import load_config
from src.utils.saving import save_model_and_processor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a vision-language model on multimodal data using LoRA.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override the output directory from config.",
    )
    parser.add_argument(
        "--merge-lora",
        action="store_true",
        help="Merge LoRA weights into the base model after training.",
    )
    args = parser.parse_args()

    # Step 1: Load configuration
    logger.info("=" * 60)
    logger.info("Step 1/6: Loading configuration")
    logger.info("=" * 60)
    cfg = load_config(args.config)

    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    # Step 2: Load tokenizer and processor
    logger.info("=" * 60)
    logger.info("Step 2/6: Loading tokenizer and processor")
    logger.info("=" * 60)
    tokenizer = load_tokenizer(cfg)
    processor = load_processor(cfg, tokenizer)

    # Step 3: Load dataset
    logger.info("=" * 60)
    logger.info("Step 3/6: Loading dataset")
    logger.info("=" * 60)
    train_dataset, eval_dataset = load_multimodal_dataset(cfg, tokenizer, processor)

    # Step 4: Load model with optional LoRA
    logger.info("=" * 60)
    logger.info("Step 4/6: Loading vision-language model")
    logger.info("=" * 60)
    model, peft_config = load_vision_language_model(cfg, tokenizer)

    # Step 5: Run training
    logger.info("=" * 60)
    logger.info("Step 5/6: Starting training")
    logger.info("=" * 60)
    trainer = run_training(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    # Step 6: Save model, tokenizer, and processor
    logger.info("=" * 60)
    logger.info("Step 6/6: Saving model artifacts")
    logger.info("=" * 60)
    save_model_and_processor(
        cfg=cfg,
        trainer=trainer,
        model=model,
        tokenizer=tokenizer,
        processor=processor,
    )

    # Optional: Merge LoRA weights
    if args.merge_lora and peft_config is not None:
        from src.utils.saving import merge_lora_weights

        logger.info("Merging LoRA adapter weights into base model...")
        merge_lora_weights(cfg, model, tokenizer, processor)

    logger.info("=" * 60)
    logger.info("Training workflow complete!")
    logger.info("Output directory: %s", cfg["output_dir"])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
