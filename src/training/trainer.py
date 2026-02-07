"""
Training loop for multimodal vision-language finetuning.

Sets up the HuggingFace Trainer with multimodal-aware configuration,
including proper handling of image tensors in batches and processor
saving at checkpoints.
"""

import logging
import os
from typing import Any

import torch
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizer,
    ProcessorMixin,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


class MultimodalTrainer(Trainer):
    """Trainer subclass that saves the processor alongside model checkpoints.

    Extends the HuggingFace Trainer to ensure the multimodal processor
    configuration is saved at each checkpoint, enabling correct image
    preprocessing during inference.
    """

    def __init__(self, processor: ProcessorMixin | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.processor = processor

    def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
        """Save model checkpoint with processor configuration.

        Args:
            output_dir: Directory to save the checkpoint to.
            state_dict: Optional state dict override.
        """
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        super()._save(output_dir, state_dict)

        # Save processor alongside model checkpoint
        if self.processor is not None:
            self.processor.save_pretrained(output_dir)
            logger.debug("Saved processor to %s", output_dir)


def run_training(
    cfg: dict[str, Any],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    processor: ProcessorMixin | None,
    train_dataset: Any,
    eval_dataset: Any | None = None,
) -> Trainer:
    """Execute the multimodal finetuning training loop.

    Configures training arguments, builds the Trainer instance with
    multimodal-aware settings, and runs the training. Handles processor
    saving at initialization and checkpoints.

    Args:
        cfg: Configuration dictionary with training parameters.
        model: Vision-language model (with or without LoRA adapters).
        tokenizer: Tokenizer for text processing.
        processor: Multimodal processor for image+text handling.
        train_dataset: Training dataset with image-text pairs.
        eval_dataset: Optional validation dataset.

    Returns:
        The Trainer instance after training completes.
    """
    output_dir = cfg.get("output_dir", "./outputs")

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_epochs", 1),
        per_device_train_batch_size=cfg.get("micro_batch_size", 1),
        per_device_eval_batch_size=cfg.get("eval_batch_size", cfg.get("micro_batch_size", 1)),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=cfg.get("learning_rate", 2e-5),
        optim=cfg.get("optimizer", "adamw_torch"),
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.1),
        bf16=cfg.get("bf16", True),
        fp16=cfg.get("fp16", False),
        tf32=cfg.get("tf32", True),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if cfg.get("gradient_checkpointing", True)
        else None,
        logging_steps=cfg.get("logging_steps", 10),
        save_strategy=cfg.get("save_strategy", "steps"),
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=cfg.get("save_total_limit", 3),
        eval_strategy=cfg.get("eval_strategy", "no")
        if eval_dataset is None
        else cfg.get("eval_strategy", "steps"),
        eval_steps=cfg.get("eval_steps", cfg.get("save_steps", 500)),
        dataloader_pin_memory=cfg.get("dataloader_pin_memory", True),
        remove_unused_columns=cfg.get("remove_unused_columns", False),
        report_to=cfg.get("report_to", "none"),
        seed=cfg.get("seed", 42),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        weight_decay=cfg.get("weight_decay", 0.0),
        ddp_find_unused_parameters=cfg.get("ddp_find_unused_parameters", False),
    )

    logger.info("Training configuration:")
    logger.info("  Epochs: %s", training_args.num_train_epochs)
    logger.info("  Batch size: %s", training_args.per_device_train_batch_size)
    logger.info("  Gradient accumulation: %s", training_args.gradient_accumulation_steps)
    logger.info("  Learning rate: %s", training_args.learning_rate)
    logger.info("  Output dir: %s", output_dir)

    trainer = MultimodalTrainer(
        processor=processor,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    logger.info("Starting training...")
    train_result = trainer.train()

    logger.info("Training complete. Metrics:")
    metrics = train_result.metrics
    for key, value in metrics.items():
        logger.info("  %s: %s", key, value)

    return trainer
