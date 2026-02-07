"""
Vision-language model loading with multimodal architecture detection.

Handles loading pre-trained vision-language models with the correct auto-model
class, configuring quantization, and optionally injecting LoRA adapters.
"""

import logging
from typing import Any

import torch
from peft import (
    LoraConfig,
    PeftConfig,
    PeftModel,
    TaskType,
    get_peft_model,
)
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.models.constants import MULTIMODAL_MODEL_TYPES

logger = logging.getLogger(__name__)


def load_vision_language_model(
    cfg: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
) -> tuple[PreTrainedModel | PeftModel, PeftConfig | None]:
    """Load a vision-language model with optional LoRA adapter injection.

    Detects the model architecture and selects the appropriate auto-model class
    (e.g., AutoModelForImageTextToText). Supports quantization via
    BitsAndBytes and LoRA adapter injection via PEFT.

    Args:
        cfg: Configuration dictionary with model and adapter settings.
            - base_model: HuggingFace model ID or local path.
            - adapter: Adapter type ("lora" or None).
            - load_in_4bit/load_in_8bit: Quantization flags.
            - lora_r, lora_alpha, lora_dropout: LoRA parameters.
            - lora_target_modules: Target module pattern for LoRA.
            - bf16/fp16: Mixed precision flags.
            - trust_remote_code: Whether to trust remote code.
        tokenizer: Pre-loaded tokenizer instance.

    Returns:
        Tuple of (model, peft_config). peft_config is None if no adapter
        is configured.
    """
    base_model = cfg["base_model"]
    trust_remote_code = cfg.get("trust_remote_code", False)

    # Detect model architecture
    auto_model_cls = _get_auto_model_class(base_model, trust_remote_code)
    logger.info("Using model class: %s", auto_model_cls.__name__)

    # Configure quantization
    quantization_config = _get_quantization_config(cfg)

    # Determine compute dtype
    dtype = _get_compute_dtype(cfg)

    # Determine attention implementation
    attn_implementation = None
    if cfg.get("flash_attention"):
        attn_implementation = "flash_attention_2"
    elif cfg.get("sdp_attention"):
        attn_implementation = "sdpa"

    # Load model
    logger.info("Loading model: %s", base_model)
    model_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": base_model,
        "trust_remote_code": trust_remote_code,
        "torch_dtype": dtype,
    }

    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation

    model = auto_model_cls.from_pretrained(**model_kwargs)

    # Resize embeddings if tokenizer has more tokens
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
        logger.info(
            "Resized embeddings: %d -> %d",
            model.config.vocab_size,
            len(tokenizer),
        )

    # Enable gradient checkpointing
    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        logger.info("Gradient checkpointing enabled")

    # Inject LoRA adapters
    peft_config = None
    if cfg.get("adapter") == "lora":
        model, peft_config = _inject_lora(model, cfg)

    return model, peft_config


def _get_auto_model_class(
    model_name: str, trust_remote_code: bool
) -> type:
    """Determine the correct auto-model class for the given model.

    Loads the model config to check the model_type against the multimodal
    mapping. Falls back to AutoModelForImageTextToText for multimodal
    workflows.

    Args:
        model_name: HuggingFace model ID or local path.
        trust_remote_code: Whether to trust remote code.

    Returns:
        Auto-model class for loading the model.
    """
    try:
        model_config = AutoConfig.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        model_type = getattr(model_config, "model_type", None)

        if model_type and model_type in MULTIMODAL_MODEL_TYPES:
            cls = MULTIMODAL_MODEL_TYPES[model_type]
            if isinstance(cls, str):
                return AutoModelForImageTextToText
            return cls

        logger.info(
            "Model type '%s' not in multimodal mapping, using AutoModelForImageTextToText",
            model_type,
        )
    except Exception as e:
        logger.warning("Could not auto-detect model type: %s", e)

    return AutoModelForImageTextToText


def _get_quantization_config(cfg: dict[str, Any]) -> BitsAndBytesConfig | None:
    """Build a BitsAndBytes quantization config if requested.

    Args:
        cfg: Configuration dictionary.

    Returns:
        BitsAndBytesConfig or None.
    """
    if cfg.get("load_in_4bit"):
        compute_dtype = _get_compute_dtype(cfg)
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
        )
    if cfg.get("load_in_8bit"):
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def _get_compute_dtype(cfg: dict[str, Any]) -> torch.dtype:
    """Determine the compute dtype from configuration flags.

    Args:
        cfg: Configuration dictionary with bf16/fp16 flags.

    Returns:
        torch.dtype for computation.
    """
    if cfg.get("bf16"):
        return torch.bfloat16
    if cfg.get("fp16"):
        return torch.float16
    return torch.float32


def _inject_lora(
    model: PreTrainedModel,
    cfg: dict[str, Any],
) -> tuple[PeftModel, LoraConfig]:
    """Configure and inject LoRA adapters into the model.

    For vision-language models, LoRA targets are typically applied to the
    language model's attention and MLP layers, with optional targeting of
    cross-attention layers. A regex pattern can be used for precise targeting.

    Args:
        model: Pre-trained vision-language model.
        cfg: Configuration dictionary with LoRA parameters.

    Returns:
        Tuple of (PeftModel with adapters, LoraConfig).
    """
    lora_r = cfg.get("lora_r", 32)
    lora_alpha = cfg.get("lora_alpha", 16)
    lora_dropout = cfg.get("lora_dropout", 0.05)
    target_modules = cfg.get("lora_target_modules")
    modules_to_save = cfg.get("lora_modules_to_save")

    # Auto-detect target modules if not specified
    if target_modules is None:
        if cfg.get("lora_target_linear", True):
            target_modules = "all-linear"
            logger.info("Targeting all linear layers with LoRA")
        else:
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

    logger.info(
        "LoRA config: r=%d, alpha=%d, dropout=%.3f, targets=%s",
        lora_r,
        lora_alpha,
        lora_dropout,
        target_modules if isinstance(target_modules, str) else str(target_modules),
    )

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        task_type=TaskType.CAUSAL_LM,
        bias=cfg.get("lora_bias", "none"),
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, lora_config
