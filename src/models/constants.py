"""
Constants for multimodal model type detection.

Maps model architecture types to their appropriate auto-model classes.
This mirrors Axolotl's MULTIMODAL_AUTO_MODEL_MAPPING from
src/axolotl/loaders/constants.py.
"""

from transformers import AutoModelForImageTextToText

try:
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
    )

    MULTIMODAL_MODEL_TYPES: dict[str, type] = {
        k: AutoModelForImageTextToText
        for k in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    }
except ImportError:
    # Fallback for older transformers versions
    MULTIMODAL_MODEL_TYPES: dict[str, type] = {}

# Common multimodal model types (explicit fallback list)
_KNOWN_MULTIMODAL_TYPES = [
    "llava",
    "llava_next",
    "llava_onevision",
    "mllama",  # Llama 3.2 Vision
    "qwen2_vl",
    "qwen2_5_vl",
    "pixtral",
    "internvl_chat",
    "idefics2",
    "idefics3",
    "paligemma",
    "phi3_v",
    "smolvlm",
]

for model_type in _KNOWN_MULTIMODAL_TYPES:
    MULTIMODAL_MODEL_TYPES.setdefault(model_type, AutoModelForImageTextToText)
