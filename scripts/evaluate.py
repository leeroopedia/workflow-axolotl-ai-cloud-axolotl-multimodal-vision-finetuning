#!/usr/bin/env python3
"""
Run inference with a fine-tuned vision-language model.

Loads a trained model (with or without LoRA adapter) and runs inference
on a sample image to verify the training results.

Usage:
    python scripts/evaluate.py --config config/default.yaml --image path/to/image.jpg --prompt "Describe this image."
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run inference with a fine-tuned vision-language model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the fine-tuned model. Defaults to config output_dir.",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path or URL to the input image.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe this image in detail.",
        help="Text prompt to send alongside the image.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum number of tokens to generate.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_path = args.model_path or cfg.get("output_dir", "./outputs")
    trust_remote_code = cfg.get("trust_remote_code", False)

    # Load model and processor
    logger.info("Loading model from: %s", model_path)
    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )

    # Try loading as merged model first, fall back to base + adapter
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
    except Exception:
        logger.info("Loading as base model + LoRA adapter...")
        base_model = cfg["base_model"]
        model = AutoModelForImageTextToText.from_pretrained(
            base_model, trust_remote_code=trust_remote_code
        )
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_path)

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Load image
    logger.info("Loading image: %s", args.image)
    if args.image.startswith("http"):
        import requests
        from io import BytesIO

        response = requests.get(args.image)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(args.image).convert("RGB")

    # Build conversation
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]

    # Apply chat template and process
    text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=text, return_tensors="pt").to(device)

    # Generate
    logger.info("Generating response (max_new_tokens=%d)...", args.max_new_tokens)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    # Decode only the generated tokens
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print("\n" + "=" * 60)
    print(f"Prompt: {args.prompt}")
    print(f"Response: {response}")
    print("=" * 60)


if __name__ == "__main__":
    main()
