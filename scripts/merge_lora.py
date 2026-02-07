#!/usr/bin/env python3
"""
Merge LoRA adapter weights into a base vision-language model.

Takes a trained LoRA adapter and merges it into the base model to produce
a standalone model that can be used without the PEFT library.

Usage:
    python scripts/merge_lora.py --config config/default.yaml
    python scripts/merge_lora.py --config config/default.yaml --output-dir ./merged_model
    python scripts/merge_lora.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, AutoProcessor

from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter weights into the base vision-language model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Path to the trained LoRA adapter. Defaults to config output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for the merged model. Defaults to {output_dir}/merged.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    adapter_path = args.adapter_path or cfg.get("output_dir", "./outputs")
    output_dir = args.output_dir or str(Path(adapter_path) / "merged")

    base_model = cfg["base_model"]
    trust_remote_code = cfg.get("trust_remote_code", False)

    # Load base model
    logger.info("Loading base model: %s", base_model)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model, trust_remote_code=trust_remote_code
    )

    # Load LoRA adapter
    logger.info("Loading LoRA adapter from: %s", adapter_path)
    model = PeftModel.from_pretrained(model, adapter_path)

    # Merge weights
    logger.info("Merging LoRA weights into base model...")
    model = model.merge_and_unload(progressbar=True)

    # Save merged model
    logger.info("Saving merged model to: %s", output_dir)
    model.save_pretrained(output_dir)

    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        base_model, trust_remote_code=trust_remote_code
    )
    tokenizer.save_pretrained(output_dir)

    # Save processor
    processor = AutoProcessor.from_pretrained(
        base_model, trust_remote_code=trust_remote_code
    )
    processor.save_pretrained(output_dir)

    logger.info("Merged model saved to %s", output_dir)


if __name__ == "__main__":
    main()
