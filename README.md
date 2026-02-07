# Multimodal Vision Finetuning with Axolotl

> Fine-tune vision-language models on image-text instruction data using LoRA adapters, following the Axolotl multimodal training pipeline.

## Overview

### What is this?

This project provides a complete pipeline for fine-tuning vision-language models (VLMs) that understand both images and text. It takes a pre-trained model like Llama 3.2 Vision, Qwen2-VL, or Pixtral, and adapts it to your specific visual tasks using parameter-efficient LoRA training -- meaning you only train a small fraction of the model's weights while preserving its general capabilities.

### Why use this?

Fine-tuning a vision-language model from scratch requires massive compute and data. With this workflow, you can:

- **Specialize** a general-purpose VLM to your domain (medical imaging, document analysis, visual inspection) with as few as a thousand examples
- **Save memory** by using LoRA adapters instead of training all model parameters -- a 11B parameter model can be fine-tuned on a single 24GB GPU
- **Preserve capabilities** the pre-trained model already has while teaching it new visual understanding skills

Without this workflow, you'd need to manually coordinate processor loading, multimodal-aware data handling, vision-specific model class selection, and checkpoint saving with processor configs -- each a source of subtle bugs.

### When to use this?

Use this workflow when you have:

- A dataset of image-text pairs (visual instructions, image Q&A, document understanding examples)
- A pre-trained vision-language model you want to adapt
- A specific visual task the base model doesn't handle well enough

**Example use cases:**
- Teaching a VLM to read and extract information from domain-specific documents
- Fine-tuning for medical image analysis with radiology reports
- Building a visual assistant specialized in product inspection or quality control
- Adapting a model for visual question answering in a specific knowledge domain

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with at least 24GB VRAM (for 7B-11B models with LoRA)
- CUDA 11.8+ and compatible PyTorch

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-axolotl-ai-cloud-axolotl-multimodal-vision-finetuning.git
cd workflow-axolotl-ai-cloud-axolotl-multimodal-vision-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Fine-tune Llama 3.2 Vision with the default config
python scripts/train.py --config config/default.yaml

# Fine-tune Qwen2-VL instead
python scripts/train.py --config config/experiments/qwen2_vl.yaml

# Fine-tune and merge LoRA weights into the base model
python scripts/train.py --config config/default.yaml --merge-lora
```

---

## Project Structure

```
workflow-axolotl-ai-cloud-axolotl-multimodal-vision-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                 # Llama 3.2 Vision default config
│   └── experiments/
│       ├── qwen2_vl.yaml            # Qwen2-VL experiment config
│       └── pixtral.yaml             # Pixtral experiment config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py               # Dataset loading from HuggingFace Hub
│   │   └── processor.py             # Tokenizer and processor initialization
│   ├── models/
│   │   ├── __init__.py
│   │   ├── constants.py             # Multimodal model type mapping
│   │   └── loader.py                # Model loading with LoRA injection
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py               # Training loop with processor saving
│   └── utils/
│       ├── __init__.py
│       ├── config.py                # YAML config loading and validation
│       └── saving.py                # Model/processor saving and LoRA merging
├── scripts/
│   ├── train.py                     # Main training entry point
│   ├── merge_lora.py                # Standalone LoRA merge script
│   └── evaluate.py                  # Inference/evaluation script
└── tests/
    ├── __init__.py
    └── test_config.py               # Configuration loading tests
```

**Why this structure?** The repository follows ML training conventions with clear separation between data handling (`src/data/`), model loading (`src/models/`), training logic (`src/training/`), and utilities (`src/utils/`). Configuration is separated from code so experiments can be tracked by config files alone. Entry-point scripts in `scripts/` provide the CLI interface.

---

## Configuration

All training parameters are controlled via YAML configuration files. The config format is compatible with [Axolotl](https://github.com/axolotl-ai-cloud/axolotl).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `base_model` | HuggingFace model ID (e.g., `meta-llama/Llama-3.2-11B-Vision-Instruct`) | *required* |
| `processor_type` | Processor class for multimodal handling | `AutoProcessor` |
| `datasets` | List of dataset configs with `path`, `type`, `split` | *required* |
| `adapter` | Adapter type (`lora` or omit for full finetune) | `lora` |
| `lora_r` | LoRA rank (higher = more parameters) | `32` |
| `lora_alpha` | LoRA alpha scaling factor | `16` |
| `lora_target_modules` | Regex pattern or list of modules to target | language model layers |
| `num_epochs` | Number of training epochs | `1` |
| `micro_batch_size` | Per-device batch size | `1` |
| `gradient_accumulation_steps` | Gradient accumulation steps | `4` |
| `learning_rate` | Learning rate | `2e-5` |
| `sequence_len` | Maximum sequence length | `8192` |
| `gradient_checkpointing` | Enable gradient checkpointing for memory savings | `true` |
| `bf16` | Use bfloat16 mixed precision | `true` |
| `output_dir` | Directory for saved model and checkpoints | `./outputs` |

### Multimodal-Specific Settings

These settings are required for vision-language model training:

| Parameter | Description | Required Value |
|-----------|-------------|----------------|
| `processor_type` | Must be set for multimodal models | `AutoProcessor` |
| `skip_prepare_dataset` | Skip pre-tokenization (use on-the-fly processing) | `true` |
| `remove_unused_columns` | Preserve image data columns in batches | `false` |
| `sample_packing` | Must be disabled (incompatible with image tensors) | `false` |

### Attention Implementation

Different VLMs have different attention support:

| Model | Recommended Setting |
|-------|-------------------|
| Llama 3.2 Vision | `sdp_attention: true` |
| Qwen2-VL | `flash_attention: true` |
| Pixtral | `flash_attention: true` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Choose a base model

Select a pre-trained VLM from HuggingFace. Supported architectures include:
- **Llama 3.2 Vision** (`meta-llama/Llama-3.2-11B-Vision-Instruct`)
- **Qwen2-VL** (`Qwen/Qwen2-VL-7B-Instruct`)
- **Pixtral** (`mistralai/Pixtral-12B-2409`)
- Any model listed in HuggingFace's `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES`

#### 2. Prepare your dataset

Your dataset should contain image-text instruction pairs. The standard format uses conversational structure with image references:

```json
{
  "messages": [
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is in this image?"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "The image shows..."}]}
  ],
  "images": ["https://example.com/image.jpg"]
}
```

HuggingFace Hub datasets like `HuggingFaceH4/llava-instruct-mix-vsft` work out of the box.

#### 3. Create a configuration file

Copy and modify one of the configs in `config/experiments/`:

```bash
cp config/experiments/qwen2_vl.yaml config/experiments/my_experiment.yaml
# Edit the file with your model, dataset, and training parameters
```

#### 4. Run training

```bash
python scripts/train.py --config config/experiments/my_experiment.yaml
```

#### 5. Evaluate the result

```bash
python scripts/evaluate.py \
    --config config/experiments/my_experiment.yaml \
    --image path/to/test/image.jpg \
    --prompt "Describe what you see in this image."
```

#### 6. (Optional) Merge LoRA weights

To create a standalone model without needing PEFT at inference time:

```bash
python scripts/merge_lora.py --config config/experiments/my_experiment.yaml
```

### Advanced Options

**Override output directory:**
```bash
python scripts/train.py --config config/default.yaml --output-dir ./my_experiment_output
```

**Train with quantization (QLoRA):**
Add to your config:
```yaml
load_in_4bit: true
bnb_4bit_quant_type: nf4
bnb_4bit_use_double_quant: true
```

**Target specific model layers with LoRA:**
Use a regex pattern to target only language model layers while leaving the vision encoder frozen:
```yaml
lora_target_modules: 'model.language_model.layers.[\d]+.(mlp|self_attn).(up|down|gate|q|k|v|o)_proj'
```

**Include cross-attention layers:**
```yaml
lora_target_modules: 'model.language_model.layers.[\d]+.(mlp|cross_attn|self_attn).(up|down|gate|q|k|v|o)_proj'
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Logging uses the `logging` module at appropriate levels (INFO for progress, DEBUG for details).

---

## References

- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) - The reference implementation this workflow is based on
- [Axolotl Multimodal Documentation](https://docs.axolotl.ai/docs/multimodal.html) - Official multimodal training docs
- [PEFT (Parameter-Efficient Fine-Tuning)](https://github.com/huggingface/peft) - LoRA adapter library
- [HuggingFace Transformers](https://github.com/huggingface/transformers) - Model and processor classes

---

## License

This project is provided under the Apache License 2.0, consistent with the Axolotl project it is based on.
