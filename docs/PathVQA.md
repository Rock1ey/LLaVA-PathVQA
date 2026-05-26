# PathVQA Experiments

This project keeps LLaVA's native training and evaluation flow, and adapts
PathVQA with lightweight conversion and metric scripts.

## Key Code

- Model loading: `llava/model/builder.py`
- LLaVA model architecture: `llava/model/llava_arch.py`
- Language model wrappers: `llava/model/language_model/`
- Conversation templates: `llava/conversation.py`
- Zero-shot VQA inference: `llava/eval/model_vqa_loader.py`
- Fine-tuning entry: `llava/train/train_mem.py`
- Fine-tuning implementation: `llava/train/train.py`
- PathVQA conversion: `scripts/pathvqa/convert_pathvqa.py`
- PathVQA metrics: `scripts/pathvqa/eval_pathvqa.py`

## Prompt

Use the same task prompt as the current BLIP2 baseline:

```text
Question: {question} Short answer:
```

LLaVA still wraps this text with its own conversation template and `<image>`
token. This keeps the task prompt comparable while respecting LLaVA's native
input format.

## Prepare Data

```bash
PVQA_ROOT=/root/autodl-tmp/pvqa \
PROMPT_STYLE=short_answer \
bash scripts/pathvqa/prepare_pathvqa.sh
```

This creates files under `playground/data/pathvqa/`.

## Zero-Shot

```bash
CUDA_VISIBLE_DEVICES=0,1 \
PVQA_ROOT=/root/autodl-tmp/pvqa \
MODEL_PATH=/root/autodl-tmp/hf-models/llava-v1.5-7b \
MODEL_NAME=llava-v1.5-7b \
PROMPT_STYLE=short_answer \
bash scripts/pathvqa/eval_pathvqa_zeroshot.sh
```

The script writes merged predictions and metrics to:

```text
playground/data/eval/pathvqa/answers/${MODEL_NAME}_${PROMPT_STYLE}/
```

## LoRA Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=0,1 \
PVQA_ROOT=/root/autodl-tmp/pvqa \
MODEL_PATH=/root/autodl-tmp/hf-models/llava-v1.5-7b \
PROMPT_STYLE=short_answer \
bash scripts/pathvqa/finetune_pathvqa_lora.sh
```

The default script trains LLaVA-1.5-7B with LoRA for 3 epochs. After training,
evaluate the LoRA checkpoint by passing `MODEL_PATH` and `MODEL_BASE`:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
PVQA_ROOT=/root/autodl-tmp/pvqa \
MODEL_PATH=./checkpoints/llava-v1.5-7b-pathvqa-lora-short_answer \
MODEL_BASE=/root/autodl-tmp/hf-models/llava-v1.5-7b \
MODEL_NAME=llava-v1.5-7b-pathvqa-lora-short_answer \
PROMPT_STYLE=short_answer \
bash scripts/pathvqa/eval_pathvqa_zeroshot.sh
```

## Metrics

The metric script reports the same fields as the BLIP2 PathVQA task:

- `agg_metrics`
- `yes_no_acc`
- `yes_no_f1`
- `other_token_f1`
- `other_norm_em`
- `yes_no_count`
- `other_count`
- `total_count`
