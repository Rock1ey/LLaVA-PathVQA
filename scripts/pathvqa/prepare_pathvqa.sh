#!/bin/bash
set -e

PVQA_ROOT=${PVQA_ROOT:-/root/autodl-tmp/pvqa}
PROMPT_STYLE=${PROMPT_STYLE:-short_answer}
OUT_DIR=${OUT_DIR:-./playground/data/pathvqa}

mkdir -p "$OUT_DIR"

python scripts/pathvqa/convert_pathvqa.py \
    --pvqa-root "$PVQA_ROOT" \
    --split train \
    --prompt-style "$PROMPT_STYLE" \
    --format train \
    --output "$OUT_DIR/train_${PROMPT_STYLE}.json"

python scripts/pathvqa/convert_pathvqa.py \
    --pvqa-root "$PVQA_ROOT" \
    --split val \
    --prompt-style "$PROMPT_STYLE" \
    --format eval \
    --output "$OUT_DIR/val_${PROMPT_STYLE}.jsonl" \
    --ref-output "$OUT_DIR/val_${PROMPT_STYLE}_refs.json"

python scripts/pathvqa/convert_pathvqa.py \
    --pvqa-root "$PVQA_ROOT" \
    --split test \
    --prompt-style "$PROMPT_STYLE" \
    --format eval \
    --output "$OUT_DIR/test_${PROMPT_STYLE}.jsonl" \
    --ref-output "$OUT_DIR/test_${PROMPT_STYLE}_refs.json"
