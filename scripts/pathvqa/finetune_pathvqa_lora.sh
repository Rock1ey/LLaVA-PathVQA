#!/bin/bash
set -e

PVQA_ROOT=${PVQA_ROOT:-/root/autodl-tmp/pvqa}
PROMPT_STYLE=${PROMPT_STYLE:-short_answer}
OUT_DIR=${OUT_DIR:-./playground/data/pathvqa}
MODEL_PATH=${MODEL_PATH:-liuhaotian/llava-v1.5-7b}
VISION_TOWER=${VISION_TOWER:-/root/autodl-tmp/hf-models/clip-vit-large-patch14-336}
OUTPUT_DIR=${OUTPUT_DIR:-./checkpoints/llava-v1.5-7b-pathvqa-lora-${PROMPT_STYLE}}

mkdir -p "$OUT_DIR"

python scripts/pathvqa/convert_pathvqa.py \
    --pvqa-root "$PVQA_ROOT" \
    --split train \
    --prompt-style "$PROMPT_STYLE" \
    --format train \
    --output "$OUT_DIR/train_${PROMPT_STYLE}.json"

deepspeed llava/train/train.py \
    --lora_enable True --lora_r 128 --lora_alpha 256 --mm_projector_lr 2e-5 \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path "$MODEL_PATH" \
    --version v1 \
    --data_path "$OUT_DIR/train_${PROMPT_STYLE}.json" \
    --image_folder "$PVQA_ROOT/images" \
    --vision_tower "$VISION_TOWER" \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "epoch" \
    --save_total_limit 3 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none
