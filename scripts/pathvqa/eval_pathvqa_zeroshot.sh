#!/bin/bash
set -e

PVQA_ROOT=${PVQA_ROOT:-/root/autodl-tmp/pvqa}
PROMPT_STYLE=${PROMPT_STYLE:-short_answer}
MODEL_PATH=${MODEL_PATH:-liuhaotian/llava-v1.5-7b}
MODEL_BASE=${MODEL_BASE:-}
MODEL_NAME=${MODEL_NAME:-llava-v1.5-7b}
CONV_MODE=${CONV_MODE:-vicuna_v1}
NUM_BEAMS=${NUM_BEAMS:-1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-20}
TEMPERATURE=${TEMPERATURE:-0}
OUT_DIR=${OUT_DIR:-./playground/data/pathvqa}
ANSWER_DIR=${ANSWER_DIR:-./playground/data/eval/pathvqa/answers/${MODEL_NAME}_${PROMPT_STYLE}}

mkdir -p "$OUT_DIR" "$ANSWER_DIR"

python scripts/pathvqa/convert_pathvqa.py \
    --pvqa-root "$PVQA_ROOT" \
    --split test \
    --prompt-style "$PROMPT_STYLE" \
    --format eval \
    --output "$OUT_DIR/test_${PROMPT_STYLE}.jsonl" \
    --ref-output "$OUT_DIR/test_${PROMPT_STYLE}_refs.json"

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

MODEL_BASE_ARGS=()
if [ -n "$MODEL_BASE" ]; then
    MODEL_BASE_ARGS=(--model-base "$MODEL_BASE")
fi

for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path "$MODEL_PATH" \
        "${MODEL_BASE_ARGS[@]}" \
        --question-file "$OUT_DIR/test_${PROMPT_STYLE}.jsonl" \
        --image-folder "$PVQA_ROOT/images" \
        --answers-file "$ANSWER_DIR/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks "$CHUNKS" \
        --chunk-idx "$IDX" \
        --temperature "$TEMPERATURE" \
        --num_beams "$NUM_BEAMS" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --conv-mode "$CONV_MODE" &
done

wait

MERGED="$ANSWER_DIR/merge.jsonl"
> "$MERGED"
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat "$ANSWER_DIR/${CHUNKS}_${IDX}.jsonl" >> "$MERGED"
done

python scripts/pathvqa/eval_pathvqa.py \
    --answers-file "$MERGED" \
    --ref-file "$OUT_DIR/test_${PROMPT_STYLE}_refs.json" \
    --output-file "$ANSWER_DIR/metrics.json"
