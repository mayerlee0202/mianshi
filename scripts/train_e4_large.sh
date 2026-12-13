#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false

ROOT=/mnt/hdd/lhy/mianshi
MODEL=$ROOT/qwen/Qwen3-VL-2B-Instruct
TRAIN_DATA=$ROOT/data/processed/sft_e4_large/e4_large_train.jsonl
OUTPUT_DIR=$ROOT/output/e4_large_lora
SWIFT=$ROOT/../env/chart_focus/bin/swift

if [[ ! -f "$TRAIN_DATA" ]]; then
  echo "missing training data: $TRAIN_DATA" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/train_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "model: $MODEL"
echo "train_data: $TRAIN_DATA"
echo "output_dir: $OUTPUT_DIR"
echo "log: $LOG_FILE"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || true

"$SWIFT" sft \
  --model "$MODEL" \
  --dataset "$TRAIN_DATA" \
  --split_dataset_ratio 0 \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --gradient_checkpointing true \
  --vit_gradient_checkpointing false \
  --max_length 4096 \
  --packing false \
  --attn_impl sdpa \
  --seed 20261209 \
  --logging_steps 10 \
  --save_steps 100 \
  --save_total_limit 8 \
  --dataset_num_proc 8 \
  --dataloader_num_workers 4 \
  --report_to tensorboard \
  --logging_dir "$OUTPUT_DIR/tensorboard" \
  --output_dir "$OUTPUT_DIR" \
  --add_version false
