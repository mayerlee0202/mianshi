#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/hdd/lhy/mianshi
MODEL=$ROOT/qwen/Qwen3-VL-2B-Instruct
SWIFT=/mnt/hdd/lhy/env/chart_focus/bin/swift
DATA=$ROOT/v4/data/clean_final/E7.jsonl
OUTROOT=$ROOT/v4/runs/throughput
STEPS=${STEPS:-30}
GPU=${GPU:-2}

mkdir -p "$OUTROOT"
for cfg in "m1ga16:1:16" "m2ga8:2:8" "m4ga4:4:4"; do
  IFS=: read -r name micro accum <<< "$cfg"
  out=$OUTROOT/${name}
  if [[ -e "$out" ]]; then
    echo "output exists: $out" >&2
    exit 1
  fi
  mkdir -p "$out"
  log=$out/train.log
  mem=$out/memory.csv
  echo "running $name micro=$micro accum=$accum"
  (
    while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" || true
      sleep 1
    done
  ) > "$mem" &
  mon=$!
  set +e
  CUDA_VISIBLE_DEVICES="$GPU" "$SWIFT" sft \
    --model "$MODEL" \
    --dataset "$DATA" \
    --split_dataset_ratio 0 \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --max_steps "$STEPS" \
    --per_device_train_batch_size "$micro" \
    --gradient_accumulation_steps "$accum" \
    --learning_rate 1e-4 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0 \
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
    --seed 42 \
    --data_seed 42 \
    --logging_steps 1 \
    --include_tokens_per_second true \
    --save_strategy no \
    --dataset_num_proc 8 \
    --dataloader_num_workers 4 \
    --report_to none \
    --output_dir "$out" \
    --add_version false > "$log" 2>&1
  code=$?
  set -e
  kill "$mon" 2>/dev/null || true
  wait "$mon" 2>/dev/null || true
  if [[ $code -ne 0 ]]; then
    echo "failed $name (exit $code)" >&2
    tail -n 20 "$log" >&2
    exit $code
  fi
done
