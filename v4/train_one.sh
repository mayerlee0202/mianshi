#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false

ROOT=/mnt/hdd/lhy/mianshi
MODEL=$ROOT/qwen/Qwen3-VL-2B-Instruct
SWIFT=/mnt/hdd/lhy/env/chart_focus/bin/swift
PYTHON_BIN=${PYTHON_BIN:-/mnt/hdd/lhy/env/chart_focus/bin/python}
DATA_DIR=${DATA_DIR:-$ROOT/v4/data/clean_final}
AUDIT_DIR=${AUDIT_DIR:-$ROOT/v4/audit_v2}
ARM=${1:?usage: train_one.sh E5|E6|E7 [seed] [smoke|full]}
SEED=${2:-42}
PHASE=${3:-full}

case "$ARM" in E5|E6|E7) ;; *) echo "invalid arm: $ARM" >&2; exit 2 ;; esac
case "$PHASE" in
  smoke) DATA=$DATA_DIR/${ARM}_smoke.jsonl; EPOCHS=3; SAVE=5; LIMIT=20 ;;
  full)  DATA=$DATA_DIR/${ARM}.jsonl; EPOCHS=3; SAVE=25; LIMIT=20 ;;
  *) echo "invalid phase: $PHASE" >&2; exit 2 ;;
esac

if [[ ! -f "$DATA" ]]; then
  echo "missing data: $DATA" >&2
  exit 1
fi

QUALITY_GATE=${QUALITY_GATE:-$ROOT/v4/reports/quality_gate.json}
if [[ "$PHASE" == "full" && "${SKIP_QUALITY_GATE:-${SKIP_AUDIT_GATE:-0}}" != "1" ]]; then
  if ! "$PYTHON_BIN" - "$QUALITY_GATE" <<'PY'
import json
import sys
g = json.load(open(sys.argv[1]))
if g.get("engineering_gate") != "PASS":
    sys.exit(1)
if not str(g.get("formal_training", "")).startswith("ALLOWED"):
    sys.exit(1)
PY
  then
    echo "engineering quality gate is not PASS/ALLOWED: $QUALITY_GATE" >&2
    exit 1
  fi
  echo "engineering gate: PASS (original blind audit remains FAIL)"
fi

OUTPUT_DIR=$ROOT/v4/runs/${PHASE}_${ARM}_s${SEED}
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "output already exists: $OUTPUT_DIR" >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR"
LOG_FILE=$OUTPUT_DIR/train.log
exec > >(tee -a "$LOG_FILE") 2>&1

echo "arm: $ARM"
echo "seed: $SEED"
echo "phase: $PHASE"
echo "model: $MODEL"
echo "data: $DATA"
echo "output: $OUTPUT_DIR"
wc -l "$DATA"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || true

"$SWIFT" sft \
  --model "$MODEL" \
  --dataset "$DATA" \
  --split_dataset_ratio 0 \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --optim adamw_torch \
  --max_grad_norm 1.0 \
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
  --seed "$SEED" \
  --data_seed "$SEED" \
  --logging_steps 5 \
  --save_strategy steps \
  --save_steps "$SAVE" \
  --save_total_limit "$LIMIT" \
  --dataset_num_proc 8 \
  --dataloader_num_workers 4 \
  --report_to tensorboard \
  --logging_dir "$OUTPUT_DIR/tensorboard" \
  --output_dir "$OUTPUT_DIR" \
  --add_version false

if ! compgen -G "$OUTPUT_DIR/adapter_model.*" >/dev/null \
   && [[ ! -e "$OUTPUT_DIR/last-checkpoint/adapter_model.safetensors" ]] \
   && ! compgen -G "$OUTPUT_DIR/checkpoint-*/adapter_model.*" >/dev/null; then
  echo "missing final adapter in $OUTPUT_DIR, last-checkpoint, or checkpoint-*" >&2
  exit 1
fi
echo "final adapter saved: $OUTPUT_DIR"
