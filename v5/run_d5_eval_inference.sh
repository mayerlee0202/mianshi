#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
ARM=${1:?usage: run_d5_eval_inference.sh mix|e8|e9 seed gpu}
SEED=${2:?...}
GPU=${3:-4}
case "$ARM" in mix|e8|e9) ;; *) echo "invalid arm" >&2; exit 2;; esac
case "$SEED" in 123|2026) ;; *) echo "D5 only trains seeds 123 and 2026" >&2; exit 2;; esac
KEY=${ARM}_s${SEED}
ADAPTER=$ROOT/v5/runs/full_${ARM}_s${SEED}/checkpoint-432
test -s "$ADAPTER/adapter_model.safetensors"
run() {
  set_name=$1; manifest=$2
  out=$ROOT/v5/predictions/d5_${set_name}_${KEY}
  log=$ROOT/v5/runs/d5_${set_name}_${KEY}.log
  test ! -e "$out"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" \
    --experiment "v5_d5_${set_name}_${KEY}" \
    --manifest "$manifest" --adapter "$ADAPTER" --record-prompt \
    --max-new-tokens 512 --attn-implementation sdpa --device cuda:0 \
    --out-dir "$out" > "$log" 2>&1
  echo "done $KEY $set_name"
}
run native_val "$ROOT/v5/manifests/native_val.jsonl"
run native_37 "$ROOT/v5/manifests/native_37.jsonl"
run p2_37 "$ROOT/v5/manifests/p2_37.jsonl"
run hfull_p2 "$ROOT/v4/manifests/v3/h_full_P2.jsonl"
