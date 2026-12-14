#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
MODEL=${1:?usage: run_d4_inference.sh mix216|mix432|e8216|e8432 [gpu]}
GPU=${2:-2}
case "$MODEL" in
  mix216) ARM=mix; STEP=216;;
  mix432) ARM=mix; STEP=432;;
  e8216) ARM=e8; STEP=216;;
  e8432) ARM=e8; STEP=432;;
  *) echo "invalid model" >&2; exit 2;;
esac
ADAPTER=$ROOT/v5/runs/full_${ARM}_s42/checkpoint-${STEP}
test -s "$ADAPTER/adapter_model.safetensors"
run() {
  set_name=$1; manifest=$2
  out=$ROOT/v5/predictions/d4_${set_name}_${MODEL}
  log=$ROOT/v5/runs/d4_${set_name}_${MODEL}.log
  test ! -e "$out"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" \
    --experiment "v5_d4_${set_name}_${MODEL}" \
    --manifest "$manifest" --adapter "$ADAPTER" --record-prompt \
    --max-new-tokens 512 --attn-implementation sdpa --device cuda:0 \
    --out-dir "$out" > "$log" 2>&1
  echo "done $MODEL $set_name"
}
run native_val "$ROOT/v5/manifests/native_val.jsonl"
run native_37 "$ROOT/v5/manifests/native_37.jsonl"
run p2_37 "$ROOT/v5/manifests/p2_37.jsonl"
run hfull_p2 "$ROOT/v4/manifests/v3/h_full_P2.jsonl"
