#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
MODEL=$1; GPU=$2; ADAPTER=${3:-}
OUT=$ROOT/v5/predictions/native_val_${MODEL}
mkdir -p "$(dirname "$OUT")"
if [ -n "$ADAPTER" ]; then
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment v5_native_val_${MODEL} --manifest "$ROOT/v5/manifests/native_val.jsonl" --adapter "$ADAPTER" --record-prompt --max-new-tokens 512 --out-dir "$OUT" > "$ROOT/v5/runs/native_val_${MODEL}.log" 2>&1
else
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment v5_native_val_${MODEL} --manifest "$ROOT/v5/manifests/native_val.jsonl" --record-prompt --max-new-tokens 512 --out-dir "$OUT" > "$ROOT/v5/runs/native_val_${MODEL}.log" 2>&1
fi
