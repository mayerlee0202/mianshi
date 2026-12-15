#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
MODEL=${1:?usage: run_e9_eval_inference.sh 216|432 [gpu]}
GPU=${2:-4}
case "$MODEL" in
  216) KEY=e9216; STEP=216;;
  432) KEY=e9432; STEP=432;;
  *) echo "invalid model" >&2; exit 2;;
esac
ADAPTER=$ROOT/v5/runs/full_e9_s42/checkpoint-${STEP}
test -s "$ADAPTER/adapter_model.safetensors"
run() {
  set_name=$1; manifest=$2
  out=$ROOT/v5/predictions/e9eval_${set_name}_${KEY}
  log=$ROOT/v5/runs/e9eval_${set_name}_${KEY}.log
  test ! -e "$out"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" \
    --experiment "v5_e9eval_${set_name}_${KEY}" \
    --manifest "$manifest" --adapter "$ADAPTER" --record-prompt \
    --max-new-tokens 512 --attn-implementation sdpa --device cuda:0 \
    --out-dir "$out" > "$log" 2>&1
  echo "done $KEY $set_name"
}
run native_val "$ROOT/v5/manifests/native_val.jsonl"
run native_37 "$ROOT/v5/manifests/native_37.jsonl"
run p2_37 "$ROOT/v5/manifests/p2_37.jsonl"
run hfull_p2 "$ROOT/v4/manifests/v3/h_full_P2.jsonl"
