#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
MODEL=$1; GPU=$2; ADAPTER=${3:-}
run(){ exp=$1; man=$2; out=$3; log=$4; if [ -n "$ADAPTER" ]; then CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment "$exp" --manifest "$man" --adapter "$ADAPTER" --record-prompt --max-new-tokens 512 --out-dir "$out" > "$log" 2>&1; else CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment "$exp" --manifest "$man" --record-prompt --max-new-tokens 512 --out-dir "$out" > "$log" 2>&1; fi; }
run v5_native_37_${MODEL} "$ROOT/v5/manifests/native_37.jsonl" "$ROOT/v5/predictions/native_37_${MODEL}" "$ROOT/v5/runs/native_37_${MODEL}.log"
run v5_p2_37_${MODEL} "$ROOT/v5/manifests/p2_37.jsonl" "$ROOT/v5/predictions/p2_37_${MODEL}" "$ROOT/v5/runs/p2_37_${MODEL}.log"
run v5_hfull_p2_${MODEL} "$ROOT/v4/manifests/v3/h_full_P2.jsonl" "$ROOT/v5/predictions/hfull_p2_${MODEL}" "$ROOT/v5/runs/hfull_p2_${MODEL}.log"
