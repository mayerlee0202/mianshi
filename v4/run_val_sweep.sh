#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
ARM=$1
GPU=$2
STEPS="25 50 75 100 125 150 175 200 225 250 275 300 325 350 366"
CAND=$ROOT/v4/predictions/val_sweep_candidates_${ARM}.json
printf '[' > "$CAND"
first=1
for s in $STEPS; do
  out=$ROOT/v4/predictions/val_sweep_${ARM}_${s}
  if [[ ! -f "$out/predictions.jsonl" ]]; then
    CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" \
      --experiment val_sweep_${ARM}_${s} \
      --manifest "$ROOT/v4/manifests/v3/val_selection_P0.jsonl" \
      --adapter "$ROOT/v4/runs/full_${ARM}_s42/checkpoint-${s}" \
      --record-prompt --max-new-tokens 512 --out-dir "$out" \
      > "$ROOT/v4/runs/full_${ARM}_s42/eval_step_${s}.log" 2>&1
  fi
  [[ $first -eq 0 ]] && printf ',' >> "$CAND"
  first=0
  printf '{"step": %s, "path": "%s"}' "$s" "$out/predictions.jsonl" >> "$CAND"
done
printf ']' >> "$CAND"
"$PY" "$ROOT/scripts/select_checkpoint.py" --candidates "$CAND" --source "$ROOT/data/processed/val_selection/selection_300.jsonl" --prompt P0 --out "$ROOT/v4/reports/selection_${ARM}.json"
