#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
MODE=${1:?usage: run_train.sh mix|e8|e9 [smoke|full] [seed]}
PHASE=${2:-smoke}
SEED=${3:-42}
case "$MODE" in mix|e8|e9) ;; *) echo "invalid mode" >&2; exit 2;; esac
if [[ "$PHASE" == "smoke" ]]; then
  OUT=$ROOT/v5/runs/smoke_${MODE}_s${SEED}
  DATA=$ROOT/v5/manifests/mix_smoke.jsonl
else
  OUT=$ROOT/v5/runs/full_${MODE}_s${SEED}
  DATA=$ROOT/v5/manifests/mix.jsonl
fi
[[ -e "$OUT" ]] && { echo "output exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
export V5_LOSS_LOG="$OUT/loss_stats.jsonl"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3} "$PY" "$ROOT/v5/train_mix.py" --mode "$MODE" --phase "$PHASE" --dataset "$DATA" --output-dir "$OUT" --seed "$SEED" --data-seed "$SEED" > "$OUT/train.log" 2>&1
if ! compgen -G "$OUT/adapter_model.*" >/dev/null && [[ ! -e "$OUT/last-checkpoint/adapter_model.safetensors" ]] && ! compgen -G "$OUT/checkpoint-*/adapter_model.*" >/dev/null; then
  echo "missing final adapter" >&2; exit 1
fi
echo "saved $OUT"
