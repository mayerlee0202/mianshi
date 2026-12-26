#!/usr/bin/env bash
set -u
ROOT=/mnt/hdd/lhy/mianshi
cd "$ROOT"
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
BASE_MAN=v6/reports/e10_stage2_diagnostics/manifests
OUT_ROOT=v6/runs/e10_stage2_eval
LOG_DIR=v6/reports/e10_stage2_diagnostics/logs
mkdir -p "$OUT_ROOT" "$LOG_DIR"
run_job() {
  name="$1"; gpu="$2"; prompt="$3"; adapter="$4"; exp="$5"
  echo "START $(date -Is) $name gpu=$gpu" >> "$LOG_DIR/jobs_status.txt"
  (
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/run_inference.py \
      --experiment "$exp" --manifest "$BASE_MAN/all_${prompt}.jsonl" --adapter "$adapter" \
      --record-prompt --max-new-tokens 512 --attn-implementation sdpa \
      --device cuda:0 --out-dir "$OUT_ROOT/$name" \
      > "$LOG_DIR/$name.stdout.txt" 2>&1
    rc=$?
    echo "$rc" > "$LOG_DIR/$name.rc"
    echo "DONE $(date -Is) $name rc=$rc" >> "$LOG_DIR/jobs_status.txt"
  ) &
}
rm -f "$LOG_DIR/jobs_status.txt" "$LOG_DIR"/*.rc
run_job e9_D3   2 D3 v5/runs/full_e9_s42/checkpoint-432 stage2_e9_D3
run_job e9_D4   2 D4 v5/runs/full_e9_s42/checkpoint-432 stage2_e9_D4
run_job e10a_D3 2 D3 v6/runs/full_e10_a_s42/checkpoint-432 stage2_e10a_D3
run_job e10a_D4 3 D4 v6/runs/full_e10_a_s42/checkpoint-432 stage2_e10a_D4
run_job e10b_D3 3 D3 v6/runs/full_e10_b_s42/checkpoint-432 stage2_e10b_D3
run_job e10b_D4 3 D4 v6/runs/full_e10_b_s42/checkpoint-432 stage2_e10b_D4
wait
echo "ALL_STAGE2_INFERENCE_DONE $(date -Is)" >> "$LOG_DIR/jobs_status.txt"
