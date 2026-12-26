#!/usr/bin/env bash
set -u
ROOT=/mnt/hdd/lhy/mianshi
cd "$ROOT"
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
BASE_MAN=v6/reports/e10_stage1_eval/manifests
OUT_ROOT=v6/runs/e10_stage1_eval
LOG_DIR=v6/reports/e10_stage1_eval/logs
mkdir -p "$OUT_ROOT" "$LOG_DIR"
run_job() {
  name="$1"; gpu="$2"; manifest="$3"; adapter="$4"; exp="$5"
  echo "START $(date -Is) $name gpu=$gpu" >> "$LOG_DIR/jobs_status.txt"
  (
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/run_inference.py \
      --experiment "$exp" --manifest "$manifest" --adapter "$adapter" \
      --record-prompt --max-new-tokens 512 --attn-implementation sdpa \
      --device cuda:0 --out-dir "$OUT_ROOT/$name" \
      > "$LOG_DIR/$name.stdout.txt" 2>&1
    rc=$?
    echo "$rc" > "$LOG_DIR/$name.rc"
    echo "DONE $(date -Is) $name rc=$rc" >> "$LOG_DIR/jobs_status.txt"
  ) &
}
rm -f "$LOG_DIR/jobs_status.txt" "$LOG_DIR"/*.rc
run_job e10a_direct 2 "$BASE_MAN/all_direct.jsonl" v6/runs/full_e10_a_s42/checkpoint-432 stage1_e10a_direct
run_job e10a_p2     2 "$BASE_MAN/all_p2.jsonl"     v6/runs/full_e10_a_s42/checkpoint-432 stage1_e10a_p2
run_job e10a_p3     2 "$BASE_MAN/all_p3.jsonl"     v6/runs/full_e10_a_s42/checkpoint-432 stage1_e10a_p3
run_job e10b_direct 3 "$BASE_MAN/all_direct.jsonl" v6/runs/full_e10_b_s42/checkpoint-432 stage1_e10b_direct
run_job e10b_p2     3 "$BASE_MAN/all_p2.jsonl"     v6/runs/full_e10_b_s42/checkpoint-432 stage1_e10b_p2
run_job e10b_p3     3 "$BASE_MAN/all_p3.jsonl"     v6/runs/full_e10_b_s42/checkpoint-432 stage1_e10b_p3
run_job e9_hfull_direct 6 "$BASE_MAN/h_full_direct.jsonl" v5/runs/full_e9_s42/checkpoint-432 stage1_e9_hfull_direct
run_job e9_hfull_p2     6 "$BASE_MAN/h_full_p2.jsonl"     v5/runs/full_e9_s42/checkpoint-432 stage1_e9_hfull_p2
run_job e9_p3           7 "$BASE_MAN/all_p3.jsonl"         v5/runs/full_e9_s42/checkpoint-432 stage1_e9_p3
wait
echo "ALL_INFERENCE_DONE $(date -Is)" >> "$LOG_DIR/jobs_status.txt"
