#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
stream=$1
case "$stream" in
  E5)
    ARM=E5; STEP=25; GPU=5
    for p in P1 P2; do
      out=$ROOT/v4/predictions/val_final_E5_25_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment val_final_E5_25_$p --manifest "$ROOT/v4/manifests/v3/val_selection_$p.jsonl" --adapter "$ROOT/v4/runs/full_E5_s42/checkpoint-25" --record-prompt --max-new-tokens 128 --out-dir "$out" > "$ROOT/v4/runs/full_E5_s42/eval_val_$p.log" 2>&1
    done
    for p in P0 P1 P2; do
      toks=128
      out=$ROOT/v4/predictions/h_full_E5_${STEP}_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment h_full_E5_${STEP}_$p --manifest "$ROOT/v4/manifests/v3/h_full_$p.jsonl" --adapter "$ROOT/v4/runs/full_E5_s42/checkpoint-${STEP}" --record-prompt --max-new-tokens $toks --out-dir "$out" > "$ROOT/v4/runs/full_E5_s42/eval_hfull_$p.log" 2>&1
    done
    ;;
  E6)
    ARM=E6; STEP=250; GPU=5
    for p in P1 P2; do
      out=$ROOT/v4/predictions/val_final_E6_250_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment val_final_E6_250_$p --manifest "$ROOT/v4/manifests/v3/val_selection_$p.jsonl" --adapter "$ROOT/v4/runs/full_E6_s42/checkpoint-250" --record-prompt --max-new-tokens 128 --out-dir "$out" > "$ROOT/v4/runs/full_E6_s42/eval_val_$p.log" 2>&1
    done
    for p in P0 P1 P2; do
      toks=128
      out=$ROOT/v4/predictions/h_full_E6_${STEP}_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment h_full_E6_${STEP}_$p --manifest "$ROOT/v4/manifests/v3/h_full_$p.jsonl" --adapter "$ROOT/v4/runs/full_E6_s42/checkpoint-${STEP}" --record-prompt --max-new-tokens $toks --out-dir "$out" > "$ROOT/v4/runs/full_E6_s42/eval_hfull_$p.log" 2>&1
    done
    ;;
  E7)
    ARM=E7; STEP=150; GPU=7
    for p in P1 P2; do
      out=$ROOT/v4/predictions/val_final_E7_150_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment val_final_E7_150_$p --manifest "$ROOT/v4/manifests/v3/val_selection_$p.jsonl" --adapter "$ROOT/v4/runs/full_E7_s42/checkpoint-150" --record-prompt --max-new-tokens 128 --out-dir "$out" > "$ROOT/v4/runs/full_E7_s42/eval_val_$p.log" 2>&1
    done
    for p in P0 P1 P2; do
      toks=128
      out=$ROOT/v4/predictions/h_full_E7_${STEP}_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment h_full_E7_${STEP}_$p --manifest "$ROOT/v4/manifests/v3/h_full_$p.jsonl" --adapter "$ROOT/v4/runs/full_E7_s42/checkpoint-${STEP}" --record-prompt --max-new-tokens $toks --out-dir "$out" > "$ROOT/v4/runs/full_E7_s42/eval_hfull_$p.log" 2>&1
    done
    for p in P0 P1 P2; do
      toks=128
      out=$ROOT/v4/predictions/h_clean_E4L600_$p
      [[ -f $out/predictions.jsonl ]] || CUDA_VISIBLE_DEVICES=$GPU "$PY" "$ROOT/scripts/run_inference.py" --experiment h_clean_E4L600_$p --manifest "$ROOT/v4/manifests/v3/h_clean_$p.jsonl" --adapter "$ROOT/output/e4_large_lora/checkpoint-600" --record-prompt --max-new-tokens $toks --out-dir "$out" > "$ROOT/v4/runs/full_E7_s42/eval_hclean_e4_$p.log" 2>&1
    done
    ;;
esac
