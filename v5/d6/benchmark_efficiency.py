#!/usr/bin/env python3
"""Unified inference-efficiency statistics.

Two modes:
  * --predictions: summarize an existing run (tokens/latency/peak memory from
    predictions.jsonl + run_config.json).
  * --run: run a fixed batch-1, greedy benchmark with optional warmup and record
    the same statistics. Preparation tests use --predictions or --self-test; no
    final test data is read here.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

DEFAULT_MANIFEST = ROOT / "v4/manifests/v3/dev_300_P0.jsonl"


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def p95(values):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), 95))


def summarize(tokens, latencies, peak_gb=None, preprocess_ms=None):
    total_time = sum(float(x) for x in latencies if x is not None and math.isfinite(x)) / 1000.0
    total_tokens = sum(int(x) for x in tokens if x is not None)
    return {
        "n": len(tokens),
        "mean_output_tokens": float(np.mean(tokens)) if tokens else None,
        "p95_output_tokens": p95(tokens),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else None,
        "p95_latency_ms": p95(latencies),
        "mean_preprocess_ms": float(np.mean(preprocess_ms)) if preprocess_ms else None,
        "peak_memory_gb": peak_gb,
        "tokens_per_second": (total_tokens / total_time) if total_time > 0 else None,
        "total_generation_time_s": total_time,
        "total_output_tokens": total_tokens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--run-config", default=None)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--model", default=str(ROOT / "qwen/Qwen3-VL-2B-Instruct"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    fixed = {
        "batch_size": 1, "do_sample": False, "torch_dtype": "bfloat16",
        "attn_implementation": "sdpa", "max_new_tokens": args.max_new_tokens,
        "warmup": args.warmup, "same_hardware_required": True,
        "same_generation_params_required": True,
    }
    if args.self_test:
        tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        latencies = [100.0 * (i + 1) for i in range(10)]
        result = {"mode": "self_test", "config": fixed, "metrics": summarize(tokens, latencies, peak_gb=4.0, preprocess_ms=[10.0] * 10)}
    elif args.predictions:
        rows = load_jsonl(args.predictions)
        tokens = [r.get("output_tokens") for r in rows if r.get("output_tokens") is not None]
        lat = [r.get("latency_ms") for r in rows if r.get("latency_ms") is not None]
        pre = [r.get("preprocess_ms") for r in rows if r.get("preprocess_ms") is not None]
        peak = None
        cfg_path = Path(args.run_config) if args.run_config else Path(args.predictions).parent / "run_config.json"
        if cfg_path.exists():
            c = json.loads(cfg_path.read_text())
            peak = c.get("peak_memory_allocated_gb")
            if peak is None:
                peak = c.get("peak_memory_gib")
            if c.get("max_new_tokens") is not None:
                fixed["observed_max_new_tokens"] = c.get("max_new_tokens")
            fixed["observed_batch_size"] = 1
            fixed["observed_do_sample"] = c.get("do_sample", False)
        result = {"mode": "existing_predictions", "predictions": args.predictions, "config": fixed, "metrics": summarize(tokens, lat, peak, pre)}
    elif args.run:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from peft import PeftModel
        rows = load_jsonl(args.manifest)
        if args.limit:
            rows = rows[:args.limit]
        proc = AutoProcessor.from_pretrained(args.model)
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": args.device}, attn_implementation="sdpa")
        if args.adapter:
            model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        model.eval()
        def run_one(r):
            prompt = r.get("prompt") or f"{r['question']}\nAnswer the question using the chart."
            content = [{"type": "image", "image": str(ROOT / "data" / r["image"])}, {"type": "text", "text": prompt}]
            msgs = [{"role": "user", "content": content}]
            inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            return int(out[:, inputs.input_ids.shape[-1]:].shape[-1]), dt
        for r in rows[:min(args.warmup, len(rows))]:
            run_one(r)
        torch.cuda.reset_peak_memory_stats()
        tokens, lats = [], []
        for r in rows:
            n, dt = run_one(r)
            tokens.append(n); lats.append(dt)
        peak = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        result = {"mode": "benchmark_run", "manifest": args.manifest, "adapter": args.adapter, "config": fixed, "metrics": summarize(tokens, lats, peak)}
    else:
        raise SystemExit("Use --self-test, --predictions, or --run")
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
