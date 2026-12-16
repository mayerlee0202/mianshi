#!/usr/bin/env python3
"""D6.4 frozen formal inference runner (batch size 1, greedy, resume-safe)."""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = Path("/mnt/hdd/lhy/mianshi")
DATA_ROOT = ROOT / "data"
MODEL_PATH = ROOT / "qwen/Qwen3-VL-2B-Instruct"
D6 = ROOT / "v5/d6"
sys.path.insert(0, str(D6))
from d64_prompts import (  # noqa: E402
    build_chartqa_direct_prompt, build_chartqa_p2_prompt,
    build_qpro_direct_prompt, build_qpro_p2_prompt, qpro_paragraph_extra,
)
from execution_policy import resolve_final_answer  # noqa: E402

DATASETS = {
    "official": {"path": "data/processed/test_eval/test_official.jsonl", "sha256": "188a1ff162a43c60d5bd96b6d2bf38cadec7ba42dfb0a7da70869d101c9d8766", "n": 2500, "kind": "chartqa"},
    "chartqapro_holdout": {"path": "data/processed/chartqapro_holdout/holdout_300.jsonl", "sha256": "be794b9d4bc780d01a914b141a15569a944a20f957ba6950f04f6a819de3b28a", "n": 300, "kind": "chartqapro"},
    "dev_smoke": {"path": "data/processed/dev_300/dev_300.jsonl", "sha256": None, "n": 300, "kind": "chartqa"},
}
MODELS = {
    "E0": {"label": "E0", "adapter": None, "adapter_sha256": None},
    "E7": {"label": "E7-150", "adapter": "v4/runs/full_E7_s42/checkpoint-150", "adapter_sha256": "a19f871a80ac48235c0394f34bb28e0787501d45bb36860ea280e192cad30718"},
    "Mix": {"label": "Mix-432", "adapter": "v5/runs/full_mix_s42/checkpoint-432", "adapter_sha256": "f2829d1e41a19f93146e0746f03202e4daee22821e716fe96b5d15db2476db0f"},
    "E8": {"label": "E8-432", "adapter": "v5/runs/full_e8_s42/checkpoint-432", "adapter_sha256": "828c0ecd101a36aad12daf74d1f902083e3010272274f41fff9250b85d13c50d"},
    "E9": {"label": "E9-432", "adapter": "v5/runs/full_e9_s42/checkpoint-432", "adapter_sha256": "0037e21b2b1e6b1f29b174db78ae8e9340198a6cfc8c08534d9422aada767449"},
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def percentile(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    lo = int(k); hi = min(lo + 1, len(vals) - 1); frac = k - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def build_prompt(record, kind, protocol):
    if kind == "chartqa":
        return build_chartqa_direct_prompt(record) if protocol == "direct" else build_chartqa_p2_prompt(record)
    if kind == "chartqapro":
        return build_qpro_direct_prompt(record) if protocol == "direct" else build_qpro_p2_prompt(record)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--prompt-protocol", required=True, choices=["direct", "p2"])
    ap.add_argument("--model-key", required=True, choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-pixels", type=int, default=16777216)
    ap.add_argument("--min-pixels", type=int, default=65536)
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    source_path = ROOT / spec["path"]
    if spec["sha256"] is not None:
        assert sha256_file(source_path) == spec["sha256"], (source_path, sha256_file(source_path), spec["sha256"])
    recs = load_jsonl(source_path)
    if args.limit is not None:
        recs = recs[: args.limit]
    if args.shard_count > 1:
        assert 0 <= args.shard_index < args.shard_count
        recs = [r for i, r in enumerate(recs) if i % args.shard_count == args.shard_index]
    expected_ids = [r["id"] for r in recs]
    assert len(expected_ids) == len(set(expected_ids))
    if args.dataset != "dev_smoke" and args.shard_count == 1:
        assert len(expected_ids) == spec["n"], len(expected_ids)
    model_spec = MODELS[args.model_key]
    adapter = None
    if model_spec["adapter"]:
        adapter = str(ROOT / model_spec["adapter"])
        assert sha256_file(Path(adapter) / "adapter_model.safetensors") == model_spec["adapter_sha256"]
    tag = f"{args.dataset}_{args.prompt_protocol}_{args.model_key}"
    if args.shard_count > 1:
        tag += f"_shard{args.shard_index}of{args.shard_count}"
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / f"v5/predictions/d64_{tag}"
    cache_dir = Path(args.cache_dir) if args.cache_dir else ROOT / f"v5/runs/d64_cache/{args.dataset}/{args.prompt_protocol}/{args.model_key}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "predictions.jsonl"
    done = {}
    dropped_errors = []
    if cache_path.exists():
        valid_rows = []
        for r in load_jsonl(cache_path):
            rid = r["id"]
            if r.get("error") is not None:
                dropped_errors.append(rid)
                continue
            if rid in done:
                raise RuntimeError(f"duplicate cached ID: {rid}")
            done[rid] = r
            valid_rows.append(r)
        if dropped_errors:
            tmp = cache_path.with_suffix(".jsonl.tmp")
            with open(tmp, "w") as f:
                for r in valid_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(cache_path)
        unknown = set(done) - set(expected_ids)
        if unknown:
            raise RuntimeError(f"cache has unknown IDs: {sorted(unknown)[:5]}")
    started = datetime.now().isoformat(timespec="seconds")

    processor = AutoProcessor.from_pretrained(str(MODEL_PATH))
    processor.image_processor.size = {"longest_edge": args.max_pixels, "shortest_edge": args.min_pixels}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map={"": args.device},
        attn_implementation="sdpa",
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    image_token_id = model.config.image_token_id
    torch.cuda.reset_peak_memory_stats()
    new_count = 0
    if dropped_errors:
        print(f"retrying {len(dropped_errors)} cached error records", flush=True)
    with open(cache_path, "a") as cache_f:
        for idx, rec in enumerate(recs, 1):
            rid = rec["id"]
            if rid in done:
                continue
            try:
                prompt = build_prompt(rec, spec["kind"], args.prompt_protocol)
                image_path = DATA_ROOT / rec["image"]
                t0 = time.perf_counter()
                content = [{"type": "image", "image": str(image_path)}]
                paragraph_extra_sent = False
                if spec["kind"] == "chartqapro":
                    if args.prompt_protocol == "direct":
                        para = qpro_paragraph_extra(rec)
                        if para:
                            content.append({"type": "text", "text": para})
                            paragraph_extra_sent = True
                    # P2 prompt already embeds paragraph/conversation context.
                content.append({"type": "text", "text": prompt})
                messages = [{"role": "user", "content": content}]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt",
                ).to(model.device)
                t1 = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                new_tokens = output[:, inputs.input_ids.shape[-1]:]
                raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
                eos_ids = set()
                for eos_val in [getattr(model.config, "eos_token_id", None), getattr(model.generation_config, "eos_token_id", None)]:
                    if isinstance(eos_val, (list, tuple, set)):
                        eos_ids.update(int(x) for x in eos_val if x is not None)
                    elif eos_val is not None:
                        eos_ids.add(int(eos_val))
                ended = int(new_tokens[0, -1].item()) in eos_ids
                output_tokens = int(new_tokens.shape[-1])
                truncated = bool(output_tokens >= args.max_new_tokens and not ended)
                result = {
                    "id": rid, "dataset": args.dataset, "prompt_protocol": args.prompt_protocol,
                    "model_key": args.model_key, "model_label": model_spec["label"],
                    "raw_output": raw, "prompt": prompt,
                    "output_tokens": output_tokens, "input_tokens": int(inputs.input_ids.shape[-1]),
                    "image_tokens": int((inputs.input_ids == image_token_id).sum()),
                    "preprocess_ms": round((t1 - t0) * 1000, 2),
                    "latency_ms": round((t2 - t1) * 1000, 2),
                    "paragraph_extra_in_content": bool(paragraph_extra_sent),
                    "paragraph_in_prompt": bool(spec["kind"] == "chartqapro" and qpro_paragraph_extra(rec) and qpro_paragraph_extra(rec) in prompt),
                    "ended_with_eos": bool(ended), "truncated": truncated, "error": None,
                }
            except Exception as e:
                result = {
                    "id": rid, "dataset": args.dataset, "prompt_protocol": args.prompt_protocol,
                    "model_key": args.model_key, "model_label": model_spec["label"],
                    "raw_output": None, "prompt": None, "output_tokens": None, "input_tokens": None,
                    "image_tokens": None, "preprocess_ms": None, "latency_ms": None,
                    "ended_with_eos": None, "truncated": None, "error": f"{type(e).__name__}: {e}",
                }
            cache_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            cache_f.flush(); os.fsync(cache_f.fileno())
            done[rid] = result
            new_count += 1
            if idx % 25 == 0 or idx == len(recs):
                errs = sum(1 for x in done.values() if x.get("error"))
                print(f"{args.model_key} {args.dataset} {args.prompt_protocol}: {idx}/{len(recs)} new={new_count} errors={errs}", flush=True)
    # Compile final predictions in source order and validate exact ID completeness.
    pred_path = out_dir / "predictions.jsonl"
    final_rows = [done[r["id"]] for r in recs]
    assert len(done) == len(recs) and len({r["id"] for r in final_rows}) == len(recs)
    with open(pred_path, "w") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = sum(1 for r in final_rows if r.get("error"))
    ok = [r for r in final_rows if not r.get("error")]
    lat = [r["latency_ms"] for r in ok]
    hist = [r["output_tokens"] for r in ok]
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_res = torch.cuda.max_memory_reserved() / 1e9
    runtime = {
        "n": len(final_rows), "new_in_this_run": new_count, "errors": errors,
        "truncated": sum(1 for r in final_rows if r.get("truncated") is True),
        "latency_ms_mean": sum(lat) / len(lat) if lat else None,
        "latency_ms_p50": percentile(lat, 50), "latency_ms_p95": percentile(lat, 95),
        "output_tokens_mean": sum(hist) / len(hist) if hist else None,
        "output_tokens_p50": percentile(hist, 50), "output_tokens_p95": percentile(hist, 95),
        "peak_memory_allocated_gb": round(peak_alloc, 3), "peak_memory_reserved_gb": round(peak_res, 3),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps({"schema": "v5_d64_job_metrics_v1", "experiment": tag, **runtime}, ensure_ascii=False, indent=2) + "\n")
    config = {
        "schema": "v5_d64_run_config_v1", "experiment": tag, "dataset": args.dataset,
        "prompt_protocol": args.prompt_protocol, "model_key": args.model_key, "model_label": model_spec["label"],
        "model_path": str(MODEL_PATH), "adapter": adapter, "adapter_sha256": model_spec["adapter_sha256"],
        "source_path": spec["path"], "source_sha256": spec["sha256"],
        "prompt_builder": "v5/d6/d64_prompts.py", "prompt_builder_sha256": sha256_file(D6 / "d64_prompts.py"),
        "execution_policy_sha256": sha256_file(D6 / "execution_policy.py"),
        "model_dtype": "bfloat16", "do_sample": False, "max_new_tokens": args.max_new_tokens,
        "attn_implementation": "sdpa", "image_max_pixels": args.max_pixels, "image_min_pixels": args.min_pixels,
        "batch_size": 1, "device": args.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "record_prompt": True, "shard_index": args.shard_index, "shard_count": args.shard_count,
        "started_at": started, "finished_at": datetime.now().isoformat(timespec="seconds"),
        "peak_memory_allocated_gb": round(peak_alloc, 3), "peak_memory_reserved_gb": round(peak_res, 3),
    }
    config_path = out_dir / "run_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    checks = "\n".join(f"{sha256_file(p)}  {p.name}" for p in [pred_path, metrics_path, config_path]) + "\n"
    (out_dir / "checksums.sha256").write_text(checks)
    print(json.dumps({"out_dir": str(out_dir), "runtime": runtime}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
