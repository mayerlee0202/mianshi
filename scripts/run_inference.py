#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
from scoring import answer_correct as answer_value_correct
from scoring import strict_joint as strict_joint_correct
from scoring import unit_aware_correct
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
MODEL_DIR = Path("/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct")
DEFAULT_MANIFEST = DATA_ROOT / "processed" / "dev_300" / "dev_300.jsonl"
DEFAULT_OUT = DATA_ROOT / "processed" / "runs" / "E0"
PROMPT_TEMPLATE = (
    "Answer the question using a single word or phrase based on the chart.\n\n"
    "Question: {question}\nAnswer:"
)
PROMPT_TEMPLATE_TABLE = (
    "The chart image and its underlying data table are provided. "
    "Answer the question using a single word or phrase based only on the provided information.\n\n"
    "Data table:\n{table}\n\nQuestion: {question}\nAnswer:"
)
PROMPT_TEMPLATE_TABLE_ONLY = (
    "The underlying data table of a chart is provided. "
    "Answer the question using a single word or phrase based only on the table.\n\n"
    "Data table:\n{table}\n\nQuestion: {question}\nAnswer:"
)
PROMPT_TEMPLATE_CROP = (
    "The first image is the full chart. The second image is a zoomed local crop "
    "around the chart region relevant to the question, located at {position} "
    "of the full chart. Answer the question using a single word or phrase "
    "based on both images.\n\nQuestion: {question}\nAnswer:"
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(s):
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def to_float(s):
    if s is None:
        return None
    x = str(s).strip()
    if not x:
        return None
    pct = x.endswith("%")
    if pct:
        x = x[:-1].strip()
    x = x.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("¥", "")
    x = x.lstrip("~≈")
    try:
        v = float(x)
    except ValueError:
        return None
    return v / 100.0 if pct else v


def relaxed_correct(gold, pred, max_relative_change=0.05):
    g = to_float(gold)
    p = to_float(pred)
    if g is not None and p is not None:
        if g == 0:
            return abs(p) <= 1e-6
        return abs(p - g) / abs(g) <= max_relative_change
    return norm_text(gold) == norm_text(pred)


def table_path_for(image_rel, data_root=DATA_ROOT):
    p = data_root / image_rel
    return p.parent.parent / "tables" / (p.stem + ".csv")


def parse_answer(text):
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if not s:
        return ""
    m = re.search(r"(?:final\s+)?answer\s*[:\-]\s*([^\n]+)", s, flags=re.IGNORECASE)
    if m:
        s = m.group(1)
    else:
        s = s.split("\n")[0]
    s = s.strip().strip("\"'`")
    s = s.rstrip(".").strip()
    return s


def parse_final_numeric(text):
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if not s:
        return ""
    patterns = [
        r"final\s+answer\s*(?:is|:)\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"the\s+answer\s+is\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"answer\s*(?:is|:)\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    ]
    found = []
    for pat in patterns:
        found.extend(re.findall(pat, s, flags=re.IGNORECASE))
    if found:
        return found[-1].replace(",", "")
    lines = [x.strip() for x in s.split("\n") if x.strip()]
    if lines:
        last = lines[-1]
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", last)
        if nums:
            return nums[-1].replace(",", "")
        return last.strip("\"'`").rstrip(".").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", s)
    return nums[-1].replace(",", "") if nums else s




def _extract_tag(text, tag):
    if not isinstance(text, str):
        return None, False, False
    opens = [m.start() for m in re.finditer(f"<{tag}>", text, flags=re.IGNORECASE)]
    closes = list(re.finditer(f"</{tag}>", text, flags=re.IGNORECASE))
    if not opens:
        return None, False, False
    if not closes:
        return None, True, False
    pairs = []
    for o in opens:
        c = next((x for x in closes if x.start() > o), None)
        if c is not None:
            pairs.append((o, c))
    if not pairs:
        return None, True, False
    o, c = pairs[-1]
    if opens[-1] > closes[-1].end():
        return None, True, False
    return text[o + len(tag) + 2 : c.start()].strip(), True, True


def parse_strict_output(text, require_answer_tag=False, require_evidence=False, require_expression=False,
                        output_tokens=None, max_new_tokens=None, ended_with_eos=None):
    answer, answer_present, answer_complete = _extract_tag(text, "answer")
    evidence, evidence_present, evidence_complete = _extract_tag(text, "evidence")
    expression, expression_present, expression_complete = _extract_tag(text, "expression")
    truncated = False
    if output_tokens is not None and max_new_tokens:
        truncated = output_tokens >= max_new_tokens and not ended_with_eos
    out = {
        "strict_parsed_answer": "",
        "strict_exact_match": False,
        "strict_relaxed_correct": False,
        "answer_tag_present": bool(answer_present),
        "answer_tag_complete": bool(answer_complete),
        "evidence_present": bool(evidence_present),
        "evidence_complete": bool(evidence_complete),
        "expression_present": bool(expression_present),
        "expression_complete": bool(expression_complete),
        "format_compliant": None,
        "truncated": bool(truncated),
        "parse_failure_reason": None,
        "evidence_text": evidence or "",
        "expression_text": expression or "",
    }
    if require_answer_tag:
        out["format_compliant"] = bool(
            answer_complete
            and (not require_evidence or evidence_complete)
            and (not require_expression or expression_complete)
        )
        if not answer_present:
            out["parse_failure_reason"] = "missing_answer_tag"
        elif not answer_complete:
            out["parse_failure_reason"] = "incomplete_answer_tag"
        else:
            out["strict_parsed_answer"] = answer or ""
            if require_evidence and not evidence_complete:
                out["parse_failure_reason"] = "missing_or_incomplete_evidence_tag"
            elif require_expression and not expression_complete:
                out["parse_failure_reason"] = "missing_or_incomplete_expression_tag"
        if truncated and not out["strict_parsed_answer"]:
            out["parse_failure_reason"] = out["parse_failure_reason"] or "truncated_without_complete_answer_tag"
    else:
        if truncated:
            out["parse_failure_reason"] = "truncated_without_answer_tag"
        else:
            parsed = parse_answer(text)
            out["strict_parsed_answer"] = parsed
    return out


def percentile(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def bootstrap_ci(records, n=1000, seed=20261209):
    groups = defaultdict(list)
    for r in records:
        if r.get("error"):
            continue
        groups[r["chart_id"]].append(1.0 if r["relaxed_correct"] else 0.0)
    keys = list(groups)
    if not keys:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        vals = [v for k in sample for v in groups[k]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return {"low": means[int(0.025 * n)], "high": means[int(0.975 * n) - 1]}


def summarize(records):
    ok = [r for r in records if not r.get("error")]

    def one(rs):
        if not rs:
            return {"n": 0}
        n = len(rs)
        format_vals = [r["format_compliant"] for r in rs if r.get("format_compliant") is not None]
        return {
            "n": n,
            "relaxed_accuracy": sum(r["relaxed_correct"] for r in rs) / n,
            "exact_match": sum(r["exact_match"] for r in rs) / n,
            "strict_relaxed_accuracy": sum(r.get("strict_relaxed_correct", False) for r in rs) / n,
            "strict_exact_match": sum(r.get("strict_exact_match", False) for r in rs) / n,
            "answer_accuracy": sum(r.get("answer_correct", False) for r in rs) / n,
            "unit_aware_accuracy": sum(r.get("unit_aware_correct", False) for r in rs) / n,
            "strict_joint_accuracy": sum(r.get("strict_joint_correct", False) for r in rs) / n,
            "unit_review_rate": sum(r.get("unit_review", False) for r in rs) / n,
            "format_compliance_rate": (sum(1 for x in format_vals if x) / len(format_vals)) if format_vals else None,
            "evidence_present_rate": (sum(1 for r in rs if r.get("evidence_present")) / n) if n else None,
            "expression_present_rate": (sum(1 for r in rs if r.get("expression_present")) / n) if n else None,
            "truncation_rate": sum(1 for r in rs if r.get("truncated")) / n,
            "strict_parse_failure_rate": sum(1 for r in rs if r.get("parse_failure_reason")) / n,
        }

    out = {"overall": one(ok)}
    out["overall"]["relaxed_ci95"] = bootstrap_ci(records)
    out["by_source"] = {}
    for key in sorted({r["source"] for r in ok}):
        out["by_source"][key] = one([r for r in ok if r["source"] == key])
    out["by_chart_type"] = {}
    for key in sorted({r["chart_type"] for r in ok}):
        out["by_chart_type"][key] = one([r for r in ok if r["chart_type"] == key])
    out["by_source_chart_type"] = {}
    for source in sorted({r["source"] for r in ok}):
        for ct in sorted({r["chart_type"] for r in ok}):
            rs = [r for r in ok if r["source"] == source and r["chart_type"] == ct]
            if rs:
                out["by_source_chart_type"][f"{source}|{ct}"] = one(rs)
    lat = [r["latency_ms"] for r in ok]
    out["runtime"] = {
        "n": len(ok),
        "errors": len(records) - len(ok),
        "latency_ms_mean": sum(lat) / len(lat) if lat else None,
        "latency_ms_p50": percentile(lat, 50),
        "latency_ms_p95": percentile(lat, 95),
        "latency_ms_max": max(lat) if lat else None,
        "preprocess_ms_mean": (
            sum(r["preprocess_ms"] for r in ok) / len(ok) if ok else None
        ),
        "image_tokens_mean": (
            sum(r["image_tokens"] for r in ok) / len(ok) if ok else None
        ),
        "input_tokens_mean": (
            sum(r["input_tokens"] for r in ok) / len(ok) if ok else None
        ),
        "output_tokens_mean": (
            sum(r["output_tokens"] for r in ok) / len(ok) if ok else None
        ),
        "parse_empty": sum(1 for r in ok if not r["parsed_answer"]),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--experiment", default="E0")
    ap.add_argument("--model", default=str(MODEL_DIR))
    ap.add_argument("--max-pixels", type=int, default=16777216)
    ap.add_argument("--min-pixels", type=int, default=65536)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--attn-implementation", default="sdpa")
    ap.add_argument("--evidence", choices=["none", "table"], default="none")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--crop-manifest", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--record-prompt", action="store_true")
    ap.add_argument("--parse-final", action="store_true")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in open(manifest_path) if line.strip()]
    if args.limit:
        records = records[: args.limit]

    crop_map = {}
    if args.crop_manifest:
        for line in open(args.crop_manifest):
            if line.strip():
                cr = json.loads(line)
                crop_map[cr["id"]] = cr

    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size = {
        "longest_edge": args.max_pixels,
        "shortest_edge": args.min_pixels,
    }
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": args.device},
        attn_implementation=args.attn_implementation,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    image_token_id = model.config.image_token_id

    torch.cuda.reset_peak_memory_stats()
    started = datetime.now().isoformat(timespec="seconds")
    results = []
    for i, r in enumerate(records, 1):
        image_path = DATA_ROOT / r["image"]
        question = r["question"]
        table_text = None
        table_error = None
        crop_row = crop_map.get(r["id"]) if crop_map else None
        crop_path = None
        if crop_row and crop_row.get("status") == "cropped" and crop_row.get("crop_path"):
            candidate = DATA_ROOT / crop_row["crop_path"]
            if candidate.exists() and not args.no_image:
                crop_path = candidate
        if args.evidence == "table":
            table_file = table_path_for(r["image"])
            try:
                table_text = table_file.read_text(errors="ignore").strip()
            except Exception as e:
                table_error = f"{type(e).__name__}: {e}"
            if args.no_image:
                prompt = PROMPT_TEMPLATE_TABLE_ONLY.format(
                    table=table_text or "", question=question
                )
            else:
                prompt = PROMPT_TEMPLATE_TABLE.format(
                    table=table_text or "", question=question
                )
        elif crop_path is not None:
            prompt = PROMPT_TEMPLATE_CROP.format(
                position=crop_row.get("position") or "relevant",
                question=question,
            )
        else:
            prompt = PROMPT_TEMPLATE.format(question=question)
        if args.record_prompt:
            prompt = r["prompt"]
            crop_path = None
        base = {
            "id": r["id"],
            "chart_id": r["chart_id"],
            "image": r["image"],
            "question": question,
            "gold": r["answer"],
            "source": r["source"],
            "chart_type": r["chart_type"],
            "experiment": args.experiment,
            "evidence": args.evidence,
            "no_image": args.no_image,
            "table_chars": len(table_text) if table_text else 0,
            "table_error": table_error,
            "has_crop": crop_path is not None,
            "crop_path": crop_row.get("crop_path") if crop_path is not None else None,
            "crop_method": crop_row.get("method") if crop_path is not None else None,
        }
        try:
            t0 = time.perf_counter()
            content = []
            if not args.no_image:
                content.append({"type": "image", "image": str(image_path)})
            if crop_path is not None:
                content.append({"type": "image", "image": str(crop_path)})
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            t1 = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            new_tokens = output[:, inputs.input_ids.shape[-1] :]
            raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
            parsed = parse_final_numeric(raw) if (args.record_prompt and args.parse_final) else parse_answer(raw)
            exact = norm_text(parsed) == norm_text(r["answer"])
            relaxed = relaxed_correct(r["answer"], parsed)
            ended_with_eos = False
            try:
                eos_ids = {model.config.eos_token_id, getattr(model.generation_config, "eos_token_id", None)}
                ended_with_eos = int(new_tokens[0, -1].item()) in {x for x in eos_ids if x is not None}
            except Exception:
                ended_with_eos = None
            strict = parse_strict_output(
                raw,
                require_answer_tag=("<answer>" in prompt),
                require_evidence=("<evidence>" in prompt),
                require_expression=("<expression>" in prompt),
                output_tokens=int(new_tokens.shape[-1]),
                max_new_tokens=args.max_new_tokens,
                ended_with_eos=ended_with_eos,
            )
            strict_parsed = strict["strict_parsed_answer"]
            strict_exact = norm_text(strict_parsed) == norm_text(r["answer"]) if strict_parsed else False
            strict_relaxed = relaxed_correct(r["answer"], strict_parsed) if strict_parsed else False
            answer_text = strict_parsed if strict_parsed else parse_final_numeric(raw)
            answer_ok = answer_value_correct(r["answer"], answer_text)
            unit_ok, unit_note, unit_review = unit_aware_correct(r["answer"], answer_text, question)
            joint_ok = strict_joint_correct(unit_ok, strict["format_compliant"], strict["truncated"])
            base.update(
                {
                    "raw_output": raw,
                    "parsed_answer": parsed,
                    "exact_match": bool(exact),
                    "relaxed_correct": bool(relaxed),
                    "strict_parsed_answer": strict_parsed,
                    "strict_exact_match": bool(strict_exact),
                    "strict_relaxed_correct": bool(strict_relaxed),
                    "answer_text": answer_text,
                    "answer_correct": bool(answer_ok),
                    "unit_aware_correct": bool(unit_ok),
                    "unit_note": unit_note,
                    "unit_review": bool(unit_review),
                    "strict_joint_correct": bool(joint_ok),
                    "answer_tag_present": strict["answer_tag_present"],
                    "answer_tag_complete": strict["answer_tag_complete"],
                    "evidence_present": strict["evidence_present"],
                    "evidence_complete": strict["evidence_complete"],
                    "expression_present": strict["expression_present"],
                    "expression_complete": strict["expression_complete"],
                    "evidence_text": strict["evidence_text"],
                    "expression_text": strict["expression_text"],
                    "format_compliant": strict["format_compliant"],
                    "truncated": strict["truncated"],
                    "parse_failure_reason": strict["parse_failure_reason"],
                    "image_tokens": int((inputs.input_ids == image_token_id).sum()),
                    "input_tokens": int(inputs.input_ids.shape[-1]),
                    "output_tokens": int(new_tokens.shape[-1]),
                    "preprocess_ms": round((t1 - t0) * 1000, 2),
                    "latency_ms": round((t2 - t1) * 1000, 2),
                    "error": None,
                }
            )
        except Exception as e:
            base.update(
                {
                    "raw_output": None,
                    "parsed_answer": "",
                    "exact_match": False,
                    "relaxed_correct": False,
                    "strict_parsed_answer": "",
                    "strict_exact_match": False,
                    "strict_relaxed_correct": False,
                    "answer_text": "",
                    "answer_correct": False,
                    "unit_aware_correct": False,
                    "unit_note": "error",
                    "unit_review": False,
                    "strict_joint_correct": False,
                    "answer_tag_present": False,
                    "answer_tag_complete": False,
                    "evidence_present": False,
                    "evidence_complete": False,
                    "expression_present": False,
                    "expression_complete": False,
                    "evidence_text": "",
                    "expression_text": "",
                    "format_compliant": None,
                    "truncated": None,
                    "parse_failure_reason": "inference_error",
                    "image_tokens": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "preprocess_ms": None,
                    "latency_ms": None,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
        results.append(base)
        if i % 25 == 0 or i == len(records):
            ok = [x for x in results if not x["error"]]
            acc = sum(x["relaxed_correct"] for x in ok) / len(ok) if ok else 0.0
            print(f"{i}/{len(records)} acc={acc:.4f} errors={len(results) - len(ok)}")

    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9
    finished = datetime.now().isoformat(timespec="seconds")

    metrics = summarize(results)
    metrics["experiment"] = args.experiment
    metrics["model"] = args.model
    metrics["started_at"] = started
    metrics["finished_at"] = finished
    metrics["peak_memory_allocated_gb"] = round(peak_alloc, 3)
    metrics["peak_memory_reserved_gb"] = round(peak_reserved, 3)

    pred_path = out_dir / "predictions.jsonl"
    with open(pred_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))

    import transformers
    import qwen_vl_utils

    config = {
        "experiment": args.experiment,
        "model": args.model,
        "model_dtype": "bfloat16",
        "attn_implementation": args.attn_implementation,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "n_samples": len(records),
        "evidence": args.evidence,
        "no_image": args.no_image,
        "record_prompt": args.record_prompt,
        "parse_final": args.parse_final,
        "crop_manifest": args.crop_manifest,
        "crop_manifest_sha256": (
            sha256_file(Path(args.crop_manifest)) if args.crop_manifest else None
        ),
        "adapter": args.adapter,
        "adapter_sha256": (
            sha256_file(Path(args.adapter) / "adapter_model.safetensors")
            if args.adapter and (Path(args.adapter) / "adapter_model.safetensors").exists()
            else None
        ),
        "prompt_template": (
            PROMPT_TEMPLATE_TABLE_ONLY
            if args.evidence == "table" and args.no_image
            else PROMPT_TEMPLATE_TABLE
            if args.evidence == "table"
            else PROMPT_TEMPLATE_CROP
            if args.crop_manifest
            else PROMPT_TEMPLATE
        ),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "image_max_pixels": args.max_pixels,
        "image_min_pixels": args.min_pixels,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "qwen_vl_utils_version": getattr(qwen_vl_utils, "__version__", "unknown"),
        "started_at": started,
        "finished_at": finished,
        "peak_memory_allocated_gb": round(peak_alloc, 3),
        "peak_memory_reserved_gb": round(peak_reserved, 3),
    }
    config_path = out_dir / "run_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    checksum_lines = [
        f"{sha256_file(p)}  {p.name}" for p in [pred_path, metrics_path, config_path]
    ]
    (out_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")

    print(json.dumps({"out_dir": str(out_dir), "metrics": metrics["overall"], "runtime": metrics["runtime"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
