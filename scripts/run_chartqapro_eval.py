#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from anls import anls_score
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
MODEL_DIR = Path("/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct")
SAMPLE = DATA_ROOT / "processed" / "chartqapro_eval" / "sample_300.jsonl"
DEFAULT_OUT = DATA_ROOT / "processed" / "runs" / "QPro_E0"
PROMPT_FACTOID = (
    "You are given a factoid question that you need to answer based on the provided image.\n"
    "Your answer should be a single word, number, or phrase. Do not generate units. "
    "But if numerical units such as million, m, billion, B, or K are required, use the exact notation shown in the chart.\n"
    "If there are multiple answers, put them in brackets using this format ['Answer1', 'Answer2'].\n"
    "Remember to generate the final answer only without any additional text!\n"
    "Question: {question}"
)
PROMPT_HYPOTHETICAL = (
    "You are given a hypothetical question that you need to answer based on the provided image.\n"
    "Your answer should be a single word, number, or phrase. Do not generate units. "
    "But if numerical units such as million, m, billion, B, or K are required, use the exact notation shown in the chart.\n"
    "If there are multiple answers, put them in brackets using this format ['Answer1', 'Answer2'].\n"
    "Remember to generate the final answer only without any additional text!\n"
    "Question: {question}"
)
PROMPT_CONVERSATIONAL = (
    "You are given a multi-turn conversation, and your job is to answer the final question based on the conversation history and the information in the provided image.\n"
    "Your answer should be a single word, number, or phrase. Do not generate units. "
    "But if numerical units such as million, m, billion, B, or K are required, use the exact notation shown in the chart.\n"
    "If there are multiple answers, put them in brackets using this format ['Answer1', 'Answer2'].\n"
    "Remember to generate the final answer only without any additional text!\n"
    "Conversation: {conversation}\nQuestion: {question}"
)
PROMPT_FACT_CHECK = (
    "You are given a fact statement that you need to assess based on the provided image.\n"
    "Your answer should be either true or false (without any additional text).\n"
    "Remember to generate the final answer only without any additional text!\n"
    "Question: {question}"
)
PROMPT_MCQ = (
    "You are given a question along with different possible answers. You need to select the correct answer from them based on the provided image.\n"
    "Your answer should be one of the options letters only: a, b, c or d (just the letter itself without any additional text).\n"
    "Remember to generate the final answer only without any additional text!\n"
    "Question: {question}"
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_for(question_type, questions, answers):
    if question_type == "Conversational":
        history = " ".join(
            f"Q: {q} A: {a}" for q, a in zip(questions[:-1], answers[:-1])
        )
        return PROMPT_CONVERSATIONAL.format(
            conversation=history, question=questions[-1]
        )
    if question_type == "Fact Checking":
        return PROMPT_FACT_CHECK.format(question=questions[0])
    if question_type == "Multi Choice":
        return PROMPT_MCQ.format(question=questions[0])
    if question_type == "Hypothetical":
        return PROMPT_HYPOTHETICAL.format(question=questions[0])
    return PROMPT_FACTOID.format(question=questions[0])


def parse_answer(text, question_type, question):
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if not s:
        return ""
    m = re.search(r"(?:final\s+)?answer\s*[:\-]\s*([^\n]+)", s, flags=re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    else:
        s = s.split("\n")[0].strip()
    s = s.strip().strip("\"'`").rstrip(".").strip()

    if question_type == "Fact Checking":
        low = s.lower()
        if re.search(r"\b(true|yes|correct)\b", low):
            return "True"
        if re.search(r"\b(false|no|incorrect)\b", low):
            return "False"
        return s

    if question_type == "Multi Choice":
        m = re.search(r"\b([A-Da-d])\b", s)
        if m:
            return m.group(1).upper()
        options = re.findall(r"(?im)^\s*([a-d])[\)\.]\s*(.+)$", question)
        low = s.lower()
        for letter, opt in options:
            if opt.strip().lower() in low:
                return letter.upper()
        return s

    return s


def fix_list_format(item):
    if not isinstance(item, str):
        return item
    match = re.match(r"^\[(.*)\]$", item.strip())
    if not match:
        return item
    content = match.group(1)
    corrected = re.sub(r"(?<!['\w])(\w[^,]*?)(?!['\w])", r"'\1'", content)
    try:
        return __import__("ast").literal_eval(f"[{corrected}]")
    except (SyntaxError, ValueError):
        return item


def parse_to_list(text):
    if not isinstance(text, str):
        return None
    try:
        parsed = __import__("ast").literal_eval(text)
    except Exception:
        return None
    if isinstance(parsed, list):
        return [str(x).strip(" '") for x in parsed]
    return None


def to_float(text):
    try:
        return float(text.strip().strip("%"))
    except (ValueError, AttributeError):
        return None


def evaluate_single_answer(target, prediction, max_relative_change=0.05):
    t = target.strip().strip("%").strip()
    p = prediction.strip().strip("%").strip()
    t_f = to_float(t)
    p_f = to_float(p)
    if t_f is not None and p_f is not None:
        if t_f == 0.0:
            return 1.0 if p_f == 0.0 else 0.0
        change = abs(p_f - t_f) / abs(t_f)
        return 1.0 if change <= max_relative_change else 0.0
    return anls_score(prediction=p.lower(), gold_labels=[t.lower()], threshold=0.5)


def relaxed_correctness_chartqapro(target, prediction, max_relative_change=0.05, year_flags=None, always_use_exact_match=False):
    fixed_t = fix_list_format(target)
    t_list = parse_to_list(str(fixed_t)) or [str(target)]
    p_list = parse_to_list(str(prediction)) or [str(prediction)]
    n = len(t_list)
    if year_flags is not None and len(year_flags) < n:
        year_flags = year_flags * n
    scores = []
    for idx in range(max(len(t_list), len(p_list))):
        if idx >= len(t_list) or idx >= len(p_list):
            scores.append(0.0)
            continue
        t_item, p_item = t_list[idx], p_list[idx]
        flag = year_flags[idx] if year_flags is not None and idx < len(year_flags) else "NO"
        flag_cond = str(flag).upper() == "YES"
        if flag_cond or always_use_exact_match:
            scores.append(1.0 if t_item.strip().lower() == p_item.strip().lower() else 0.0)
        else:
            scores.append(evaluate_single_answer(t_item, p_item, max_relative_change))
    return sum(scores) / len(scores) if scores else 0.0


def evaluate_predictions_chartqapro(predictions):
    gts = [str(x["Answer"][-1]).strip(".").strip("\n") for x in predictions]
    preds = [str(x["prediction"]).strip(".").strip("\n") for x in predictions]
    splits = [x["Question Type"] for x in predictions]
    year_flags = [x["Year"] for x in predictions]
    per_split = {}
    all_scores = []
    for gt, pred, split, yf in zip(gts, preds, splits, year_flags):
        if split == "Conversational":
            yf = yf[-1:]
        if split not in per_split:
            per_split[split] = []
        always = split in ["Fact Checking", "Multi Choice"]
        score = relaxed_correctness_chartqapro(gt, pred, year_flags=yf, always_use_exact_match=always)
        per_split[split].append(score)
        all_scores.append(score)
    out = {k: sum(v) / len(v) for k, v in per_split.items()}
    out["Overall"] = sum(all_scores) / len(all_scores) if all_scores else 0.0
    return out, per_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(SAMPLE))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--model", default=str(MODEL_DIR))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-pixels", type=int, default=16777216)
    ap.add_argument("--min-pixels", type=int, default=65536)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(args.sample) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size = {
        "longest_edge": args.max_pixels,
        "shortest_edge": args.min_pixels,
    }
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": args.device}
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    image_token_id = model.config.image_token_id

    torch.cuda.reset_peak_memory_stats()
    started = datetime.now().isoformat(timespec="seconds")
    results = []
    official = []
    for i, r in enumerate(rows, 1):
        image_path = DATA_ROOT / r["image"]
        questions = r["questions"]
        answers = r["answers"]
        q_final = questions[-1]
        prompt = prompt_for(r["question_type"], questions, answers)
        base = {
            "id": r["id"],
            "chart_id": r["chart_id"],
            "image": r["image"],
            "question": q_final,
            "questions": questions,
            "answers": answers,
            "question_type": r["question_type"],
            "year": r["year"],
        }
        try:
            t0 = time.perf_counter()
            content = [{"type": "image", "image": str(image_path)}]
            if r.get("paragraph"):
                content.append({"type": "text", "text": r["paragraph"]})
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
                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            new_tokens = output[:, inputs.input_ids.shape[-1] :]
            raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
            pred = parse_answer(raw, r["question_type"], q_final)
            base.update(
                {
                    "raw_output": raw,
                    "prediction": pred,
                    "image_tokens": int((inputs.input_ids == image_token_id).sum()),
                    "input_tokens": int(inputs.input_ids.shape[-1]),
                    "output_tokens": int(new_tokens.shape[-1]),
                    "preprocess_ms": round((t1 - t0) * 1000, 2),
                    "latency_ms": round((t2 - t1) * 1000, 2),
                    "error": None,
                }
            )
            official.append(
                {
                    "Answer": r["answers"],
                    "Question Type": r["question_type"],
                    "Year": r["year"],
                    "prediction": pred,
                }
            )
        except Exception as e:
            base.update(
                {
                    "raw_output": None,
                    "prediction": "",
                    "image_tokens": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "preprocess_ms": None,
                    "latency_ms": None,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
        results.append(base)
        if i % 25 == 0 or i == len(rows):
            print(f"{i}/{len(rows)}")

    metrics, per_split = evaluate_predictions_chartqapro(official) if official else ({}, {})
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9
    finished = datetime.now().isoformat(timespec="seconds")

    pred_path = out_dir / "predictions.jsonl"
    with open(pred_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    official_path = out_dir / "predictions_official.json"
    official_path.write_text(json.dumps(official, ensure_ascii=False, indent=2))

    ok = [r for r in results if not r["error"]]
    lat = [r["latency_ms"] for r in ok]
    summary = {
        "overall": metrics.get("Overall"),
        "by_question_type": {k: v for k, v in metrics.items() if k != "Overall"},
        "n": len(results),
        "errors": len(results) - len(ok),
        "latency_ms_mean": sum(lat) / len(lat) if lat else None,
        "latency_ms_p95": sorted(lat)[int(0.95 * (len(lat) - 1))] if lat else None,
        "image_tokens_mean": sum(r["image_tokens"] for r in ok) / len(ok) if ok else None,
        "input_tokens_mean": sum(r["input_tokens"] for r in ok) / len(ok) if ok else None,
        "output_tokens_mean": sum(r["output_tokens"] for r in ok) / len(ok) if ok else None,
        "max_input_tokens": max((r["input_tokens"] for r in ok), default=None),
        "peak_memory_allocated_gb": round(peak_alloc, 3),
        "peak_memory_reserved_gb": round(peak_reserved, 3),
        "started_at": started,
        "finished_at": finished,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    config = {
        "sample": args.sample,
        "sample_sha256": sha256_file(Path(args.sample)),
        "model": args.model,
        "adapter": args.adapter,
        "adapter_sha256": (
            sha256_file(Path(args.adapter) / "adapter_model.safetensors")
            if args.adapter and (Path(args.adapter) / "adapter_model.safetensors").exists()
            else None
        ),
        "max_pixels": args.max_pixels,
        "min_pixels": args.min_pixels,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "prompts": {
            "factoid": PROMPT_FACTOID,
            "hypothetical": PROMPT_HYPOTHETICAL,
            "conversational": PROMPT_CONVERSATIONAL,
            "fact_check": PROMPT_FACT_CHECK,
            "mcq": PROMPT_MCQ,
        },
        "include_paragraph": True,
        "gpu_name": torch.cuda.get_device_name(0),
    }
    config_path = out_dir / "run_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    checksum_path = out_dir / "checksums.sha256"
    checksum_path.write_text(
        "\n".join(
            f"{sha256_file(p)}  {p.name}"
            for p in [pred_path, official_path, metrics_path, config_path]
        )
        + "\n"
    )
    print(json.dumps({"out_dir": str(out_dir), "metrics": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
