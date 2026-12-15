#!/usr/bin/env python3
import argparse
import collections
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import PeftModel

ROOT = Path("/mnt/hdd/lhy/mianshi")
HFULL = ROOT / "v4/data/h_full_300.jsonl"
MANIFEST = ROOT / "v4/manifests/v3/h_full_P2.jsonl"
OUT = ROOT / "v5/reports/d4_2"
MODELS = {
    "E7": ROOT / "v4/runs/full_E7_s42/checkpoint-150",
    "Mix432": ROOT / "v5/runs/full_mix_s42/checkpoint-432",
    "E8432": ROOT / "v5/runs/full_e8_s42/checkpoint-432",
}
EVID_RE = re.compile(r"<evidence>(.*?)</evidence>", flags=re.S)


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def gold_target(g):
    ev = "; ".join(f"{e['id']}={e['category']}|{e['series']}|{e['value']}|{e['unit']}" for e in g["evidence"])
    return f"<evidence>{ev}</evidence><expression>{g['expression']}</expression><answer>{g['answer']}</answer>"


def categories(target):
    n = len(target)
    c = ["other"] * n
    for m in re.finditer(r"<evidence>(.*?)</evidence>", target, flags=re.S):
        for p in range(m.start(), m.end()):
            c[p] = "evidence_tag"
        pos = m.start(1)
        end = m.start(1) + len(m.group(1))
        while pos < end:
            sem = target.find(";", pos, end)
            stop = end if sem < 0 else sem + 1
            eq = target.find("=", pos, stop)
            for p in range(pos, stop):
                c[p] = "separator"
            if eq >= 0:
                vs = pos
                while vs < eq and target[vs].isspace():
                    vs += 1
                for p in range(vs, eq):
                    c[p] = "variable"
                c[eq] = "separator"
                p = eq + 1
                fields = []
                while p < stop and target[p] != ";":
                    bar = target.find("|", p, stop)
                    e = stop if bar < 0 else bar
                    fields.append((p, e))
                    if bar < 0:
                        break
                    c[bar] = "separator"
                    p = bar + 1
                for name, (a, b) in zip(["category", "series", "value", "unit"], fields[:4]):
                    for k in range(a, b):
                        c[k] = name
            if sem >= 0:
                c[sem] = "separator"
            pos = stop
    for m in re.finditer(r"<expression>(.*?)</expression>", target, flags=re.S):
        for p in range(m.start(), m.end()):
            c[p] = "expression_tag"
        for p in range(m.start(1), m.start(1) + len(m.group(1))):
            c[p] = "expression_content"
    for m in re.finditer(r"<answer>(.*?)</answer>", target, flags=re.S):
        for p in range(m.start(), m.end()):
            c[p] = "answer_tag"
        for p in range(m.start(1), m.start(1) + len(m.group(1))):
            c[p] = "answer_content"
    return c


def token_categories(target, tokenizer):
    enc = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    cls = categories(target)
    cats = []
    for (a, b) in offs:
        if b > a:
            k = b - 1
            while k >= a and target[k].isspace():
                k -= 1
            if k >= a:
                cats.append(cls[k])
            else:
                fallback = cls[a]
                cats.append(fallback if fallback not in ("other", "whitespace") else "whitespace")
        else:
            cats.append("other")
    return ids, cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {r["id"]: r for r in load_jsonl(MANIFEST)}
    hfull = load_jsonl(HFULL)
    processor = AutoProcessor.from_pretrained(str(ROOT / "qwen/Qwen3-VL-2B-Instruct"))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), dtype=torch.bfloat16,
        device_map={"": args.device}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(MODELS[args.model]), is_trainable=False)
    model.eval()
    tokenizer = processor.tokenizer
    agg = collections.defaultdict(lambda: {"token_count": 0, "ce_sum": 0.0})
    total_samples = 0
    started = time.time()
    for g in hfull:
        r = manifest[g["id"]]
        target = gold_target(g)
        user_msg = {"role": "user", "content": [
            {"type": "image", "image": str(ROOT / "data" / r["image"])},
            {"type": "text", "text": r["prompt"]},
        ]}
        full_msgs = [user_msg, {"role": "assistant", "content": [{"type": "text", "text": target}]}]
        full = processor.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
        prompt = processor.apply_chat_template([user_msg], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        plen = prompt["input_ids"].shape[1]
        if not torch.equal(full["input_ids"][:, :plen], prompt["input_ids"]):
            raise RuntimeError("prompt prefix mismatch")
        inputs = {k: v.to(args.device) for k, v in full.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits[0]
        tids = full["input_ids"][0, plen:]
        logits_used = logits[plen - 1: full["input_ids"].shape[1] - 1].float()
        ce = F.cross_entropy(logits_used, tids.to(logits_used.device), reduction="none").detach().cpu().tolist()
        _, cats = token_categories(target, tokenizer)
        cats = cats + ["answer_end"] * (len(tids) - len(cats))
        for cat, val in zip(cats, ce):
            agg[cat]["token_count"] += 1
            agg[cat]["ce_sum"] += float(val)
        total_samples += 1
        if total_samples % 50 == 0:
            print(f"{args.model} {total_samples}/{len(hfull)}", flush=True)
    fields = {}
    for cat, d in sorted(agg.items()):
        fields[cat] = {"token_count": d["token_count"], "ce_sum": d["ce_sum"], "mean_ce": d["ce_sum"] / d["token_count"] if d["token_count"] else None}
    result = {
        "model": args.model, "adapter": str(MODELS[args.model].relative_to(ROOT)),
        "dataset": str(HFULL.relative_to(ROOT)), "manifest": str(MANIFEST.relative_to(ROOT)),
        "n_samples": total_samples, "runtime_s": time.time() - started, "fields": fields,
        "target_token_count": sum(v["token_count"] for v in fields.values()),
        "target_ce_sum": sum(v["ce_sum"] for v in fields.values()),
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"model": args.model, "n": total_samples, "runtime_s": result["runtime_s"], "fields": fields}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
