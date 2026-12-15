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
import sys

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/e9/eval"
HFULL = ROOT / "v4/data/h_full_300.jsonl"
MANIFEST = ROOT / "v4/manifests/v3/h_full_P2.jsonl"
sys.path.insert(0, str(ROOT / "v5"))
from field_loss import FIELD_NAMES, classify_evidence_fields, field_from_labels, select_field  # noqa: E402
from segment_loss import segment_from_labels  # noqa: E402

MODELS = {
    "E7": ROOT / "v4/runs/full_E7_s42/checkpoint-150",
    "Mix432": ROOT / "v5/runs/full_mix_s42/checkpoint-432",
    "E8432": ROOT / "v5/runs/full_e8_s42/checkpoint-432",
    "E9216": ROOT / "v5/runs/full_e9_s42/checkpoint-216",
    "E9432": ROOT / "v5/runs/full_e9_s42/checkpoint-432",
}


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def gold_target(g):
    ev = "; ".join(f"{e['id']}={e['category']}|{e['series']}|{e['value']}|{e['unit']}" for e in g["evidence"])
    return f"<evidence>{ev}</evidence><expression>{g['expression']}</expression><answer>{g['answer']}</answer>"


def char_categories(target):
    # Start with E9 Evidence mapping, then classify Expression/Answer separately.
    ev = classify_evidence_fields(target)
    c = list(ev)
    for i, v in enumerate(c):
        if v is None:
            c[i] = "other"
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


def token_category(target, seg, fld, offsets, tidx):
    """Return the field/segment category for one target token position."""
    s, e = offsets[tidx]
    seg_i = int(seg[tidx])
    if seg_i == 0:
        fid = int(fld[tidx])
        if fid >= 0:
            return FIELD_NAMES[fid]
        # A token belonging to the evidence segment but without an evidence
        # char classification should not happen; keep it visible in the audit.
        return "evidence_unmapped"
    if seg_i == 1:
        chars = {char_categories(target)[k] for k in range(s, e)} if False else None
    return None


def classify_token_fields(target, target_ids, seg, fld, offsets):
    c = char_categories(target)
    out = []
    for idx, ((s, e), seg_i) in enumerate(zip(offsets, seg.tolist())):
        if seg_i == 0:
            fid = int(fld[idx])
            out.append(FIELD_NAMES[fid] if fid >= 0 else "evidence_unmapped")
        elif seg_i == 1:
            vals = {c[k] for k in range(s, e) if c[k] == "expression_tag"}
            out.append("expression_tag" if vals else "expression_content")
        elif seg_i == 2:
            vals = {c[k] for k in range(s, e) if c[k] == "answer_tag"}
            out.append("answer_tag" if vals else "answer_content")
        else:
            out.append("other")
    return out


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
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), dtype=torch.bfloat16,
        device_map={"": args.device}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(MODELS[args.model]), is_trainable=False)
    model.eval()
    agg = collections.defaultdict(lambda: {"token_count": 0, "ce_sum": 0.0})
    started = time.time()
    for i, g in enumerate(hfull, 1):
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
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        if tids[:len(target_ids)].tolist() != target_ids:
            raise RuntimeError(f"target token mismatch at {g['id']}")
        labels_t = torch.tensor([target_ids])
        seg = segment_from_labels(labels_t, tokenizer)[0]
        fld = field_from_labels(labels_t, tokenizer)[0]
        enc = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        cats = classify_token_fields(target, target_ids, seg, fld, offsets)
        cats = cats + ["answer_end"] * (len(tids) - len(cats))
        for cat, val in zip(cats, ce):
            agg[cat]["token_count"] += 1
            agg[cat]["ce_sum"] += float(val)
        if i % 50 == 0:
            print(f"{args.model} {i}/{len(hfull)}", flush=True)
    fields = {cat: {"token_count": d["token_count"], "ce_sum": d["ce_sum"], "mean_ce": d["ce_sum"] / d["token_count"] if d["token_count"] else None} for cat, d in sorted(agg.items())}
    out = {"model": args.model, "adapter": str(MODELS[args.model].relative_to(ROOT)), "dataset": str(HFULL.relative_to(ROOT)), "manifest": str(MANIFEST.relative_to(ROOT)), "n_samples": len(hfull), "runtime_s": time.time() - started, "fields": fields, "target_token_count": sum(v["token_count"] for v in fields.values())}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"model": args.model, "n": len(hfull), "fields": fields}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
