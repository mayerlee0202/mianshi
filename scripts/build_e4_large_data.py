#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "sft_e4_large"
MODEL_DIR = Path("/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct")
SEED = 20261209
HUMAN_ALLOC = {"bar": 4735, "line": 1465, "pie": 1000}
AUG_ALLOC = {"bar": 4056, "line": 600, "pie": 144}
CHART_TYPES = ["bar", "line", "pie"]
PROMPT_TEMPLATE = (
    "Answer the question using a single word or phrase based on the chart.\n\n"
    "Question: {question}\nAnswer:"
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_rng(tag):
    digest = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def estimate_image_tokens(w, h, patch=16, merge=2, min_pixels=65536, max_pixels=16777216):
    factor = patch * merge
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h_bar * w_bar) / max_pixels)
        h_bar = max(factor, math.floor(h_bar / beta / factor) * factor)
        w_bar = max(factor, math.floor(w_bar / beta / factor) * factor)
    if h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h_bar * w_bar))
        h_bar = max(factor, math.ceil(h_bar * beta / factor) * factor)
        w_bar = max(factor, math.ceil(w_bar * beta / factor) * factor)
    return (h_bar // factor) * (w_bar // factor)


def ensure_writable(path):
    if path.exists():
        os.chmod(path, 0o644)


def main():
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-index", default=str(CLEAN_INDEX))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    SEED = args.seed
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = Path(args.clean_index)

    rows = [json.loads(line) for line in open(clean_path) if line.strip()]
    eval_shas = {
        r["image_sha256"]
        for r in rows
        if r.get("dataset") == "chartqa"
        and r.get("split") in ("val", "test")
        and r.get("image_sha256")
    }
    train = [
        r
        for r in rows
        if r.get("dataset") == "chartqa"
        and r.get("split") == "train"
        and r.get("usable")
        and r.get("image_sha256")
        and r["image_sha256"] not in eval_shas
    ]

    def pick(source, chart_type, need):
        pool = sorted(
            [
                r
                for r in train
                if r["source"] == source and r["chart_type"] == chart_type
            ],
            key=lambda r: r["record_id"],
        )
        if len(pool) < need:
            raise SystemExit(f"insufficient pool {source}:{chart_type}: {len(pool)} < {need}")
        rng = make_rng(f"large:{source}:{chart_type}")
        idxs = rng.sample(range(len(pool)), need)
        return [pool[i] for i in idxs]

    selected = []
    for ct in CHART_TYPES:
        selected.extend(pick("human", ct, HUMAN_ALLOC[ct]))
    for ct in CHART_TYPES:
        selected.extend(pick("augmented", ct, AUG_ALLOC[ct]))
    selected.sort(
        key=lambda r: (
            ["human", "augmented"].index(r["source"]),
            CHART_TYPES.index(r["chart_type"]),
            r["record_id"],
        )
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    questions = [r["question"] for r in selected]
    answers = [str(r["answer"]) for r in selected]
    q_lens = []
    a_lens = []
    for i in range(0, len(questions), 2048):
        enc = tokenizer(questions[i : i + 2048], add_special_tokens=False)
        q_lens.extend(len(x) for x in enc["input_ids"])
    for i in range(0, len(answers), 2048):
        enc = tokenizer(answers[i : i + 2048], add_special_tokens=False)
        a_lens.extend(len(x) for x in enc["input_ids"])

    train_path = out_dir / "e4_large_train.jsonl"
    meta_path = out_dir / "e4_large_train_meta.jsonl"
    config_path = out_dir / "build_config.json"
    validation_path = out_dir / "validation.json"
    checksum_path = out_dir / "checksums.sha256"
    for p in [train_path, meta_path, config_path, validation_path, checksum_path]:
        ensure_writable(p)

    counters = Counter()
    failures = []
    with open(train_path, "w") as f_train, open(meta_path, "w") as f_meta:
        for r, ql, al in zip(selected, q_lens, a_lens):
            image_abs = DATA_ROOT / r["image"]
            key = "h" if r["source"] == "human" else "a"
            counters[key] += 1
            sid = f"e4l_{key}_{counters[key]:05d}"
            try:
                with Image.open(image_abs) as im:
                    im.verify()
                with Image.open(image_abs) as im:
                    im.load()
                    w, h = im.size
                image_tokens = estimate_image_tokens(w, h)
            except Exception as e:
                failures.append({"record_id": r["record_id"], "error": f"{type(e).__name__}: {e}"})
                continue
            prompt = PROMPT_TEMPLATE.format(question=r["question"])
            train_item = {
                "messages": [
                    {"role": "user", "content": f"<image>{prompt}"},
                    {"role": "assistant", "content": str(r["answer"])},
                ],
                "images": [str(image_abs)],
            }
            meta = {
                "id": sid,
                "record_id": r["record_id"],
                "chart_id": r["chart_id"],
                "source": r["source"],
                "chart_type": r["chart_type"],
                "question": r["question"],
                "answer": r["answer"],
                "image": r["image"],
                "image_sha256": r["image_sha256"],
                "image_tokens_est": image_tokens,
                "question_tokens": ql,
                "answer_tokens": al,
                "input_tokens_est": image_tokens + ql + 32,
            }
            f_train.write(json.dumps(train_item, ensure_ascii=False) + "\n")
            f_meta.write(json.dumps(meta, ensure_ascii=False) + "\n")

    metas = [json.loads(line) for line in open(meta_path)]
    counts_by = Counter((m["source"], m["chart_type"]) for m in metas)
    unique_shas = len({m["image_sha256"] for m in metas})
    eval_overlap = len({m["image_sha256"] for m in metas} & eval_shas)
    qpi = Counter(m["image_sha256"] for m in metas)
    max_input = max((m["input_tokens_est"] for m in metas), default=0)
    max_answer = max((m["answer_tokens"] for m in metas), default=0)
    validation = {
        "records": len(metas),
        "expected_records": sum(HUMAN_ALLOC.values()) + sum(AUG_ALLOC.values()),
        "by_source_type": {
            f"{s}|{t}": counts_by.get((s, t), 0)
            for s in ["human", "augmented"]
            for t in CHART_TYPES
        },
        "unique_image_sha": unique_shas,
        "questions_per_image": {
            "max": max(qpi.values()) if qpi else 0,
            "mean": round(len(metas) / len(qpi), 3) if qpi else 0,
            "images_with_ge2_questions": sum(1 for v in qpi.values() if v >= 2),
        },
        "eval_image_overlap": eval_overlap,
        "max_input_tokens_est": max_input,
        "max_answer_tokens": max_answer,
        "image_read_failures": failures,
        "prompt_has_image_token": all(line.count("<image>") == 1 for line in open(train_path)),
        "checks": {
            "record_count_ok": len(metas) == sum(HUMAN_ALLOC.values()) + sum(AUG_ALLOC.values()),
            "allocation_ok": all(
                counts_by.get(("human", t), 0) == HUMAN_ALLOC[t] for t in CHART_TYPES
            )
            and all(counts_by.get(("augmented", t), 0) == AUG_ALLOC[t] for t in CHART_TYPES),
            "no_eval_leakage": eval_overlap == 0,
            "max_input_within_4096": max_input <= 4096,
            "max_answer_within_128": max_answer <= 128,
            "no_image_failures": len(failures) == 0,
        },
    }
    validation["passed"] = all(validation["checks"].values())

    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_e4_large_data.py",
        "seed": SEED,
        "clean_index": str(clean_path.relative_to(DATA_ROOT)),
        "clean_index_sha256": sha256_file(clean_path),
        "data_root": str(DATA_ROOT),
        "human_allocation": HUMAN_ALLOC,
        "augmented_allocation": AUG_ALLOC,
        "source_mix": "human 7200 / augmented 4800",
        "sampling_rule": [
            "sample question records, not one question per image",
            "multiple questions per chart image are allowed during training",
            "exclude any image SHA that appears in val or test",
            "same prompt template as E0 inference",
        ],
        "prompt_template": PROMPT_TEMPLATE,
        "train_file": "e4_large_train.jsonl",
        "meta_file": "e4_large_train_meta.jsonl",
        "train_sha256": sha256_file(train_path),
        "meta_sha256": sha256_file(meta_path),
        "validation_passed": validation["passed"],
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2))
    checksum_lines = [
        f"{sha256_file(p)}  {p.name}"
        for p in [train_path, meta_path, config_path, validation_path]
    ]
    checksum_path.write_text("\n".join(checksum_lines) + "\n")
    for p in [train_path, meta_path, config_path, validation_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps({"out_dir": str(out_dir), "validation": validation, "config": config}, ensure_ascii=False))


if __name__ == "__main__":
    main()
