#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "sft_e4"
MODEL_DIR = Path("/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct")
SEED = 20261209
PER_SOURCE = 1500
ALLOCATION = {"bar": 1200, "line": 210, "pie": 90}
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
    ap.add_argument("--per-source", type=int, default=PER_SOURCE)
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

    by_source = defaultdict(list)
    for r in train:
        by_source[r["source"]].append(r)

    def build_pools(source_rows):
        d = defaultdict(lambda: defaultdict(list))
        for r in source_rows:
            d[r["chart_type"]][r["image_sha256"]].append(r)
        return d

    human_pools = build_pools(by_source["human"])
    aug_pools = build_pools(by_source["augmented"])
    human_shas = set(human_pools["bar"]) | set(human_pools["line"]) | set(human_pools["pie"])
    aug_shas = set(aug_pools["bar"]) | set(aug_pools["line"]) | set(aug_pools["pie"])
    human_only = human_shas - aug_shas
    aug_only = aug_shas - human_shas
    overlap_pie = set(human_pools["pie"]) & set(aug_pools["pie"])

    alloc = {k: int(v * args.per_source / PER_SOURCE) for k, v in ALLOCATION.items()}
    if sum(alloc.values()) != args.per_source:
        raise SystemExit(f"allocation does not sum to per_source: {alloc}")

    selected = []
    used_shas = set()

    def pick(source, chart_type, pool_shas, need, tag):
        rng = make_rng(tag)
        pool = sorted(pool_shas)
        if len(pool) < need:
            raise SystemExit(f"insufficient pool for {tag}: have {len(pool)} need {need}")
        picked = rng.sample(pool, need)
        source_pools = human_pools if source == "human" else aug_pools
        for sha in picked:
            if sha in used_shas:
                raise SystemExit(f"duplicate image sha across strata: {sha}")
            candidates = sorted(source_pools[chart_type][sha], key=lambda r: r["record_id"])
            r = candidates[rng.randrange(len(candidates))]
            selected.append(r)
            used_shas.add(sha)

    human_only_by_type = {
        ct: {sha for sha in human_pools[ct] if sha in human_only} for ct in CHART_TYPES
    }
    aug_only_by_type = {
        ct: {sha for sha in aug_pools[ct] if sha in aug_only} for ct in CHART_TYPES
    }

    for ct in CHART_TYPES:
        pick("human", ct, human_only_by_type[ct], alloc[ct], f"human:{ct}")
    for ct in ["bar", "line"]:
        pick("augmented", ct, aug_only_by_type[ct], alloc[ct], f"augmented:{ct}")
    pick("augmented", "pie", overlap_pie, alloc["pie"], "augmented:pie")

    selected.sort(
        key=lambda r: (
            ["human", "augmented"].index(r["source"]),
            CHART_TYPES.index(r["chart_type"]),
            r["chart_id"],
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

    train_path = out_dir / "e4_train.jsonl"
    meta_path = out_dir / "e4_train_meta.jsonl"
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
            counter_key = "h" if r["source"] == "human" else "a"
            counters[counter_key] += 1
            sid = f"e4_{counter_key}_{counters[counter_key]:04d}"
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
            content = f"<image>{prompt}"
            train_item = {
                "messages": [
                    {"role": "user", "content": content},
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
    eval_overlap = len(
        {m["image_sha256"] for m in metas} & eval_shas
    )
    max_input = max((m["input_tokens_est"] for m in metas), default=0)
    max_answer = max((m["answer_tokens"] for m in metas), default=0)
    validation = {
        "records": len(metas),
        "expected_records": args.per_source * 2,
        "by_source_type": {f"{s}|{t}": counts_by.get((s, t), 0) for s in ["human", "augmented"] for t in CHART_TYPES},
        "unique_image_sha": unique_shas,
        "eval_image_overlap": eval_overlap,
        "max_input_tokens_est": max_input,
        "max_answer_tokens": max_answer,
        "image_read_failures": failures,
        "prompt_has_image_token": all(
            line.count("<image>") == 1 for line in open(train_path)
        ),
        "checks": {
            "record_count_ok": len(metas) == args.per_source * 2,
            "source_type_allocation_ok": all(
                counts_by.get((s, t), 0) == alloc[t] for s in ["human", "augmented"] for t in CHART_TYPES
            ),
            "unique_images_ok": unique_shas == len(metas),
            "no_eval_leakage": eval_overlap == 0,
            "max_input_within_4096": max_input <= 4096,
            "max_answer_within_128": max_answer <= 128,
            "no_image_failures": len(failures) == 0,
        },
    }
    validation["passed"] = all(validation["checks"].values())

    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_e4_data.py",
        "seed": SEED,
        "clean_index": str(clean_path.relative_to(DATA_ROOT)),
        "clean_index_sha256": sha256_file(clean_path),
        "data_root": str(DATA_ROOT),
        "per_source": args.per_source,
        "allocation_per_source": alloc,
        "source_balance": "human 1500 / augmented 1500",
        "chart_type_balance": "bar/line/pie = 80/14/6 per source, close to ChartQA test distribution",
        "sampling_rule": [
            "human group uses human-only chart images",
            "augmented bar/line use augmented-only chart images",
            "augmented pie uses human/augmented overlap pie charts",
            "one question per unique chart image",
            "image SHA appearing in val/test is excluded from train candidates",
        ],
        "prompt_template": PROMPT_TEMPLATE,
        "train_file": "e4_train.jsonl",
        "meta_file": "e4_train_meta.jsonl",
        "train_sha256": sha256_file(train_path),
        "meta_sha256": sha256_file(meta_path),
        "validation_passed": validation["passed"],
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2))
    checksum_lines = [
        f"{sha256_file(p)}  {p.name}" for p in [train_path, meta_path, config_path, validation_path]
    ]
    checksum_path.write_text("\n".join(checksum_lines) + "\n")
    for p in [train_path, meta_path, config_path, validation_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps({"out_dir": str(out_dir), "validation": validation, "config": config}, ensure_ascii=False))


if __name__ == "__main__":
    main()
