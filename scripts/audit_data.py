#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CHARTQA_ROOT = DATA_ROOT / "ChartQA" / "ChartQA Dataset"
CHARTQAPRO_ROOT = DATA_ROOT / "processed" / "ChartQAPro"
MODEL_DIR = Path("/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct")
OUT_DIR = DATA_ROOT / "processed" / "audit"

SPLITS = ["train", "val", "test"]
SOURCES = ["human", "augmented"]
CHART_TYPE_MAP = {"v_bar": "bar", "h_bar": "bar", "line": "line", "pie": "pie"}
VALID_CHART_TYPES = {"bar", "line", "pie"}
QPRO_TYPES = {"Factoid", "Conversational", "Fact Checking", "Multi Choice", "Hypothetical"}
EMPTY_LABELS = {"", "nan"}
SUSPICIOUS_LABELS = {"none", "null", "n/a", "na"}
MIN_SIDE = 100
ASPECT_MIN = 0.2
ASPECT_MAX = 5.0
MAX_OUTPUT_TOKENS = 128
MAX_SEQ_LEN = 4096
NEAR_DUP_MAX = 5
TEMPLATE_TOKENS = 32

POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm_text(x):
    return re.sub(r"\s+", " ", str(x).strip().lower())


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


def dhash_image(img):
    g = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def inspect_image(path):
    out = {
        "path": str(path),
        "exists": path.exists(),
        "ok": False,
        "error": None,
        "bytes": 0,
        "sha256": None,
        "dhash": None,
        "width": None,
        "height": None,
        "mode": None,
        "aspect": None,
        "pixels": None,
    }
    if not path.exists():
        out["error"] = "missing"
        return out
    try:
        out["bytes"] = path.stat().st_size
        if out["bytes"] == 0:
            out["error"] = "zero_bytes"
            return out
        out["sha256"] = sha256_file(path)
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            out["width"], out["height"] = im.size
            out["mode"] = im.mode
            out["aspect"] = round(im.width / im.height, 4) if im.height else None
            out["pixels"] = im.width * im.height
            out["dhash"] = dhash_image(im)
            out["ok"] = True
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def load_chart_meta(split):
    meta = {}
    ann_dir = CHARTQA_ROOT / split / "annotations"
    if not ann_dir.exists():
        return meta
    for p in ann_dir.glob("*.json"):
        info = {
            "ann_sha": None,
            "ann_ok": False,
            "chart_type": "unknown",
            "ann_error": None,
            "ann_has_content": False,
            "path": str(p),
        }
        try:
            info["ann_sha"] = sha256_file(p)
            a = json.loads(p.read_text())
            info["ann_ok"] = True
            info["chart_type"] = CHART_TYPE_MAP.get(a.get("type"), "unknown")
            info["ann_has_content"] = bool(a.get("models")) or bool(a.get("general_figure_info"))
        except Exception as e:
            info["ann_error"] = f"{type(e).__name__}: {e}"
        meta[p.stem] = info
    return meta


def table_norm_sha(path):
    try:
        t = path.read_text(errors="ignore")
        return hashlib.sha256(norm_text(t).encode()).hexdigest()
    except Exception:
        return None


def load_chartqa_records():
    records = []
    for split in SPLITS:
        for source in SOURCES:
            path = CHARTQA_ROOT / split / f"{split}_{source}.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            for i, item in enumerate(data):
                records.append(
                    {
                        "dataset": "chartqa",
                        "split": split,
                        "source": source,
                        "record_id": f"chartqa_{split}_{source}_{i:05d}",
                        "imgname": str(item.get("imgname", "")),
                        "question": item.get("query"),
                        "answer": item.get("label"),
                        "raw_index": i,
                    }
                )
    return records


def load_chartqapro_records():
    path = CHARTQAPRO_ROOT / "metadata.jsonl"
    records = []
    if not path.exists():
        return records
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            x = json.loads(line)
            records.append(
                {
                    "dataset": "chartqapro",
                    "split": "test",
                    "source": "official",
                    "record_id": f"chartqapro_{i + 1:05d}",
                    "imgname": x.get("image"),
                    "question": x.get("question"),
                    "answers": x.get("answers", []),
                    "question_type": x.get("question_type", "unknown"),
                    "year": x.get("year", []),
                    "paragraph": x.get("paragraph", ""),
                }
            )
    return records


def token_lengths(tokenizer, texts, batch=2048):
    out = []
    for i in range(0, len(texts), batch):
        part = [t if isinstance(t, str) else "" for t in texts[i : i + batch]]
        enc = tokenizer(part, add_special_tokens=False)
        out.extend(len(x) for x in enc["input_ids"])
    return out


def near_pairs(items_a, items_b, same=False):
    res = []
    if not items_a or not items_b:
        return res
    b_vals = np.array([x["dhash"] for x in items_b], dtype=np.uint64)
    start_j = 0
    for i, x in enumerate(items_a):
        if same:
            start_j = i + 1
        if start_j >= len(b_vals):
            break
        xor = b_vals[start_j:] ^ np.uint64(x["dhash"])
        counts = POPCOUNT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        idx = np.where(counts <= NEAR_DUP_MAX)[0]
        for j in idx:
            y = items_b[start_j + int(j)]
            if x["sha256"] and x["sha256"] == y["sha256"]:
                continue
            if (
                x["chart_type"] != "unknown"
                and y["chart_type"] != "unknown"
                and x["chart_type"] != y["chart_type"]
            ):
                continue
            if x["aspect"] and y["aspect"]:
                diff = abs(x["aspect"] - y["aspect"]) / max(x["aspect"], y["aspect"])
                if diff > 0.02:
                    continue
            res.append((x, y, int(counts[int(j)])))
    return res


def image_items(images, split, dataset, chart_types):
    items = []
    for name, info in images.items():
        if not info.get("ok"):
            continue
        stem = Path(name).stem
        items.append(
            {
                "dataset": dataset,
                "split": split,
                "name": name,
                "sha256": info["sha256"],
                "dhash": info["dhash"],
                "aspect": info["aspect"],
                "chart_type": chart_types.get(stem, "unknown"),
            }
        )
    return items


def pct(vals, p):
    if not vals:
        return None
    return float(np.percentile(np.array(vals, dtype=float), p))


def add_issue(defects, row, issue, severity, detail, action):
    entry = {
        "dataset": row.get("dataset"),
        "record_id": row.get("record_id"),
        "split": row.get("split"),
        "source": row.get("source"),
        "chart_id": row.get("chart_id"),
        "issue": issue,
        "severity": severity,
        "detail": detail,
        "action": action,
    }
    defects.append(entry)
    if severity == "ERROR":
        row["exclude_reasons"].append(issue)
    else:
        row["flags"].append(issue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--no-near-dup", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    chartqa_records = load_chartqa_records()
    qpro_records = load_chartqapro_records()
    print(f"records: chartqa={len(chartqa_records)} chartqapro={len(qpro_records)}")

    meta_by_split = {}
    images_by_split = {}
    table_sha = {}
    for split in SPLITS:
        meta_by_split[split] = load_chart_meta(split)
        images_by_split[split] = {}
        png_dir = CHARTQA_ROOT / split / "png"
        if png_dir.exists():
            for p in png_dir.glob("*.png"):
                images_by_split[split][p.name] = inspect_image(p)
        tables_dir = CHARTQA_ROOT / split / "tables"
        if tables_dir.exists():
            for p in tables_dir.glob("*.csv"):
                table_sha[(split, p.stem)] = table_norm_sha(p)
        print(
            f"{split}: images={len(images_by_split[split])} "
            f"annotations={len(meta_by_split[split])} tables={sum(1 for k in table_sha if k[0] == split)}"
        )

    qpro_images = {}
    qpro_img_dir = CHARTQAPRO_ROOT / "images"
    if qpro_img_dir.exists():
        for p in qpro_img_dir.iterdir():
            if p.is_file():
                qpro_images[p.name] = inspect_image(p)
    print(f"chartqapro images={len(qpro_images)}")

    qlens = token_lengths(tokenizer, [r.get("question") for r in chartqa_records])
    alens = token_lengths(tokenizer, [str(r.get("answer")) for r in chartqa_records])

    chart_types_by_split = {}
    for split in SPLITS:
        chart_types_by_split[split] = {
            stem: info["chart_type"] for stem, info in meta_by_split[split].items()
        }

    sha_groups = defaultdict(list)
    for split in SPLITS:
        for name, info in images_by_split[split].items():
            if info.get("ok"):
                sha_groups[info["sha256"]].append((split, name))
    train_shas = {sha for sha, members in sha_groups.items() if any(s == "train" for s, _ in members)}
    val_shas = {sha for sha, members in sha_groups.items() if any(s == "val" for s, _ in members)}
    test_shas = {sha for sha, members in sha_groups.items() if any(s == "test" for s, _ in members)}
    within_split_dup = Counter()
    for sha, members in sha_groups.items():
        per_split = Counter(s for s, _ in members)
        for split, cnt in per_split.items():
            if cnt > 1:
                within_split_dup[(split, sha)] = cnt

    table_groups = defaultdict(list)
    for (split, stem), sha in table_sha.items():
        if sha:
            table_groups[sha].append((split, stem))
    table_train_shas = {
        sha for sha, members in table_groups.items() if any(s == "train" for s, _ in members)
    }

    ann_groups = defaultdict(list)
    for split in SPLITS:
        for stem, info in meta_by_split[split].items():
            if info.get("ann_sha") and info.get("ann_has_content"):
                ann_groups[info["ann_sha"]].append((split, stem))
    ann_train_shas = {
        sha for sha, members in ann_groups.items() if any(s == "train" for s, _ in members)
    }

    rows = []
    defects = []
    seen_questions = {}
    qpro_max_answer_tokens = []
    for i, r in enumerate(qpro_records):
        texts = [str(a) for a in r.get("answers", [])]
        lens = token_lengths(tokenizer, texts) if texts else [0]
        qpro_max_answer_tokens.append(max(lens) if lens else 0)

    idx = 0
    for r, ql, al in zip(chartqa_records, qlens, alens):
        idx += 1
        split = r["split"]
        source = r["source"]
        imgname = r["imgname"]
        stem = Path(imgname).stem
        info = images_by_split[split].get(imgname)
        meta = meta_by_split[split].get(stem, {})
        chart_type = meta.get("chart_type", "unknown")
        question = r.get("question")
        answer = r.get("answer")
        row = {
            "record_id": r["record_id"],
            "dataset": "chartqa",
            "split": split,
            "source": source,
            "chart_id": stem,
            "image": str((Path("ChartQA") / "ChartQA Dataset" / split / "png" / imgname)),
            "question": question if isinstance(question, str) else str(question),
            "answers": [str(answer)],
            "answer": str(answer),
            "chart_type": chart_type,
            "question_type": None,
            "width": None,
            "height": None,
            "aspect": None,
            "image_tokens_est": None,
            "question_tokens": ql,
            "answer_tokens_max": al,
            "input_tokens_est": None,
            "image_sha256": None,
            "image_dhash": None,
            "usable": False,
            "exclude_reasons": [],
            "flags": [],
        }

        if info is None:
            add_issue(defects, row, "missing_image", "ERROR", f"image not found: {imgname}", "exclude")
        elif not info.get("ok"):
            add_issue(defects, row, "image_unreadable", "ERROR", f"{info.get('error')}", "exclude")
        else:
            row["width"] = info["width"]
            row["height"] = info["height"]
            row["aspect"] = info["aspect"]
            row["image_sha256"] = info["sha256"]
            row["image_dhash"] = info["dhash"]
            row["image_tokens_est"] = estimate_image_tokens(info["width"], info["height"])
            if info["width"] < MIN_SIDE or info["height"] < MIN_SIDE:
                add_issue(defects, row, "tiny_image", "WARN", f"{info['width']}x{info['height']}", "keep_flag")
            if info["aspect"] is not None and (info["aspect"] < ASPECT_MIN or info["aspect"] > ASPECT_MAX):
                add_issue(defects, row, "extreme_aspect", "WARN", f"aspect={info['aspect']}", "keep_flag")

        if not isinstance(question, str) or not question.strip():
            add_issue(defects, row, "empty_question", "ERROR", repr(question), "exclude")
        answer_s = "" if answer is None else str(answer)
        norm_answer = norm_text(answer_s)
        if norm_answer in EMPTY_LABELS:
            add_issue(defects, row, "empty_answer", "ERROR", repr(answer), "exclude")
        elif norm_answer in SUSPICIOUS_LABELS:
            add_issue(defects, row, "suspicious_answer", "WARN", repr(answer), "review")
        if al > MAX_OUTPUT_TOKENS:
            add_issue(defects, row, "answer_too_long", "WARN", f"{al}>{MAX_OUTPUT_TOKENS}", "review")

        if not meta.get("ann_ok"):
            add_issue(defects, row, "annotation_missing", "WARN", meta.get("ann_error") or "no annotation", "chart_type_unknown")
        elif chart_type not in VALID_CHART_TYPES:
            add_issue(defects, row, "annotation_invalid_type", "WARN", str(chart_type), "chart_type_unknown")

        qkey = (split, stem, norm_text(question))
        if isinstance(question, str) and question.strip():
            if qkey in seen_questions:
                prev = seen_questions[qkey]
                add_issue(
                    defects,
                    row,
                    "duplicate_question",
                    "ERROR",
                    f"first={prev['record_id']} answer={prev['answer']!r} current={answer_s!r}",
                    "exclude_later_copy",
                )
                if norm_text(prev["answer"]) != norm_answer:
                    add_issue(defects, row, "answer_conflict", "WARN", f"first={prev['record_id']}", "review")
            else:
                seen_questions[qkey] = row

        if row["image_tokens_est"] is not None and ql is not None:
            row["input_tokens_est"] = row["image_tokens_est"] + ql + TEMPLATE_TOKENS
            if row["input_tokens_est"] > MAX_SEQ_LEN:
                add_issue(defects, row, "input_too_long", "WARN", f"{row['input_tokens_est']}>{MAX_SEQ_LEN}", "review")

        if info is not None and info.get("ok"):
            sha = info["sha256"]
            members = sha_groups.get(sha, [])
            splits_in_group = {s for s, _ in members}
            if split in ("val", "test") and sha in train_shas:
                add_issue(defects, row, "cross_split_exact_train", "ERROR", f"sha={sha[:12]}", "exclude_eval_side")
            if split == "val" and sha in test_shas:
                add_issue(defects, row, "val_test_exact_overlap", "ERROR", f"sha={sha[:12]}", "exclude_from_dev")
            if split == "test" and sha in val_shas:
                add_issue(defects, row, "val_test_exact_overlap", "WARN", f"sha={sha[:12]}", "keep_test_flag")
            if len(splits_in_group) > 1:
                add_issue(defects, row, "cross_split_image_duplicate", "WARN", ",".join(sorted(splits_in_group)), "review")
            if within_split_dup.get((split, sha), 0) > 1:
                add_issue(defects, row, "duplicate_image_in_split", "WARN", f"count={within_split_dup[(split, sha)]}", "review")

        tsha = table_sha.get((split, stem))
        if tsha and split in ("val", "test") and tsha in table_train_shas:
            add_issue(defects, row, "table_leak_candidate", "WARN", f"table_sha={tsha[:12]}", "review")
        asha = meta.get("ann_sha")
        if asha and split in ("val", "test") and asha in ann_train_shas:
            add_issue(defects, row, "annotation_leak_candidate", "WARN", f"ann_sha={asha[:12]}", "review")

        row["usable"] = len(row["exclude_reasons"]) == 0
        rows.append(row)

    qpro_train_shas = set()
    qpro_val_shas = set()
    qpro_test_shas = set()
    qpro_sha_members = defaultdict(list)
    for name, info in qpro_images.items():
        if info.get("ok"):
            qpro_sha_members[info["sha256"]].append(name)
            if info["sha256"] in train_shas:
                qpro_train_shas.add(info["sha256"])
            if info["sha256"] in val_shas:
                qpro_val_shas.add(info["sha256"])
            if info["sha256"] in test_shas:
                qpro_test_shas.add(info["sha256"])

    for r, al in zip(qpro_records, qpro_max_answer_tokens):
        image_rel = r["imgname"]
        name = Path(image_rel).name
        info = qpro_images.get(name)
        row = {
            "record_id": r["record_id"],
            "dataset": "chartqapro",
            "split": "test",
            "source": "official",
            "chart_id": Path(image_rel).stem,
            "image": str(Path("processed") / "ChartQAPro" / image_rel),
            "question": r["question"] if isinstance(r["question"], str) else str(r["question"]),
            "answers": [str(a) for a in r.get("answers", [])],
            "answer": " || ".join(str(a) for a in r.get("answers", [])),
            "chart_type": "unknown",
            "question_type": r.get("question_type", "unknown"),
            "width": None,
            "height": None,
            "aspect": None,
            "image_tokens_est": None,
            "question_tokens": None,
            "answer_tokens_max": al,
            "input_tokens_est": None,
            "image_sha256": None,
            "image_dhash": None,
            "usable": False,
            "exclude_reasons": [],
            "flags": [],
        }

        if info is None:
            add_issue(defects, row, "missing_image", "ERROR", f"image not found: {image_rel}", "exclude")
        elif not info.get("ok"):
            add_issue(defects, row, "image_unreadable", "ERROR", f"{info.get('error')}", "exclude")
        else:
            row["width"] = info["width"]
            row["height"] = info["height"]
            row["aspect"] = info["aspect"]
            row["image_sha256"] = info["sha256"]
            row["image_dhash"] = info["dhash"]
            row["image_tokens_est"] = estimate_image_tokens(info["width"], info["height"])
            if info["width"] < MIN_SIDE or info["height"] < MIN_SIDE:
                add_issue(defects, row, "tiny_image", "WARN", f"{info['width']}x{info['height']}", "keep_flag")
            if info["aspect"] is not None and (info["aspect"] < ASPECT_MIN or info["aspect"] > ASPECT_MAX):
                add_issue(defects, row, "extreme_aspect", "WARN", f"aspect={info['aspect']}", "keep_flag")
            sha = info["sha256"]
            if sha in qpro_train_shas:
                add_issue(defects, row, "cross_dataset_train_overlap", "ERROR", f"sha={sha[:12]}", "exclude_external")
            elif sha in qpro_val_shas or sha in qpro_test_shas:
                add_issue(defects, row, "cross_dataset_eval_overlap", "WARN", f"sha={sha[:12]}", "review")
            if len(qpro_sha_members.get(sha, [])) > 1:
                add_issue(defects, row, "duplicate_image_in_split", "WARN", f"count={len(qpro_sha_members[sha])}", "review")

        question = r.get("question")
        if not isinstance(question, str) or not question.strip():
            add_issue(defects, row, "empty_question", "ERROR", repr(question), "exclude")
        answers = r.get("answers", [])
        if not answers or any(not str(a).strip() for a in answers):
            add_issue(defects, row, "empty_answer", "ERROR", repr(answers), "exclude")
        if r.get("question_type") not in QPRO_TYPES:
            add_issue(defects, row, "invalid_question_type", "WARN", str(r.get("question_type")), "review")
        if al > MAX_OUTPUT_TOKENS:
            add_issue(defects, row, "answer_too_long", "WARN", f"{al}>{MAX_OUTPUT_TOKENS}", "review")

        if isinstance(question, str) and question.strip():
            qlen = token_lengths(tokenizer, [question])[0]
            row["question_tokens"] = qlen
            if row["image_tokens_est"] is not None:
                row["input_tokens_est"] = row["image_tokens_est"] + qlen + TEMPLATE_TOKENS
                if row["input_tokens_est"] > MAX_SEQ_LEN:
                    add_issue(defects, row, "input_too_long", "WARN", f"{row['input_tokens_est']}>{MAX_SEQ_LEN}", "review")

        row["usable"] = len(row["exclude_reasons"]) == 0
        rows.append(row)

    dup_rows = []
    near_dup_rows = []

    def add_dup_pair(kind, group, a, b, distance, note):
        target = near_dup_rows if kind == "dhash_near" else dup_rows
        target.append(
            {
                "kind": kind,
                "group": group,
                "dataset_a": a.get("dataset"),
                "split_a": a.get("split"),
                "id_a": a.get("name") or a.get("stem"),
                "dataset_b": b.get("dataset"),
                "split_b": b.get("split"),
                "id_b": b.get("name") or b.get("stem"),
                "distance": distance,
                "cross_split": a.get("split") != b.get("split") or a.get("dataset") != b.get("dataset"),
                "note": note,
            }
        )

    for sha, members in sha_groups.items():
        if len(members) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    sa, na = members[i]
                    sb, nb = members[j]
                    add_dup_pair(
                        "exact_image",
                        sha[:16],
                        {"dataset": "chartqa", "split": sa, "name": na},
                        {"dataset": "chartqa", "split": sb, "name": nb},
                        0,
                        "sha256 identical",
                    )
    for sha, members in qpro_sha_members.items():
        if len(members) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    add_dup_pair(
                        "exact_image",
                        sha[:16],
                        {"dataset": "chartqapro", "split": "test", "name": members[i]},
                        {"dataset": "chartqapro", "split": "test", "name": members[j]},
                        0,
                        "sha256 identical",
                    )
    for sha, members in sha_groups.items():
        qmembers = qpro_sha_members.get(sha, [])
        for qn in qmembers:
            for s, n in members:
                add_dup_pair(
                    "cross_dataset_exact",
                    sha[:16],
                    {"dataset": "chartqa", "split": s, "name": n},
                    {"dataset": "chartqapro", "split": "test", "name": qn},
                    0,
                    "sha256 identical",
                )
    for sha, members in table_groups.items():
        if len(members) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    sa, na = members[i]
                    sb, nb = members[j]
                    add_dup_pair(
                        "table_hash",
                        sha[:16],
                        {"dataset": "chartqa", "split": sa, "stem": na},
                        {"dataset": "chartqa", "split": sb, "stem": nb},
                        0,
                        "normalized table identical",
                    )
    for sha, members in ann_groups.items():
        splits_in_group = {s for s, _ in members}
        if len(members) > 1 and len(splits_in_group) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    sa, na = members[i]
                    sb, nb = members[j]
                    if sa == sb:
                        continue
                    add_dup_pair(
                        "annotation_hash",
                        sha[:16],
                        {"dataset": "chartqa", "split": sa, "stem": na},
                        {"dataset": "chartqa", "split": sb, "stem": nb},
                        0,
                        "annotation identical across splits",
                    )

    near_count = 0
    if not args.no_near_dup:
        items = {}
        for split in SPLITS:
            items[split] = image_items(
                images_by_split[split], split, "chartqa", chart_types_by_split[split]
            )
        all_items = items["train"] + items["val"] + items["test"]
        items["chartqapro"] = image_items(qpro_images, "test", "chartqapro", {})

        comparisons = [
            (items["val"], items["val"], True),
            (items["test"], items["test"], True),
            (items["val"], items["train"], False),
            (items["val"], items["test"], False),
            (items["test"], items["train"], False),
            (items["chartqapro"], items["chartqapro"], True),
            (items["chartqapro"], all_items, False),
        ]
        for a_items, b_items, same in comparisons:
            pairs = near_pairs(a_items, b_items, same=same)
            for x, y, d in pairs:
                add_dup_pair(
                    "dhash_near",
                    f"{x['dataset']}:{x['split']}:{x['name']}|{y['dataset']}:{y['split']}:{y['name']}",
                    x,
                    y,
                    d,
                    "near duplicate candidate",
                )
                near_count += 1
        print(f"near duplicate candidates: {near_count}")

    def summarize(rows, dataset):
        sub = [r for r in rows if r["dataset"] == dataset]
        out = {"records": len(sub), "usable": sum(r["usable"] for r in sub)}
        out["excluded"] = out["records"] - out["usable"]
        out["by_split"] = {}
        for split in sorted({r["split"] for r in sub}):
            ss = [r for r in sub if r["split"] == split]
            out["by_split"][split] = {
                "records": len(ss),
                "usable": sum(r["usable"] for r in ss),
                "excluded": sum(not r["usable"] for r in ss),
                "usable_unique_charts": len({r["chart_id"] for r in ss if r["usable"]}),
                "unique_images": len({r["image"] for r in ss}),
                "unique_image_sha": len({r["image_sha256"] for r in ss if r["image_sha256"]}),
                "usable_unique_image_sha": len(
                    {r["image_sha256"] for r in ss if r["usable"] and r["image_sha256"]}
                ),
            }
        out["by_source"] = {}
        for source in sorted({r["source"] for r in sub}):
            ss = [r for r in sub if r["source"] == source]
            out["by_source"][source] = {
                "records": len(ss),
                "usable": sum(r["usable"] for r in ss),
                "usable_unique_charts": len({r["chart_id"] for r in ss if r["usable"]}),
            }
        out["by_chart_type_usable_unique_charts"] = {}
        for ct in sorted({r["chart_type"] for r in sub}):
            out["by_chart_type_usable_unique_charts"][ct] = len(
                {r["chart_id"] for r in sub if r["usable"] and r["chart_type"] == ct}
            )
        out["by_split_source_type_usable_unique_charts"] = {}
        out["by_split_source_type_usable_unique_images"] = {}
        for split in sorted({r["split"] for r in sub}):
            for source in sorted({r["source"] for r in sub if r["split"] == split}):
                for ct in sorted({r["chart_type"] for r in sub}):
                    key = f"{split}|{source}|{ct}"
                    out["by_split_source_type_usable_unique_charts"][key] = len(
                        {
                            r["chart_id"]
                            for r in sub
                            if r["usable"]
                            and r["split"] == split
                            and r["source"] == source
                            and r["chart_type"] == ct
                        }
                    )
                    out["by_split_source_type_usable_unique_images"][key] = len(
                        {
                            r["image_sha256"]
                            for r in sub
                            if r["usable"]
                            and r["split"] == split
                            and r["source"] == source
                            and r["chart_type"] == ct
                            and r["image_sha256"]
                        }
                    )
        if dataset == "chartqapro":
            out["by_question_type_usable"] = {}
            for qt in sorted({r["question_type"] for r in sub}):
                out["by_question_type_usable"][qt] = sum(
                    1 for r in sub if r["usable"] and r["question_type"] == qt
                )
        return out

    dataset_summaries = {
        "chartqa": summarize(rows, "chartqa"),
        "chartqapro": summarize(rows, "chartqapro"),
    }

    issue_counts = Counter(d["issue"] for d in defects)
    severity_counts = Counter(d["severity"] for d in defects)

    def stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return {"count": 0}
        return {
            "count": len(vals),
            "min": float(min(vals)),
            "median": float(np.median(vals)),
            "p95": pct(vals, 95),
            "max": float(max(vals)),
        }

    widths = [r["width"] for r in rows if r["width"]]
    heights = [r["height"] for r in rows if r["height"]]
    aspects = [r["aspect"] for r in rows if r["aspect"]]
    img_tokens = [r["image_tokens_est"] for r in rows if r["image_tokens_est"]]
    q_tokens = [r["question_tokens"] for r in rows if r["question_tokens"]]
    a_tokens = [r["answer_tokens_max"] for r in rows if r["answer_tokens_max"] is not None]
    in_tokens = [r["input_tokens_est"] for r in rows if r["input_tokens_est"] is not None]

    dup_kind_counts = Counter(d["kind"] for d in dup_rows)
    cross_kinds = {
        kind: {
            "total": sum(1 for d in dup_rows if d["kind"] == kind),
            "cross_split": sum(1 for d in dup_rows if d["kind"] == kind and d["cross_split"]),
        }
        for kind in dup_kind_counts
    }
    near_distance_counts = Counter(int(d["distance"]) for d in near_dup_rows)

    input_paths = [
        CHARTQA_ROOT / "val" / "val_human.json",
        CHARTQA_ROOT / "val" / "val_augmented.json",
        CHARTQA_ROOT / "test" / "test_human.json",
        CHARTQA_ROOT / "test" / "test_augmented.json",
        CHARTQA_ROOT / "train" / "train_human.json",
        CHARTQA_ROOT / "train" / "train_augmented.json",
        DATA_ROOT / "ChartQA" / "ChartQA Dataset.zip",
        DATA_ROOT / "ChartQAPro" / "data" / "test-00000-of-00001.parquet",
        CHARTQAPRO_ROOT / "metadata.jsonl",
    ]
    input_checksums = {}
    for p in input_paths:
        if p.exists():
            input_checksums[str(p.relative_to(DATA_ROOT))] = sha256_file(p)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/audit_data.py",
        "data_root": str(DATA_ROOT),
        "chartqa_root": str(CHARTQA_ROOT),
        "chartqapro_root": str(CHARTQAPRO_ROOT),
        "runtime_seconds": round(time.time() - t0, 1),
        "counts": dataset_summaries,
        "issues": {
            "total": len(defects),
            "by_severity": dict(severity_counts),
            "by_issue": dict(issue_counts),
        },
        "duplicates": {
            "by_kind": cross_kinds,
            "total_rows": len(dup_rows),
            "near_duplicates": {
                "total_rows": len(near_dup_rows),
                "by_distance": dict(sorted(near_distance_counts.items())),
                "cross_split": sum(1 for d in near_dup_rows if d["cross_split"]),
                "note": "dhash candidates are review-only and not used for automatic exclusion",
            },
        },
        "image_stats": {
            "width": stats(widths),
            "height": stats(heights),
            "aspect": stats(aspects),
            "image_tokens_est": stats(img_tokens),
            "tiny_image_records": sum(1 for d in defects if d["issue"] == "tiny_image"),
            "extreme_aspect_records": sum(1 for d in defects if d["issue"] == "extreme_aspect"),
        },
        "token_stats": {
            "question_tokens": stats(q_tokens),
            "answer_tokens_max": stats(a_tokens),
            "input_tokens_est": stats(in_tokens),
            "answer_over_128": sum(1 for d in defects if d["issue"] == "answer_too_long"),
            "input_over_4096": sum(1 for d in defects if d["issue"] == "input_too_long"),
        },
        "chartqa_chart_type_by_split": {
            split: dict(Counter(info["chart_type"] for info in meta_by_split[split].values()))
            for split in SPLITS
        },
        "chartqa_annotation_files": {split: len(meta_by_split[split]) for split in SPLITS},
        "chartqa_images": {split: len(images_by_split[split]) for split in SPLITS},
        "leakage": {
            "train_val_exact_images": len(train_shas & val_shas),
            "train_test_exact_images": len(train_shas & test_shas),
            "val_test_exact_images": len(val_shas & test_shas),
            "chartqapro_overlap_train": len(qpro_train_shas),
            "chartqapro_overlap_val": len(qpro_val_shas),
            "chartqapro_overlap_test": len(qpro_test_shas),
            "table_cross_split_candidates": sum(
                1
                for sha, members in table_groups.items()
                if len({s for s, _ in members}) > 1
            ),
            "annotation_cross_split_candidates": sum(
                1
                for sha, members in ann_groups.items()
                if len({s for s, _ in members}) > 1
            ),
        },
        "input_checksums": input_checksums,
        "near_dup_threshold": NEAR_DUP_MAX,
        "near_dup_enabled": not args.no_near_dup,
        "sample_defects": defects[:200],
        "sample_duplicates": dup_rows[:200],
        "sample_near_duplicates": near_dup_rows[:100],
        "usable_sample_ids": {
            dataset: [r["record_id"] for r in rows if r["dataset"] == dataset and r["usable"]][:20]
            for dataset in ["chartqa", "chartqapro"]
        },
    }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    defects_path = out_dir / "defects.csv"
    defect_fields = [
        "dataset",
        "record_id",
        "split",
        "source",
        "chart_id",
        "issue",
        "severity",
        "detail",
        "action",
    ]
    with open(defects_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=defect_fields)
        w.writeheader()
        for d in defects:
            w.writerow({k: d.get(k) for k in defect_fields})

    dup_path = out_dir / "duplicates.csv"
    dup_fields = [
        "kind",
        "group",
        "dataset_a",
        "split_a",
        "id_a",
        "dataset_b",
        "split_b",
        "id_b",
        "distance",
        "cross_split",
        "note",
    ]
    with open(dup_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dup_fields)
        w.writeheader()
        for d in dup_rows:
            w.writerow({k: d.get(k) for k in dup_fields})

    near_path = out_dir / "near_duplicates.csv"
    with open(near_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dup_fields)
        w.writeheader()
        for d in near_dup_rows:
            w.writerow({k: d.get(k) for k in dup_fields})

    clean_path = out_dir / "clean_index.jsonl"
    index_fields = [
        "record_id",
        "dataset",
        "split",
        "source",
        "chart_id",
        "image",
        "question",
        "answers",
        "answer",
        "chart_type",
        "question_type",
        "width",
        "height",
        "aspect",
        "image_tokens_est",
        "question_tokens",
        "answer_tokens_max",
        "input_tokens_est",
        "image_sha256",
        "image_dhash",
        "usable",
        "exclude_reasons",
        "flags",
    ]
    with open(clean_path, "w") as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k) for k in index_fields}, ensure_ascii=False) + "\n")

    log_lines = []
    log_lines.append("# Data Audit Report")
    log_lines.append("")
    log_lines.append(f"- generated_at: {report['generated_at']}")
    log_lines.append(f"- runtime_seconds: {report['runtime_seconds']}")
    log_lines.append(f"- data_root: {DATA_ROOT}")
    log_lines.append("")
    log_lines.append("## ChartQA")
    for split in SPLITS:
        s = dataset_summaries["chartqa"]["by_split"].get(split, {})
        log_lines.append(
            f"- {split}: records={s.get('records')} usable={s.get('usable')} "
            f"excluded={s.get('excluded')} usable_unique_charts={s.get('usable_unique_charts')}"
        )
    log_lines.append("")
    log_lines.append("## ChartQAPro")
    s = dataset_summaries["chartqapro"]["by_split"].get("test", {})
    log_lines.append(
        f"- test: records={s.get('records')} usable={s.get('usable')} excluded={s.get('excluded')}"
    )
    log_lines.append("")
    log_lines.append("## Issues")
    for k, v in sorted(issue_counts.items(), key=lambda x: -x[1]):
        log_lines.append(f"- {k}: {v}")
    log_lines.append("")
    log_lines.append("## Duplicates")
    for k, v in sorted(cross_kinds.items()):
        log_lines.append(f"- {k}: total={v['total']} cross_split={v['cross_split']}")
    log_lines.append(
        f"- dhash_near_review: total={len(near_dup_rows)} "
        f"cross_split={sum(1 for d in near_dup_rows if d['cross_split'])}"
    )
    log_lines.append("")
    log_lines.append("## Leakage")
    for k, v in report["leakage"].items():
        log_lines.append(f"- {k}: {v}")
    log_lines.append("")
    log_lines.append("## Notes")
    log_lines.append("- Raw datasets are read-only; all outputs are written under data/processed/audit.")
    log_lines.append("- dhash candidates are review-only and are not auto-excluded.")
    log_lines.append("- Cross-split exact image duplicates mark eval-side records as ERROR and exclude them.")
    log_lines.append("- ChartQAPro records exactly matching ChartQA train are excluded from external eval.")
    (out_dir / "audit_log.md").write_text("\n".join(log_lines) + "\n")

    output_checksums = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "checksums.sha256":
            output_checksums[p.name] = sha256_file(p)
    checksum_lines = []
    for k, v in sorted(input_checksums.items()):
        checksum_lines.append(f"{v}  {k}")
    for k, v in sorted(output_checksums.items()):
        checksum_lines.append(f"{v}  processed/audit/{k}")
    (out_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")

    print(json.dumps({
        "report": str(report_path),
        "issues": len(defects),
        "duplicates": len(dup_rows),
        "runtime_seconds": round(time.time() - t0, 1),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
