#!/usr/bin/env python3
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
PARQUET = DATA_ROOT / "ChartQAPro" / "data" / "test-00000-of-00001.parquet"
IMG_DIR = DATA_ROOT / "processed" / "ChartQAPro" / "images"
OUT = DATA_ROOT / "processed" / "ChartQAPro" / "metadata_full.jsonl"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_list(x):
    if x is None:
        return []
    if isinstance(x, float) and math.isnan(x):
        return []
    if isinstance(x, (list, tuple)):
        return [str(v) for v in x]
    if type(x).__name__ == "ndarray":
        return [str(v) for v in x.tolist()]
    return [str(x)]


def main():
    df = pd.read_parquet(PARQUET)
    if OUT.exists():
        os.chmod(OUT, 0o644)
    rows = []
    failures = []
    with open(OUT, "w") as f:
        for i, r in df.iterrows():
            qid = f"chartqapro_{i + 1:05d}"
            stem = f"q{i + 1:05d}"
            candidates = list(IMG_DIR.glob(f"{stem}.*"))
            if not candidates:
                failures.append({"id": qid, "error": "image missing"})
                continue
            img = candidates[0]
            paragraph = r.get("Paragraph", "")
            if isinstance(paragraph, float) and math.isnan(paragraph):
                paragraph = ""
            item = {
                "id": qid,
                "chart_id": stem,
                "image": str(Path("processed") / "ChartQAPro" / "images" / img.name),
                "questions": to_list(r["Question"]),
                "answers": to_list(r["Answer"]),
                "question_type": str(r["Question Type"]),
                "year": to_list(r["Year"]),
                "paragraph": str(paragraph) if paragraph else "",
                "image_sha256": sha256_file(img),
            }
            if not item["questions"] or not item["answers"]:
                failures.append({"id": qid, "error": "empty question or answer"})
                continue
            if item["question_type"] == "Conversational" and len(item["questions"]) != len(item["answers"]):
                failures.append({"id": qid, "error": "conversational length mismatch"})
            rows.append(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "parquet": str(PARQUET.relative_to(DATA_ROOT)),
        "parquet_sha256": sha256_file(PARQUET),
        "records": len(rows),
        "unique_images": len({r["image_sha256"] for r in rows}),
        "by_question_type": {},
        "failures": failures,
    }
    from collections import Counter
    meta["by_question_type"] = dict(Counter(r["question_type"] for r in rows))
    meta_path = OUT.with_name("metadata_full_meta.json")
    if meta_path.exists():
        os.chmod(meta_path, 0o644)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    os.chmod(OUT, 0o444)
    os.chmod(meta_path, 0o444)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
