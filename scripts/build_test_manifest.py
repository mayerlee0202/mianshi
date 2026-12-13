#!/usr/bin/env python3
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "test_eval"
FIELDS = ["id", "chart_id", "image", "question", "answer", "source", "chart_type", "image_sha256", "split"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_writable(path):
    if path.exists():
        os.chmod(path, 0o644)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(CLEAN_INDEX) if line.strip()]
    test = [r for r in rows if r["dataset"] == "chartqa" and r["split"] == "test"]
    clean = [r for r in test if r["usable"]]

    def convert(r):
        return {
            "id": r["record_id"],
            "chart_id": r["chart_id"],
            "image": r["image"],
            "question": r["question"],
            "answer": r["answer"],
            "source": r["source"],
            "chart_type": r["chart_type"],
            "image_sha256": r["image_sha256"],
            "split": "test",
        }

    paths = {
        "official": OUT_DIR / "test_official.jsonl",
        "clean": OUT_DIR / "test_clean.jsonl",
    }
    for p in paths.values():
        ensure_writable(p)
    with open(paths["official"], "w") as f:
        for r in sorted(test, key=lambda x: x["record_id"]):
            f.write(json.dumps(convert(r), ensure_ascii=False) + "\n")
    with open(paths["clean"], "w") as f:
        for r in sorted(clean, key=lambda x: x["record_id"]):
            f.write(json.dumps(convert(r), ensure_ascii=False) + "\n")

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "clean_index": str(CLEAN_INDEX.relative_to(DATA_ROOT)),
        "clean_index_sha256": sha256_file(CLEAN_INDEX),
        "official_records": len(test),
        "clean_records": len(clean),
        "excluded_records": len(test) - len(clean),
        "official_by_source": dict(Counter(r["source"] for r in test)),
        "official_by_chart_type": dict(Counter(r["chart_type"] for r in test)),
        "clean_by_source": dict(Counter(r["source"] for r in clean)),
        "clean_by_chart_type": dict(Counter(r["chart_type"] for r in clean)),
        "excluded_reasons": dict(
            Counter(
                reason
                for r in test
                if not r["usable"]
                for reason in r.get("exclude_reasons", [])
            )
        ),
        "files": {
            "official": {
                "path": str(paths["official"].relative_to(DATA_ROOT)),
                "sha256": sha256_file(paths["official"]),
            },
            "clean": {
                "path": str(paths["clean"].relative_to(DATA_ROOT)),
                "sha256": sha256_file(paths["clean"]),
            },
        },
        "note": "official is the full 2500-question ChartQA test; clean excludes 29 records with duplicate questions, train-image leakage, or empty answers",
    }
    meta_path = OUT_DIR / "manifest_meta.json"
    ensure_writable(meta_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    checksum_path = OUT_DIR / "checksums.sha256"
    ensure_writable(checksum_path)
    checksum_path.write_text(
        "\n".join(
            f"{sha256_file(p)}  {p.name}"
            for p in [paths["official"], paths["clean"], meta_path]
        )
        + "\n"
    )
    for p in [paths["official"], paths["clean"], meta_path, checksum_path]:
        os.chmod(p, 0o444)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
