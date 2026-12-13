#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
AUDIT_DIR = DATA_ROOT / "processed" / "audit"
CLEAN_INDEX = AUDIT_DIR / "clean_index.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "dev_300"
SEED = 20261209
ALLOCATION = {
    "human": {"bar": 90, "line": 45, "pie": 15},
    "augmented": {"bar": 90, "line": 45, "pie": 15},
}
CHART_TYPES = ["bar", "line", "pie"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_rng(tag):
    digest = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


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
    clean_path = Path(args.clean_index)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in open(clean_path) if line.strip()]
    val = [
        r
        for r in rows
        if r["dataset"] == "chartqa" and r["split"] == "val" and r["usable"]
    ]
    human = [r for r in val if r["source"] == "human"]
    augmented = [r for r in val if r["source"] == "augmented"]

    def by_sha(rs):
        d = defaultdict(list)
        for r in rs:
            if r.get("image_sha256"):
                d[r["image_sha256"]].append(r)
        return d

    h_by_sha = by_sha(human)
    a_by_sha = by_sha(augmented)
    h_shas = set(h_by_sha)
    a_shas = set(a_by_sha)
    human_only = h_shas - a_shas
    aug_only = a_shas - h_shas
    overlap = h_shas & a_shas

    def sha_types(sha_map, shas):
        out = defaultdict(set)
        for sha in shas:
            for r in sha_map[sha]:
                out[r["chart_type"]].add(sha)
        return out

    human_pool = sha_types(h_by_sha, human_only)
    aug_pool = sha_types(a_by_sha, aug_only)
    overlap_pie = {
        sha
        for sha in overlap
        if any(r["chart_type"] == "pie" for r in a_by_sha[sha])
    }

    pools = {
        ("human", "bar"): human_pool["bar"],
        ("human", "line"): human_pool["line"],
        ("human", "pie"): human_pool["pie"],
        ("augmented", "bar"): aug_pool["bar"],
        ("augmented", "line"): aug_pool["line"],
        ("augmented", "pie"): overlap_pie,
    }

    for key, pool in pools.items():
        need = ALLOCATION[key[0]][key[1]]
        if len(pool) < need:
            raise SystemExit(f"insufficient pool for {key}: have {len(pool)} need {need}")

    sampled = []
    used_shas = set()
    strata = []
    for source in ["human", "augmented"]:
        for chart_type in CHART_TYPES:
            key = (source, chart_type)
            need = ALLOCATION[source][chart_type]
            pool = sorted(pools[key])
            if used_shas & set(pool):
                raise SystemExit(f"pool overlap detected for {key}")
            rng = make_rng(f"{source}:{chart_type}")
            picked = rng.sample(pool, need)
            for sha in picked:
                source_rows = h_by_sha if source == "human" else a_by_sha
                candidates = sorted(source_rows[sha], key=lambda r: r["record_id"])
                r = candidates[rng.randrange(len(candidates))]
                sampled.append(
                    {
                        "chart_id": r["chart_id"],
                        "image": r["image"],
                        "question": r["question"],
                        "answer": r["answer"],
                        "answers": r["answers"],
                        "split": "dev",
                        "source": source,
                        "chart_type": chart_type,
                        "image_sha256": sha,
                        "val_record_id": r["record_id"],
                        "image_tokens_est": r["image_tokens_est"],
                        "question_tokens": r["question_tokens"],
                        "input_tokens_est": r["input_tokens_est"],
                    }
                )
                used_shas.add(sha)
            strata.append(
                {
                    "source": source,
                    "chart_type": chart_type,
                    "requested": need,
                    "pool": len(pool),
                    "selected": len(picked),
                }
            )

    sampled.sort(
        key=lambda r: (
            ["human", "augmented"].index(r["source"]),
            CHART_TYPES.index(r["chart_type"]),
            r["chart_id"],
        )
    )
    counters = Counter(r["source"] for r in sampled)
    per_source = 0
    for r in sampled:
        if r["source"] == "human":
            counters["_h"] += 1
            r["id"] = f"dev_h_{counters['_h']:04d}"
        else:
            counters["_a"] += 1
            r["id"] = f"dev_a_{counters['_a']:04d}"

    fields = [
        "id",
        "chart_id",
        "image",
        "question",
        "answer",
        "answers",
        "split",
        "source",
        "chart_type",
        "image_sha256",
        "val_record_id",
        "image_tokens_est",
        "question_tokens",
        "input_tokens_est",
    ]
    jsonl_path = out_dir / "dev_300.jsonl"
    csv_path = out_dir / "dev_300.csv"
    config_path = out_dir / "sampling_config.json"
    validation_path = out_dir / "validation.json"
    checksum_path = out_dir / "checksums.sha256"
    for p in [jsonl_path, csv_path, config_path, validation_path, checksum_path]:
        ensure_writable(p)

    with open(jsonl_path, "w") as f:
        for r in sampled:
            f.write(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sampled:
            row = {k: r[k] for k in fields}
            row["answers"] = json.dumps(row["answers"], ensure_ascii=False)
            w.writerow(row)

    image_checks = []
    seen_images = set()
    for r in sampled:
        p = DATA_ROOT / r["image"]
        item = {"id": r["id"], "image": r["image"], "exists": p.exists(), "ok": False}
        if p.exists():
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    im.load()
                item["ok"] = True
                item["size"] = list(im.size)
            except Exception as e:
                item["error"] = f"{type(e).__name__}: {e}"
        image_checks.append(item)
        seen_images.add(r["image_sha256"])

    validation = {
        "manifest_records": len(sampled),
        "by_source": dict(Counter(r["source"] for r in sampled)),
        "by_source_type": {
            f"{s}|{t}": sum(1 for r in sampled if r["source"] == s and r["chart_type"] == t)
            for s in ["human", "augmented"]
            for t in CHART_TYPES
        },
        "unique_image_sha": len(seen_images),
        "unique_chart_id": len({r["chart_id"] for r in sampled}),
        "unique_questions": len({r["question"] for r in sampled}),
        "source_image_overlap": len(
            {r["image_sha256"] for r in sampled if r["source"] == "human"}
            & {r["image_sha256"] for r in sampled if r["source"] == "augmented"}
        ),
        "images_exist": sum(1 for x in image_checks if x["exists"]),
        "images_ok": sum(1 for x in image_checks if x["ok"]),
        "images_failed": [x for x in image_checks if not x["ok"]],
        "empty_answers": sum(1 for r in sampled if not str(r["answer"]).strip()),
        "strata": strata,
        "checks": {
            "count_300": len(sampled) == 300,
            "source_balanced": dict(Counter(r["source"] for r in sampled))
            == {"human": 150, "augmented": 150},
            "type_allocation": all(
                sum(1 for r in sampled if r["source"] == s and r["chart_type"] == t)
                == ALLOCATION[s][t]
                for s in ALLOCATION
                for t in CHART_TYPES
            ),
            "image_disjoint_sources": len(
                {r["image_sha256"] for r in sampled if r["source"] == "human"}
                & {r["image_sha256"] for r in sampled if r["source"] == "augmented"}
            )
            == 0,
            "unique_images_300": len(seen_images) == 300,
            "all_images_readable": all(x["ok"] for x in image_checks),
            "no_empty_answers": all(str(r["answer"]).strip() for r in sampled),
        },
    }
    validation["passed"] = all(validation["checks"].values())

    manifest_sha = sha256_file(jsonl_path)
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/make_dev_manifest.py",
        "seed": SEED,
        "clean_index": str(clean_path.relative_to(DATA_ROOT)),
        "clean_index_sha256": sha256_file(clean_path),
        "data_root": str(DATA_ROOT),
        "split": "val",
        "allocation": ALLOCATION,
        "pool_sizes": {
            "human_only_images": len(human_only),
            "aug_only_images": len(aug_only),
            "overlap_images": len(overlap),
            "overlap_pie_images": len(overlap_pie),
            "human_only_by_type": {
                t: len(human_pool[t]) for t in CHART_TYPES
            },
            "aug_only_by_type": {t: len(aug_pool[t]) for t in CHART_TYPES},
        },
        "manifest_file": "dev_300.jsonl",
        "manifest_sha256": manifest_sha,
        "manifest_csv_sha256": sha256_file(csv_path),
        "frozen": True,
        "notes": [
            "one question per unique chart image",
            "human and augmented chart image sets are disjoint",
            "augmented pie charts are drawn from human/augmented overlap",
            "sample from audit clean_index usable records only",
        ],
    }

    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2))

    outputs = [jsonl_path, csv_path, config_path, validation_path]
    checksum_lines = [
        f"{sha256_file(p)}  {p.name}" for p in outputs
    ]
    checksum_path.write_text("\n".join(checksum_lines) + "\n")
    for p in outputs + [checksum_path]:
        os.chmod(p, 0o444)

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "records": len(sampled),
                "validation_passed": validation["passed"],
                "manifest_sha256": manifest_sha,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
