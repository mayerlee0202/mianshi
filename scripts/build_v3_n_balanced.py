#!/usr/bin/env python3
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
V3 = Path("/mnt/hdd/lhy/mianshi/v3")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
EXPANDED = V3 / "manifests" / "parent_allocation_expanded.jsonl"
OUT_DIR = V3 / "manifests"
SEED = 42
TARGET = {"human": 750, "augmented": 750}
MAX_PER_PARENT = 2
CHART_TYPES = ["bar", "line", "pie"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allocate(counts, total):
    raw = {k: v / sum(counts.values()) * total for k, v in counts.items()}
    base = {k: int(v) for k, v in raw.items()}
    rem = total - sum(base.values())
    order = sorted(raw, key=lambda k: (raw[k] - base[k], counts[k]), reverse=True)
    for k in order[:rem]:
        base[k] += 1
    return base


def main():
    allocations = [json.loads(line) for line in open(EXPANDED) if line.strip()]
    S = {x["parent_chart_id"] for x in allocations if x["pool"] == "S"}
    H = {x["parent_chart_id"] for x in allocations if x["pool"] == "H"}
    rows = [json.loads(line) for line in open(CLEAN_INDEX) if line.strip()]
    eval_shas = {
        r["image_sha256"]
        for r in rows
        if r.get("dataset") == "chartqa" and r.get("split") in ("val", "test") and r.get("image_sha256")
    }
    train = [
        r
        for r in rows
        if r.get("dataset") == "chartqa"
        and r.get("split") == "train"
        and r.get("usable")
        and r.get("image_sha256")
        and r["image_sha256"] not in eval_shas
        and r["image_sha256"] not in S
        and r["image_sha256"] not in H
    ]
    by_source = {"human": [], "augmented": []}
    for r in train:
        if r["source"] in by_source:
            by_source[r["source"]].append(r)

    rng = random.Random(SEED)
    selected = []
    selected_ids = set()
    allocation = []
    for source in ["human", "augmented"]:
        recs = by_source[source]
        type_counts = Counter(r["chart_type"] for r in recs)
        alloc = allocate({ct: type_counts[ct] for ct in CHART_TYPES if type_counts[ct] > 0}, TARGET[source])
        by_type_parent = defaultdict(lambda: defaultdict(list))
        for r in recs:
            by_type_parent[r["chart_type"]][r["image_sha256"]].append(r)
        for ct in CHART_TYPES:
            need = alloc.get(ct, 0)
            if need == 0:
                continue
            parents = sorted(by_type_parent[ct])
            rng.shuffle(parents)
            taken = 0
            for sha in parents:
                if taken >= need:
                    break
                rs = sorted(by_type_parent[ct][sha], key=lambda r: r["record_id"])
                take = rs[: min(MAX_PER_PARENT, need - taken)]
                for r in take:
                    if r["record_id"] in selected_ids:
                        continue
                    selected.append(r)
                    selected_ids.add(r["record_id"])
                    taken += 1
                if take:
                    allocation.append(
                        {
                            "parent_chart_id": sha,
                            "pool": "N_balanced",
                            "source": source,
                            "chart_type": ct,
                            "image": rs[0]["image"],
                            "image_sha256": sha,
                            "natural_question_ids": [r["record_id"] for r in take],
                        }
                    )
        if sum(1 for r in selected if r["source"] == source) < TARGET[source]:
            raise SystemExit(f"insufficient {source}: {sum(1 for r in selected if r['source']==source)}")

    questions = [
        {
            "id": r["record_id"],
            "parent_chart_id": r["image_sha256"],
            "chart_id": r["chart_id"],
            "image": r["image"],
            "image_sha256": r["image_sha256"],
            "question": r["question"],
            "answer": r["answer"],
            "source": r["source"],
            "chart_type": r["chart_type"],
        }
        for r in sorted(selected, key=lambda x: x["record_id"])
    ]
    allocation.sort(key=lambda x: (x["source"], x["chart_type"], x["parent_chart_id"]))

    paths = {
        "questions": OUT_DIR / "n_balanced_questions.jsonl",
        "allocation": OUT_DIR / "n_balanced_allocation.jsonl",
    }
    for p in paths.values():
        if p.exists():
            os.chmod(p, 0o644)
    with open(paths["questions"], "w") as f:
        for x in questions:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(paths["allocation"], "w") as f:
        for x in allocation:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_v3_n_balanced.py",
        "seed": SEED,
        "target": TARGET,
        "questions": len(questions),
        "by_source": dict(Counter(x["source"] for x in questions)),
        "by_source_chart_type": {
            f"{s}|{t}": sum(1 for x in questions if x["source"] == s and x["chart_type"] == t)
            for s in ["human", "augmented"]
            for t in CHART_TYPES
        },
        "unique_parents": len({x["image_sha256"] for x in questions}),
        "unique_questions": len({x["id"] for x in questions}),
        "S_overlap": len({x["image_sha256"] for x in questions} & S),
        "H_overlap": len({x["image_sha256"] for x in questions} & H),
        "eval_overlap": len({x["image_sha256"] for x in questions} & eval_shas),
        "files": {
            "questions": str(paths["questions"]),
            "questions_sha256": sha256_file(paths["questions"]),
            "allocation": str(paths["allocation"]),
            "allocation_sha256": sha256_file(paths["allocation"]),
        },
        "checks": {
            "human_750": sum(1 for x in questions if x["source"] == "human") == 750,
            "augmented_750": sum(1 for x in questions if x["source"] == "augmented") == 750,
            "unique_questions": len({x["id"] for x in questions}) == len(questions),
            "no_S_overlap": len({x["image_sha256"] for x in questions} & S) == 0,
            "no_H_overlap": len({x["image_sha256"] for x in questions} & H) == 0,
            "no_eval_overlap": len({x["image_sha256"] for x in questions} & eval_shas) == 0,
        },
    }
    report["passed"] = all(report["checks"].values())
    report_path = OUT_DIR / "n_balanced_report.json"
    if report_path.exists():
        os.chmod(report_path, 0o644)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for p in [paths["questions"], paths["allocation"], report_path]:
        os.chmod(p, 0o444)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
