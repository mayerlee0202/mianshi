#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import collections
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V3 = ROOT / "v3"
CLEAN_INDEX = ROOT / "data/processed/audit/clean_index.jsonl"
E4_META = ROOT / "data/processed/sft_e4_large/e4_large_train_meta.jsonl"
ALLOC = V3 / "manifests/parent_allocation.jsonl"
REPORT = ROOT / "v4/data/h_replacement_report.json"
H_ALLOC_OUT = ROOT / "v4/manifests/h_allocation_v4.jsonl"
H_CLEAN_OUT = ROOT / "v4/manifests/h_clean_v4.jsonl"

# Reuse the validated H pair generator.
H_EVAL = ROOT / "v4/build_h_eval.py"
spec = importlib.util.spec_from_file_location("heval", H_EVAL)
heval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(heval)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    templates = json.loads((V3 / "manifests/template_families.json").read_text())["operations"]
    index_rows = [json.loads(line) for line in open(CLEAN_INDEX) if line.strip()]
    eval_shas = {
        r["image_sha256"]
        for r in index_rows
        if r.get("dataset") == "chartqa" and r.get("split") in ("val", "test") and r.get("image_sha256")
    }
    train = [
        r for r in index_rows
        if r.get("dataset") == "chartqa"
        and r.get("split") == "train"
        and r.get("usable")
        and r.get("image_sha256")
        and r["image_sha256"] not in eval_shas
    ]
    parent0 = {}
    for r in train:
        parent0.setdefault(r["image_sha256"], r)
    e4 = {json.loads(line).get("image_sha256") for line in open(E4_META) if line.strip()}
    alloc = [json.loads(line) for line in open(ALLOC) if line.strip()]
    h_orig = [r for r in alloc if r["pool"] == "H"]
    used = {r["parent_chart_id"] for r in alloc}

    report = json.loads((ROOT / "v4/data/h_eval_report.json").read_text())
    failed = {r["parent_chart_id"]: r for r in report["failures"]}
    failed_rows = [r for r in h_orig if r["parent_chart_id"] in failed]
    if len(failed_rows) != len(failed):
        raise SystemExit("failed parent set mismatch")

    # Candidate pool: parent-level table existence is checked by try_parent.
    candidates = []
    for sha, r in parent0.items():
        if sha in used:
            continue
        table_rel = str(Path("ChartQA") / "ChartQA Dataset" / "train" / "tables" / f"{r['chart_id']}.csv")
        if not (ROOT / "data" / table_rel).exists():
            continue
        candidates.append(
            {
                "parent_chart_id": sha,
                "pool": "H",
                "image": r["image"],
                "image_sha256": sha,
                "chart_id": r["chart_id"],
                "chart_type": r["chart_type"],
                "table_path": table_rel,
                "table_sha256": sha256_file(ROOT / "data" / table_rel),
                "e4l600_training_image": sha in e4,
                "replacement": True,
            }
        )
    by_key = collections.defaultdict(list)
    for c in candidates:
        by_key[(c["chart_type"], c["e4l600_training_image"])].append(c)
    for k in by_key:
        by_key[k].sort(key=lambda x: x["parent_chart_id"])

    replacements = []
    unused = set()
    for f in failed_rows:
        key = (f["chart_type"], bool(f.get("e4l600_training_image")))
        if key not in by_key:
            raise SystemExit(f"no candidates for {key}")
        chosen = None
        for c in by_key[key]:
            sha = c["parent_chart_id"]
            if sha in unused:
                continue
            test = dict(c)
            test.update(
                {
                    "h_operation": f["h_operation"],
                    "h_seen_family_id": f["h_seen_family_id"],
                    "h_unseen_family_id": f["h_unseen_family_id"],
                    "h_clean_eligible": not bool(c.get("e4l600_training_image")),
                    "h_pair_id": f"H_R{len(replacements) + 1:03d}",
                    "replaces_parent_chart_id": f["parent_chart_id"],
                }
            )
            pair, reason = heval.try_parent(test, templates, {}, {})
            if pair is not None:
                test["operations_feasible"] = [f["h_operation"]]
                test["replacement_reason"] = reason
                chosen = test
                unused.add(sha)
                break
        if chosen is None:
            raise SystemExit(f"no verified replacement for {f['parent_chart_id']} {key}")
        replacements.append(chosen)

    # Build combined H allocation and clean subset.
    keep = [r for r in h_orig if r["parent_chart_id"] not in failed]
    combined = keep + replacements
    combined.sort(key=lambda r: r["h_pair_id"])
    H_ALLOC_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(H_ALLOC_OUT, "w") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    clean = [r for r in combined if r.get("h_clean_eligible")]
    with open(H_CLEAN_OUT, "w") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "v4/build_h_replacements.py",
        "original_h": len(h_orig),
        "failed": len(failed_rows),
        "replacements": len(replacements),
        "combined_h": len(combined),
        "combined_clean": len(clean),
        "failed_by_type_clean": {
            f"{k[0]}|{'overlap_e4' if k[1] else 'clean'}": v
            for k, v in collections.Counter(
                (r["chart_type"], bool(r.get("e4l600_training_image"))) for r in failed_rows
            ).items()
        },
        "combined_by_type": dict(collections.Counter(r["chart_type"] for r in combined)),
        "combined_by_operation": dict(collections.Counter(r["h_operation"] for r in combined)),
        "clean_by_type": dict(collections.Counter(r["chart_type"] for r in clean)),
        "clean_by_operation": dict(collections.Counter(r["h_operation"] for r in clean)),
        "checks": {
            "combined_150": len(combined) == 150,
            "clean_143": len(clean) == 143,
            "unique_parents": len({r["parent_chart_id"] for r in combined}) == 150,
            "unique_pair_ids": len({r["h_pair_id"] for r in combined}) == 150,
            "same_type_counts": dict(collections.Counter(r["chart_type"] for r in combined))
            == {"bar": 130, "line": 10, "pie": 10},
            "same_clean_type_counts": dict(collections.Counter(r["chart_type"] for r in clean))
            == {"bar": 130, "line": 10, "pie": 3},
        },
        "files": {
            "h_allocation": str(H_ALLOC_OUT),
            "h_clean": str(H_CLEAN_OUT),
            "h_allocation_sha256": sha256_file(H_ALLOC_OUT),
            "h_clean_sha256": sha256_file(H_CLEAN_OUT),
        },
        "replacements_detail": [
            {
                "replaces": r["replaces_parent_chart_id"],
                "new_parent": r["parent_chart_id"],
                "chart_type": r["chart_type"],
                "operation": r["h_operation"],
                "e4l600_training_image": r["e4l600_training_image"],
            }
            for r in replacements
        ],
    }
    result["passed"] = all(result["checks"].values())
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
