#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import os
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
V3 = Path("/mnt/hdd/lhy/mianshi/v3")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
BASE_ALLOC = V3 / "manifests" / "parent_allocation.jsonl"
OUT_DIR = V3 / "manifests"
SEED = 42
EXTRA_PARENTS = 300

POOL_SCRIPT = Path("/mnt/hdd/lhy/mianshi/scripts/build_v3_parent_pools.py")
spec = importlib.util.spec_from_file_location("poolmod", POOL_SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def main():
    allocations = [json.loads(line) for line in open(BASE_ALLOC) if line.strip()]
    s_existing = [x for x in allocations if x["pool"] == "S"]
    h_existing = [x for x in allocations if x["pool"] == "H"]
    n_existing = [x for x in allocations if x["pool"] == "N"]
    s_ids = {x["parent_chart_id"] for x in s_existing}
    h_ids = {x["parent_chart_id"] for x in h_existing}
    n_ids = {x["parent_chart_id"] for x in n_existing}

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
    ]
    by_parent = {}
    for r in train:
        sha = r["image_sha256"]
        if sha in s_ids or sha in h_ids or sha in n_ids:
            continue
        if sha in by_parent:
            continue
        by_parent[sha] = r

    rng = random.Random(SEED)
    candidates = []
    for sha, r in by_parent.items():
        table_rel = str(Path("ChartQA") / "ChartQA Dataset" / "train" / "tables" / f"{r['chart_id']}.csv")
        info = mod.table_info(DATA_ROOT / table_rel)
        if not info:
            continue
        candidates.append(
            {
                "parent_chart_id": sha,
                "image": r["image"],
                "image_sha256": sha,
                "chart_id": r["chart_id"],
                "chart_type": r["chart_type"],
                "table_path": table_rel,
                "table_sha256": info["table_sha256"],
                "table_rows": info["rows"],
                "table_cols": info["cols"],
                "numeric_cells": info["numeric_cells"],
                "operations_feasible": ["difference", "sum", "average"]
                + (["ratio"] if info["has_nonzero_pair"] else []),
            }
        )
    by_type = {}
    for x in candidates:
        by_type.setdefault(x["chart_type"], []).append(x)
    target = {"bar": 260, "line": 30, "pie": 10}
    extra = []
    for ct, need in target.items():
        pool = sorted(by_type.get(ct, []), key=lambda x: x["parent_chart_id"])
        take = min(need, len(pool))
        extra.extend(rng.sample(pool, take))
    if len(extra) < EXTRA_PARENTS:
        for ct in ["bar", "line", "pie"]:
            if len(extra) >= EXTRA_PARENTS:
                break
            used = {x["parent_chart_id"] for x in extra}
            pool = [
                x
                for x in by_type.get(ct, [])
                if x["parent_chart_id"] not in used
            ]
            rng.shuffle(pool)
            extra.extend(pool[: EXTRA_PARENTS - len(extra)])

    extra.sort(key=lambda x: x["parent_chart_id"])
    s_extra = []
    for x in extra:
        s_extra.append({**x, "pool": "S", "e4l600_training_image": None, "source": "S_expansion"})

    expanded = s_existing + s_extra + h_existing + n_existing
    expanded.sort(key=lambda x: (x["pool"], x["parent_chart_id"]))
    for p in [OUT_DIR / "s_extra_allocation.jsonl", OUT_DIR / "parent_allocation_expanded.jsonl", OUT_DIR / "s_expansion_report.json"]:
        if p.exists():
            os.chmod(p, 0o644)
    with open(OUT_DIR / "s_extra_allocation.jsonl", "w") as f:
        for x in s_extra:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "parent_allocation_expanded.jsonl", "w") as f:
        for x in expanded:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/expand_v3_s_pool.py",
        "base_allocation": str(BASE_ALLOC),
        "base_allocation_sha256": mod.sha256_file(BASE_ALLOC),
        "seed": SEED,
        "requested_extra": EXTRA_PARENTS,
        "added": len(s_extra),
        "added_by_chart_type": dict(Counter(x["chart_type"] for x in s_extra)),
        "S_total": len(s_existing) + len(s_extra),
        "S_extra_overlap_H": len({x["parent_chart_id"] for x in s_extra} & h_ids),
        "S_extra_overlap_N": len({x["parent_chart_id"] for x in s_extra} & n_ids),
        "S_extra_eval_overlap": len({x["parent_chart_id"] for x in s_extra} & eval_shas),
        "files": {
            "s_extra": str(OUT_DIR / "s_extra_allocation.jsonl"),
            "s_extra_sha256": mod.sha256_file(OUT_DIR / "s_extra_allocation.jsonl"),
            "expanded": str(OUT_DIR / "parent_allocation_expanded.jsonl"),
            "expanded_sha256": mod.sha256_file(OUT_DIR / "parent_allocation_expanded.jsonl"),
        },
        "checks": {
            "added_ok": len(s_extra) == EXTRA_PARENTS,
            "no_H_overlap": len({x["parent_chart_id"] for x in s_extra} & h_ids) == 0,
            "no_N_overlap": len({x["parent_chart_id"] for x in s_extra} & n_ids) == 0,
            "no_eval_overlap": len({x["parent_chart_id"] for x in s_extra} & eval_shas) == 0,
        },
    }
    report["passed"] = all(report["checks"].values())
    report_path = OUT_DIR / "s_expansion_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for p in [OUT_DIR / "s_extra_allocation.jsonl", OUT_DIR / "parent_allocation_expanded.jsonl", report_path]:
        os.chmod(p, 0o444)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
