#!/usr/bin/env python3
import importlib.util
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

V3 = Path("/mnt/hdd/lhy/mianshi/v3")
ALLOCATION = V3 / "manifests" / "parent_allocation_expanded.jsonl"
TEMPLATES = V3 / "manifests" / "template_families.json"
OUT_DIR = V3 / "data" / "synthesis_2000"
SEED = 42
QUOTAS = {"difference": 600, "ratio": 400, "sum": 500, "average": 500}
MAX_PER_PARENT = 2

PILOT = Path("/mnt/hdd/lhy/mianshi/scripts/build_v3_synthesis_pilot.py")
spec = importlib.util.spec_from_file_location("pilotgen", PILOT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def try_candidate(parent, operation, templates, ann_cache):
    table_path = mod.DATA_ROOT / parent["table_path"]
    cells = mod.read_cells(table_path)
    if not cells:
        return None, "table_unusable"
    if parent["parent_chart_id"] not in ann_cache:
        ann_cache[parent["parent_chart_id"]] = mod.chart_annotation(parent["chart_id"])
    if not mod.annotation_consistent(cells, ann_cache[parent["parent_chart_id"]]):
        return None, "annotation_mismatch"
    pairs = mod.candidate_pairs(cells)
    if not pairs:
        return None, "no_pair"
    image_path = mod.DATA_ROOT / parent["image"]
    text = mod.ocr_text(image_path)
    if not text:
        return None, "ocr_empty"
    for pair in pairs:
        cand = mod.make_candidate(
            operation,
            pair["a"],
            pair["b"],
            pair["context"],
            pair["a_label"],
            pair["b_label"],
            templates,
        )
        if cand is None:
            continue
        try:
            mod.verify(cand["expression"], cand["evidence"], cand["answer_value"])
        except Exception:
            continue
        if not all(mod.value_visible(e["value"], text) for e in cand["evidence"]):
            continue
        return cand, "accepted"
    return None, "ocr_value_missing"


def main():
    random.seed(SEED)
    allocations = [json.loads(line) for line in open(ALLOCATION) if line.strip()]
    s_parents = [x for x in allocations if x["pool"] == "S"]
    templates = json.loads(TEMPLATES.read_text())["operations"]
    rng = random.Random(SEED)
    rng.shuffle(s_parents)

    remaining = dict(QUOTAS)
    accepted = []
    parent_count = Counter()
    parent_ops = defaultdict(set)
    ann_cache = {}
    reasons = Counter()

    def add(parent, operation, cand):
        sig = (operation, tuple(sorted(round(e["value"], 6) for e in cand["evidence"])))
        if sig in parent_ops[parent["parent_chart_id"]]:
            return False
        item = {
            "id": f"v3_syn_{len(accepted) + 1:04d}",
            "parent_chart_id": parent["parent_chart_id"],
            "chart_id": parent["chart_id"],
            "image": parent["image"],
            "chart_type": parent["chart_type"],
            "table_path": parent["table_path"],
            "table_sha256": parent["table_sha256"],
            "source": "synthetic",
            "has_process_label": True,
            "has_evidence": True,
            "has_expression": True,
            "target_mode": "evidence_expression_answer",
            **cand,
        }
        accepted.append(item)
        parent_count[parent["parent_chart_id"]] += 1
        parent_ops[parent["parent_chart_id"]].add(sig)
        remaining[operation] -= 1
        return True

    while sum(remaining.values()) > 0 and len(accepted) < sum(QUOTAS.values()):
        progress = 0
        for parent in s_parents:
            if parent_count[parent["parent_chart_id"]] >= MAX_PER_PARENT:
                continue
            feasible = [
                op
                for op in parent.get("operations_feasible", [])
                if remaining.get(op, 0) > 0
            ]
            feasible.sort(key=lambda op: (-remaining[op], op))
            for op in feasible:
                if parent_count[parent["parent_chart_id"]] >= MAX_PER_PARENT:
                    break
                if remaining[op] <= 0:
                    continue
                if op in {x[0] for x in parent_ops[parent["parent_chart_id"]]}:
                    continue
                cand, reason = try_candidate(parent, op, templates, ann_cache)
                reasons[reason] += 1
                if cand is not None and add(parent, op, cand):
                    progress += 1
        if progress == 0:
            break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "synthesis_2000.jsonl"
    for p in [path]:
        if p.exists():
            os.chmod(p, 0o644)
    with open(path, "w") as f:
        for x in accepted:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_v3_synthesis_2000.py",
        "allocation_sha256": mod.sha256_file(ALLOCATION),
        "templates_sha256": mod.sha256_file(TEMPLATES),
        "seed": SEED,
        "requested": QUOTAS,
        "max_per_parent": MAX_PER_PARENT,
        "accepted": len(accepted),
        "quota_remaining": {k: v for k, v in remaining.items() if v},
        "accepted_by_operation": dict(Counter(x["operation"] for x in accepted)),
        "accepted_by_chart_type": dict(Counter(x["chart_type"] for x in accepted)),
        "unique_parents": len(parent_count),
        "parents_with_two": sum(1 for v in parent_count.values() if v == 2),
        "rejection_reasons": dict(reasons),
        "files": {
            "accepted": str(path),
            "accepted_sha256": mod.sha256_file(path),
        },
        "passed": len(accepted) == sum(QUOTAS.values()),
        "notes": [
            "same annotation and OCR filters as the audited 200 pilot",
            "at most two questions per parent",
            "one question per operation per parent",
        ],
    }
    report_path = OUT_DIR / "synthesis_report.json"
    if report_path.exists():
        os.chmod(report_path, 0o644)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for p in [path, report_path]:
        os.chmod(p, 0o444)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
