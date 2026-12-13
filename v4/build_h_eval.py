#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

V3 = Path("/mnt/hdd/lhy/mianshi/v3")
ROOT = Path("/mnt/hdd/lhy/mianshi")
ALLOCATION = ROOT / "v4" / "manifests" / "h_allocation_v4.jsonl"
H_CLEAN = ROOT / "v4" / "manifests" / "h_clean_v4.jsonl"
TEMPLATES = V3 / "manifests" / "template_families.json"
OUT_DIR = ROOT / "v4" / "data"
REPORT = OUT_DIR / "h_eval_report.json"

PILOT = ROOT / "scripts" / "build_v3_synthesis_pilot.py"
spec = importlib.util.spec_from_file_location("pilotgen", PILOT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def family_by_id(templates, operation, family_id):
    for split in ("seen", "unseen"):
        for t in templates[operation][split]:
            if t["id"] == family_id:
                return split, t
    raise KeyError(family_id)


def build_with_template(pair, operation, template, templates):
    old = mod.build_question
    try:
        mod.build_question = lambda op, a, b, ctx, tpl, seen=True: (
            template["template"].format(a=a, b=b, context=ctx),
            template["id"],
        )
        return mod.make_candidate(
            operation,
            pair["a"],
            pair["b"],
            pair["context"],
            pair["a_label"],
            pair["b_label"],
            templates,
        )
    finally:
        mod.build_question = old


def try_parent(parent, templates, ann_cache, ocr_cache):
    table_path = mod.DATA_ROOT / parent["table_path"]
    cells = mod.read_cells(table_path)
    if not cells:
        return None, "table_unusable"
    if parent["parent_chart_id"] not in ann_cache:
        ann_cache[parent["parent_chart_id"]] = mod.chart_annotation(parent["chart_id"])
    if not mod.annotation_consistent(cells, ann_cache[parent["parent_chart_id"]]):
        return None, "annotation_mismatch"
    image_path = mod.DATA_ROOT / parent["image"]
    if str(image_path) not in ocr_cache:
        ocr_cache[str(image_path)] = mod.ocr_text(image_path)
    text = ocr_cache[str(image_path)]
    if not text:
        return None, "ocr_empty"
    pairs = mod.candidate_pairs(cells)
    if not pairs:
        return None, "no_pair"
    operation = parent["h_operation"]
    seen_id = parent["h_seen_family_id"]
    unseen_id = parent["h_unseen_family_id"]
    try:
        seen_split, seen_t = family_by_id(templates, operation, seen_id)
        unseen_split, unseen_t = family_by_id(templates, operation, unseen_id)
    except KeyError:
        return None, "template_missing"
    if seen_split != "seen" or unseen_split != "unseen":
        return None, "template_split_bad"
    for pair in pairs:
        seen = build_with_template(pair, operation, seen_t, templates)
        if seen is None:
            continue
        unseen = build_with_template(pair, operation, unseen_t, templates)
        if unseen is None:
            continue
        try:
            mod.verify(seen["expression"], seen["evidence"], seen["answer_value"])
            mod.verify(unseen["expression"], unseen["evidence"], unseen["answer_value"])
        except Exception:
            continue
        if not all(mod.value_visible(e["value"], text) for e in seen["evidence"]):
            continue
        if any(
            (s["category"], s["series"], s["value"]) != (u["category"], u["series"], u["value"])
            for s, u in zip(seen["evidence"], unseen["evidence"])
        ):
            continue
        if abs(seen["answer_value"] - unseen["answer_value"]) > 1e-9:
            continue
        if seen["question"] == unseen["question"]:
            continue
        return (seen, unseen), "accepted"
    return None, "no_verified_pair"


def main():
    random.seed(42)
    templates = json.loads(TEMPLATES.read_text())["operations"]
    allocation = [json.loads(line) for line in open(ALLOCATION) if line.strip()]
    h_rows = [x for x in allocation if x["pool"] == "H"]
    clean_ids = {json.loads(line)["parent_chart_id"] for line in open(H_CLEAN) if line.strip()}
    ann_cache = {}
    ocr_cache = {}
    rows = []
    reasons = Counter()
    failures = []
    for idx, parent in enumerate(sorted(h_rows, key=lambda x: x["parent_chart_id"]), 1):
        pair_data, reason = try_parent(parent, templates, ann_cache, ocr_cache)
        reasons[reason] += 1
        if pair_data is None:
            failures.append({"parent_chart_id": parent["parent_chart_id"], "reason": reason})
            continue
        seen, unseen = pair_data
        clean = parent["parent_chart_id"] in clean_ids
        for split, cand, family_id in (("seen", seen, parent["h_seen_family_id"]), ("unseen", unseen, parent["h_unseen_family_id"])):
            rows.append(
                {
                    "id": f"v4_h_{idx:04d}_{split}",
                    "pair_id": parent["h_pair_id"],
                    "template_split": split,
                    "template_family_id": family_id,
                    "template_seen": split == "seen",
                    "parent_chart_id": parent["parent_chart_id"],
                    "chart_id": parent["chart_id"],
                    "image": parent["image"],
                    "chart_type": parent["chart_type"],
                    "table_path": parent["table_path"],
                    "table_sha256": parent["table_sha256"],
                    "source": "synthetic_h",
                    "split": "H-full",
                    "h_clean_eligible": clean,
                    "e4l600_training_image": parent.get("e4l600_training_image", False),
                    "operation": cand["operation"],
                    "question": cand["question"],
                    "answer": cand["answer"],
                    "answer_value": cand["answer_value"],
                    "unit": cand["unit"],
                    "evidence": cand["evidence"],
                    "expression": cand["expression"],
                    "has_process_label": True,
                    "has_evidence": True,
                    "has_expression": True,
                }
            )
    # Keep only complete pairs; this should preserve all accepted parents.
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    complete = {k for k, v in by_pair.items() if len(v) == 2}
    rows = [r for r in rows if r["pair_id"] in complete]
    rows.sort(key=lambda r: (r["pair_id"], 0 if r["template_split"] == "seen" else 1))

    full = list(rows)
    clean = [r for r in rows if r["h_clean_eligible"]]

    # Validation: same image, operands, answer, and operation within each pair; only question differs.
    pair_checks = []
    for pair_id, rs in sorted(by_pair.items()):
        if len(rs) != 2:
            pair_checks.append({"pair_id": pair_id, "ok": False, "reason": "incomplete"})
            continue
        a, b = sorted(rs, key=lambda x: x["template_split"])
        same = (
            a["image"] == b["image"]
            and a["chart_id"] == b["chart_id"]
            and a["operation"] == b["operation"]
            and a["answer"] == b["answer"]
            and a["answer_value"] == b["answer_value"]
            and a["template_family_id"] != b["template_family_id"]
            and a["template_split"] == "seen"
            and b["template_split"] == "unseen"
            and [(e["category"], e["series"], e["value"]) for e in a["evidence"]]
            == [(e["category"], e["series"], e["value"]) for e in b["evidence"]]
            and a["question"] != b["question"]
        )
        pair_checks.append({"pair_id": pair_id, "ok": same})
    checks_ok = all(x["ok"] for x in pair_checks)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, data in [(OUT_DIR / "h_full_300.jsonl", full), (OUT_DIR / "h_clean_286.jsonl", clean)]:
        if path.exists():
            path.chmod(0o644)
        with open(path, "w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        path.chmod(0o444)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "v4/build_h_eval.py",
        "allocation_sha256": sha256_file(ALLOCATION),
        "h_clean_allocation_sha256": sha256_file(H_CLEAN),
        "templates_sha256": sha256_file(TEMPLATES),
        "seed": 42,
        "h_parents": len(h_rows),
        "h_clean_parents": len(clean_ids),
        "accepted_pairs": len(complete),
        "failed_pairs": len(failures),
        "failure_reasons": dict(reasons),
        "failures": failures,
        "full": {
            "n": len(full),
            "parents": len({r["parent_chart_id"] for r in full}),
            "by_chart_type": dict(Counter(r["chart_type"] for r in full)),
            "by_operation": dict(Counter(r["operation"] for r in full)),
            "path": str(OUT_DIR / "h_full_300.jsonl"),
            "sha256": sha256_file(OUT_DIR / "h_full_300.jsonl"),
        },
        "clean": {
            "n": len(clean),
            "parents": len({r["parent_chart_id"] for r in clean}),
            "by_chart_type": dict(Counter(r["chart_type"] for r in clean)),
            "by_operation": dict(Counter(r["operation"] for r in clean)),
            "path": str(OUT_DIR / "h_clean_286.jsonl"),
            "sha256": sha256_file(OUT_DIR / "h_clean_286.jsonl"),
        },
        "checks": {
            "all_pairs_complete": len(failures) == 0 and len(full) == 300,
            "pair_fields_ok": checks_ok,
            "full_n_300": len(full) == 300,
            "clean_n_286": len(clean) == 286,
            "full_parents_150": len({r["parent_chart_id"] for r in full}) == 150,
            "clean_parents_143": len({r["parent_chart_id"] for r in clean}) == 143,
            "clean_is_subset": {r["id"] for r in clean} <= {r["id"] for r in full},
            "no_duplicate_ids": len({r["id"] for r in full}) == len(full),
        },
        "notes": [
            "H-clean is the eligible subset of H-full, not an independent test set",
            "each pair shares image, operands, operation and answer; only template/question differs",
            "E4L600 must use H-clean only; other models use H-full",
            "unseen templates are not used in S training",
        ],
    }
    report["passed"] = all(report["checks"].values())
    if REPORT.exists():
        REPORT.chmod(0o644)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    REPORT.chmod(0o444)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
