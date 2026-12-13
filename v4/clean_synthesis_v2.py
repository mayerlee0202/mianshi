#!/usr/bin/env python3
import csv
import hashlib
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v4/data/clean/synthesis_2000_clean.jsonl"
FOLLOWUP = ROOT / "v4/audit/followup.csv"
H_ALLOC = ROOT / "v4/manifests/h_allocation_v4.jsonl"
ALLOC = ROOT / "v3/manifests/parent_allocation.jsonl"
EXPANDED = ROOT / "v3/manifests/parent_allocation_expanded.jsonl"
EXTRA = ROOT / "v3/manifests/s_extra_allocation.jsonl"
TEMPLATES = ROOT / "v3/manifests/template_families.json"
OUT_DIR = ROOT / "v4/data/clean_v2"
OUT = OUT_DIR / "synthesis_2000_clean_v2.jsonl"
CHANGES = OUT_DIR / "cleaning_changes_v2.jsonl"
REPORT = OUT_DIR / "cleaning_report_v2.json"
STATS = OUT_DIR / "cleaning_stats_v2.json"
AUDIT = OUT_DIR / "cleaning_audit_v2.csv"
RESOLUTION = OUT_DIR / "followup_resolution.csv"
SEED = 20261215


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V1 = load("clean_v1", ROOT / "v4/clean_synthesis_2000.py")
GEN = V1.GEN
ORDER = V1.ORDER
sha256_file = V1.sha256_file
fix_order = V1.fix_order
format_value = V1.format_value
strip_answer_unit = V1.strip_answer_unit
unit_scan = V1.unit_scan
base_stats = V1.stats


CHECK_UNIT = {
    "v3_syn_0061": ("%", "pp", "Percent columns; difference in percentage points"),
    "v3_syn_0062": ("%", "%", "Percent columns; mean remains percent"),
    "v3_syn_0071": ("%", "pp", "Foreign-born employment values are percentages; difference in pp"),
    "v3_syn_0769": ("%", "%", "Percentage of costs; mean remains percent"),
    "v3_syn_0770": ("%", "pp", "Percentage of costs; difference in pp"),
    "v3_syn_0913": ("%", "%", "Percentage of neonates; mean remains percent"),
    "v3_syn_0914": ("%", "pp", "Percentage of neonates; difference in pp"),
    "v3_syn_1563": ("", "", "Number of veterans is a count; percent is part of category label"),
    "v3_syn_1564": ("", "", "Number of veterans is a count; percent is part of category label"),
    "v3_syn_1643": ("%", "", "Percent column; ratio is dimensionless"),
    "v3_syn_1644": ("%", "%", "Percent columns; sum remains percent"),
}
CHECK_SERIES = {
    "v3_syn_1449": "single Values column; both entity labels exist in table",
    "v3_syn_1450": "single Values column; both entity labels exist in table",
    "v3_syn_1741": "single Values column; both entity labels exist in table",
    "v3_syn_1742": "single Values column; both entity labels exist in table",
}


def apply_units(row, evidence_unit, answer_unit, reason):
    new = dict(row)
    new["evidence"] = [dict(e) for e in row["evidence"]]
    answer_unit = "" if answer_unit in ("1", "") else answer_unit
    for e in new["evidence"]:
        e["unit"] = evidence_unit
    new["unit"] = answer_unit
    new["answer"] = format_value(new["answer_value"], answer_unit, row["answer"])
    new["cleaning_action"] = "fix_unit"
    new["cleaning_issue"] = "check_unit" if row["id"] in CHECK_UNIT else "missing_unit"
    new["cleaning_reason"] = reason
    return new


def table_audit(rows):
    import pandas as pd

    issues = defaultdict(list)
    cache = {}
    for r in rows:
        p = ROOT / "data" / r["table_path"]
        if str(p) not in cache:
            try:
                df = pd.read_csv(p, dtype=str, keep_default_na=False)
                cache[str(p)] = df
            except Exception:
                cache[str(p)] = None
        df = cache[str(p)]
        if df is None:
            issues["table_unreadable"].append(r["id"])
            continue
        cols = [str(c).strip() for c in df.columns]
        series = [e.get("series", "") for e in r["evidence"]]
        missing = [s for s in series if s not in cols]
        if missing:
            issues["series_not_in_table"].append(r["id"])
        if len(cols) > 2 and all(s == "Values" for s in series):
            issues["generic_values_with_multicolumn"].append(r["id"])
        q = r["question"].lower()
        if "median" in q and len(cols) > 2 and not any("median" in e.get("category", "").lower() for e in r["evidence"]):
            issues["ambiguous_median_multicolumn"].append(r["id"])
    return {k: v for k, v in issues.items()}


def visual_audit(rows):
    issues = []
    cache = {}
    for r in rows:
        img = str(ROOT / "data" / r["image"])
        if img not in cache:
            try:
                cache[img] = GEN.mod.ocr_text(ROOT / "data" / r["image"])
            except Exception:
                cache[img] = ""
        text = cache[img]
        if not text:
            issues.append(r["id"])
            continue
        if not all(GEN.mod.value_visible(e["value"], text) for e in r["evidence"]):
            issues.append(r["id"])
    return issues


def main():
    source_hash = sha256_file(SRC)
    rows = [json.loads(line) for line in open(SRC) if line.strip()]
    follow = list(csv.DictReader(open(FOLLOWUP, encoding="utf-8-sig")))
    templates = json.loads(TEMPLATES.read_text())["operations"]
    extra = [json.loads(line) for line in open(EXTRA) if line.strip()]
    h = [json.loads(line) for line in open(H_ALLOC) if line.strip()]
    alloc = [json.loads(line) for line in open(ALLOC) if line.strip()]
    expanded = [json.loads(line) for line in open(EXPANDED) if line.strip()]
    h_parents = {r["parent_chart_id"] for r in h}
    h_tables = {r["table_sha256"] for r in h}
    n_parents = {r["parent_chart_id"] for r in alloc if r["pool"] == "N"}
    s_parents = {r["parent_chart_id"] for r in expanded if r["pool"] == "S"}
    by_id = {r["id"]: r for r in rows}
    used_parents = {r["parent_chart_id"] for r in rows}
    used_questions = {r["question"].strip().lower() for r in rows}
    by_parent = defaultdict(list)
    for r in rows:
        by_parent[r["parent_chart_id"]].append(r)

    missing = [r["id"] for r in follow if r["id"] not in by_id]
    if missing:
        raise SystemExit(f"followup ids missing: {missing}")

    actions = Counter(r["action"] for r in follow)
    replace_rows = [by_id[r["id"]] for r in follow if r["action"] == "replace"]
    fix_rows = [r for r in follow if r["action"] == "fix_unit"]
    check_rows = [r for r in follow if r["action"] == "check_unit"]
    series_rows = [r for r in follow if r["action"] == "check_series"]
    if actions != Counter({"replace": 8, "fix_unit": 11, "check_unit": 11, "check_series": 4}):
        raise SystemExit(f"unexpected followup counts: {actions}")

    unused_extra = [
        p for p in extra
        if p["parent_chart_id"] not in used_parents
        and p["parent_chart_id"] not in h_parents
        and p["parent_chart_id"] not in n_parents
        and p["table_sha256"] not in h_tables
    ]
    rng = random.Random(SEED)
    rng.shuffle(unused_extra)
    replacement_by_id = {}
    used_new_parents = set()
    changes = []
    ann_cache = {}
    for old in replace_rows:
        candidates = [
            p for p in unused_extra
            if p["parent_chart_id"] not in used_new_parents
            and p["chart_type"] == old["chart_type"]
            and old["operation"] in p.get("operations_feasible", [])
            and p["table_sha256"] not in h_tables
        ]
        chosen = None
        reason = "no_candidate"
        for parent in candidates:
            cand, reason = GEN.try_candidate(parent, old["operation"], templates, ann_cache)
            if cand is None:
                continue
            if cand["question"].strip().lower() in used_questions:
                reason = "duplicate_question"
                continue
            new = {
                "id": f"v4_clean2_{len(replacement_by_id) + 1:04d}",
                "parent_chart_id": parent["parent_chart_id"],
                "chart_id": parent["chart_id"],
                "image": parent["image"],
                "chart_type": parent["chart_type"],
                "table_path": parent["table_path"],
                "table_sha256": parent["table_sha256"],
                "source": "synthetic_clean_v2",
                "has_process_label": True,
                "has_evidence": True,
                "has_expression": True,
                "target_mode": "evidence_expression_answer",
                "replacement_for": old["id"],
                "cleaning_action": "replace",
                "cleaning_issue": "leak_or_ambiguous",
                **cand,
            }
            ok, note = fix_order(new)
            if not ok:
                reason = f"order_{note}"
                continue
            chosen = new
            used_new_parents.add(parent["parent_chart_id"])
            used_questions.add(new["question"].strip().lower())
            break
        if chosen is None:
            raise SystemExit(f"no replacement for {old['id']}: {reason}")
        replacement_by_id[old["id"]] = chosen
        changes.append({
            "action": "replace",
            "old_id": old["id"],
            "new_id": chosen["id"],
            "old_parent": old["parent_chart_id"],
            "new_parent": chosen["parent_chart_id"],
            "old_table_sha256": old["table_sha256"],
            "new_table_sha256": chosen["table_sha256"],
            "old_question": old["question"],
            "new_question": chosen["question"],
            "old_answer": old["answer"],
            "new_answer": chosen["answer"],
            "old_operation": old["operation"],
            "new_operation": chosen["operation"],
            "reason": reason,
        })

    fixed_by_id = {}
    resolution = []
    for f in fix_rows:
        old = by_id[f["id"]]
        new = apply_units(
            old,
            f["suggested_evidence_unit"].strip(),
            f["suggested_answer_unit"].strip(),
            f["reason"],
        )
        fixed_by_id[old["id"]] = new
        resolution.append({
            "id": old["id"], "action": "fix_unit", "decision": "fixed",
            "evidence_unit": new["evidence"][0]["unit"], "answer_unit": new["unit"],
            "answer": new["answer"], "reason": f["reason"],
        })
        changes.append({
            "action": "fix_unit", "id": old["id"],
            "old_evidence_units": [e.get("unit", "") for e in old["evidence"]],
            "new_evidence_units": [e.get("unit", "") for e in new["evidence"]],
            "old_answer": old["answer"], "new_answer": new["answer"],
            "old_unit": old.get("unit", ""), "new_unit": new["unit"],
            "reason": f["reason"],
        })

    for f in check_rows:
        old = by_id[f["id"]]
        if f["id"] in CHECK_UNIT:
            eu, au, why = CHECK_UNIT[f["id"]]
            new = apply_units(old, eu, au, why)
            if new["answer"] == old["answer"] and new["unit"] == old.get("unit") and [e["unit"] for e in new["evidence"]] == [e.get("unit", "") for e in old["evidence"]]:
                decision = "checked_no_change"
            else:
                decision = "fixed_after_check"
                fixed_by_id[old["id"]] = new
            resolution.append({
                "id": old["id"], "action": "check_unit", "decision": decision,
                "evidence_unit": new["evidence"][0]["unit"], "answer_unit": new["unit"],
                "answer": new["answer"], "reason": why,
            })
            if decision == "fixed_after_check":
                changes.append({
                    "action": "check_unit_fix", "id": old["id"],
                    "old_evidence_units": [e.get("unit", "") for e in old["evidence"]],
                    "new_evidence_units": [e.get("unit", "") for e in new["evidence"]],
                    "old_answer": old["answer"], "new_answer": new["answer"],
                    "old_unit": old.get("unit", ""), "new_unit": new["unit"],
                    "reason": why,
                })
        else:
            resolution.append({
                "id": old["id"], "action": "check_unit", "decision": "checked_no_change",
                "evidence_unit": old["evidence"][0].get("unit", ""), "answer_unit": old.get("unit", ""),
                "answer": old["answer"], "reason": "count table; no unit inferred",
            })

    for f in series_rows:
        old = by_id[f["id"]]
        resolution.append({
            "id": old["id"], "action": "check_series", "decision": "checked_no_change",
            "evidence_unit": old["evidence"][0].get("unit", ""), "answer_unit": old.get("unit", ""),
            "answer": old["answer"], "reason": CHECK_SERIES.get(f["id"], "checked"),
        })

    n_fix_unit = len(fix_rows)
    clean = []
    for r in rows:
        if r["id"] in replacement_by_id:
            clean.append(replacement_by_id[r["id"]])
        elif r["id"] in fixed_by_id:
            clean.append(fixed_by_id[r["id"]])
        else:
            clean.append(r)

    before = base_stats(rows)
    after = base_stats(clean)
    unit_issues = unit_scan(clean)
    table_issues = table_audit(clean)
    visual_unreadable = visual_audit(clean)
    clean_parents = {r["parent_chart_id"] for r in clean}
    clean_tables = {r["table_sha256"] for r in clean}
    checks = {
        "n_2000": len(clean) == 2000,
        "unique_ids": len({r["id"] for r in clean}) == 2000,
        "ops_same": after["by_operation"] == before["by_operation"],
        "chart_types_same": after["by_chart_type"] == before["by_chart_type"],
        "replacements_8": len(replacement_by_id) == 8,
        "fixes_11": n_fix_unit == 11,
        "only_S_parents": clean_parents <= s_parents,
        "no_H_parents": not (clean_parents & h_parents),
        "no_N_parents": not (clean_parents & n_parents),
        "no_H_tables": not (clean_tables & h_tables),
        "no_parent_or_table_leak": not (clean_parents & h_parents) and not (clean_tables & h_tables),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(CHANGES, "w") as f:
        for x in changes:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(RESOLUTION, "w", newline="") as f:
        fields = ["id", "action", "decision", "evidence_unit", "answer_unit", "answer", "reason"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for x in resolution:
            w.writerow({k: x.get(k, "") for k in fields})
    with open(AUDIT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["issue", "count", "ids"])
        for k, v in sorted(unit_issues.items()):
            w.writerow([k, len(v), ",".join(v)])
        for k, v in sorted(table_issues.items()):
            w.writerow([k, len(v), ",".join(v)])
        w.writerow(["visual_unreadable", len(visual_unreadable), ",".join(visual_unreadable)])
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "v4/clean_synthesis_v2.py",
        "seed": SEED,
        "source": str(SRC),
        "source_sha256": source_hash,
        "followup": str(FOLLOWUP),
        "followup_sha256": sha256_file(FOLLOWUP),
        "h_allocation": str(H_ALLOC),
        "h_allocation_sha256": sha256_file(H_ALLOC),
        "clean": str(OUT),
        "clean_sha256": sha256_file(OUT),
        "changes": str(CHANGES),
        "changes_sha256": sha256_file(CHANGES),
        "resolution": str(RESOLUTION),
        "resolution_sha256": sha256_file(RESOLUTION),
        "n": len(clean),
        "actions": dict(actions),
        "n_replace": len(replacement_by_id),
        "n_fix_unit": n_fix_unit,
        "before": before,
        "after": after,
        "checks": checks,
        "unit_issues_after": {k: len(v) for k, v in unit_issues.items()},
        "table_issues_after": {k: len(v) for k, v in table_issues.items()},
        "visual_unreadable": visual_unreadable,
        "parent_pools": {
            "S": len(s_parents), "H": len(h_parents), "N": len(n_parents),
            "clean_in_S": len(clean_parents & s_parents),
            "clean_in_H": len(clean_parents & h_parents),
            "clean_in_N": len(clean_parents & n_parents),
            "clean_tables_in_H": len(clean_tables & h_tables),
        },
        "parent_linked": {
            "1333_1334": [by_id.get("v3_syn_1333", {}).get("parent_chart_id"), by_id.get("v3_syn_1334", {}).get("parent_chart_id")],
            "same_parent_replacements": {
                p: [r["id"] for r in rs]
                for p, rs in by_parent.items()
                if any(r["id"] in {x["id"] for x in replace_rows} for r in rs)
            },
        },
        "notes": [
            "followup replace samples use unused S-only parents and reject H parent/table overlaps",
            "check_unit decisions are recorded in followup_resolution.csv",
            "check_series decisions are recorded as checked_no_change",
            "visual_unreadable uses the same OCR visibility check as synthesis",
            "empty evidence units are reported, not auto-filled unless followup specifies",
        ],
    }
    report["passed"] = all(checks.values()) and not table_issues.get("series_not_in_table") and not table_issues.get("generic_values_with_multicolumn")
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    STATS.write_text(json.dumps({"before": before, "after": after, "unit_issues_after": report["unit_issues_after"], "table_issues_after": report["table_issues_after"]}, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
