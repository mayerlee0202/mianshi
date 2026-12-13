#!/usr/bin/env python3
import ast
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
SRC = ROOT / "v4/data/synthesis_2000_ordered.jsonl"
MANIFEST = ROOT / "v4/audit/replacement_manifest.csv"
EXTRA = ROOT / "v3/manifests/s_extra_allocation.jsonl"
ALLOC = ROOT / "v3/manifests/parent_allocation.jsonl"
EXPANDED = ROOT / "v3/manifests/parent_allocation_expanded.jsonl"
TEMPLATES = ROOT / "v3/manifests/template_families.json"
OUT_DIR = ROOT / "v4/data/clean"
OUT = OUT_DIR / "synthesis_2000_clean.jsonl"
CHANGES = OUT_DIR / "cleaning_changes.jsonl"
REPORT = OUT_DIR / "cleaning_report.json"
STATS = OUT_DIR / "cleaning_stats.json"
AUDIT = OUT_DIR / "cleaning_audit.csv"
SEED = 20261214


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = load_module("v3gen", ROOT / "scripts/build_v3_synthesis_2000.py")
ORDER = load_module("orderfix", ROOT / "v4/fix_evidence_order.py")


def strip_answer_unit(answer):
    s = str(answer).strip()
    s = re.sub(r"\s*(%|pp|million|billion|thousand|dollars|USD)\s*$", "", s, flags=re.IGNORECASE)
    return s.strip()


def format_value(v, unit, old_answer=None):
    if old_answer is not None:
        s = strip_answer_unit(old_answer)
    elif abs(v - round(v)) < 1e-9:
        s = str(int(round(v)))
    else:
        s = f"{v:g}"
    if unit in ("%", "pp"):
        return s + unit
    if unit:
        return s + " " + unit
    return s


def fix_order(row):
    evidence = [dict(e) for e in row["evidence"]]
    positions = ORDER.find_positions(ROOT / "data" / row["table_path"], evidence)
    if any(p is None for p in positions):
        return False, "unmapped"
    order = sorted(range(len(evidence)), key=lambda i: positions[i])
    ordered = [evidence[i] for i in order]
    old_first_is_a = ordered[0] is evidence[0]
    old_expr = row["expression"]
    for e, new_id in zip(ordered, ["a", "b"]):
        e["id"] = new_id
    if row["operation"] == "difference":
        new_expr = "abs(a-b)"
    elif row["operation"] == "ratio":
        new_expr = "a/b" if old_first_is_a else "b/a"
    else:
        new_expr = old_expr
    try:
        ok = ORDER.verify_expression(new_expr, ordered, row["answer_value"])
    except Exception:
        ok = False
    if not ok:
        return False, "expression_failed"
    row["evidence"] = ordered
    row["expression"] = new_expr
    row["original_expression"] = old_expr
    row["order_fixed"] = True
    return True, "fixed"


def unit_scan(rows):
    issues = defaultdict(list)
    for r in rows:
        eu = [e.get("unit", "") for e in r["evidence"]]
        au = r.get("unit", "")
        op = r["operation"]
        if op == "ratio" and au:
            issues["ratio_answer_has_unit"].append(r["id"])
        if len(set(eu)) > 1:
            issues["mixed_evidence_units"].append(r["id"])
        if all(u == "" for u in eu) and op in ("sum", "average", "difference"):
            issues["missing_evidence_units"].append(r["id"])
        if all(u == "%" for u in eu) and op == "difference" and au != "pp":
            issues["pct_diff_not_pp"].append(r["id"])
        if all(u and u not in ("%", "pp") for u in eu) and len(set(eu)) == 1 and op in ("sum", "average", "difference") and au != eu[0]:
            issues["answer_unit_mismatch"].append(r["id"])
        if au in ("%", "pp") and not str(r["answer"]).endswith(au):
            issues["answer_string_missing_unit"].append(r["id"])
        elif au and au not in ("%", "pp") and au.lower() not in str(r["answer"]).lower():
            issues["answer_string_missing_unit"].append(r["id"])
        elif not au and re.search(r"(?i)(%|million|billion|thousand|dollars|usd|pp)\\b", str(r["answer"])):
            issues["answer_string_has_unit_but_field_empty"].append(r["id"])
    return {k: v for k, v in issues.items()}


def stats(rows):
    return {
        "n": len(rows),
        "unique_ids": len({r["id"] for r in rows}),
        "unique_parents": len({r["parent_chart_id"] for r in rows}),
        "by_operation": dict(Counter(r["operation"] for r in rows)),
        "by_chart_type": dict(Counter(r["chart_type"] for r in rows)),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "unit_patterns": dict(Counter(
            f"{r['operation']}|{tuple(e.get('unit','') for e in r['evidence'])}|{r.get('unit','')}"
            for r in rows
        )),
        "missing_evidence_units": sum(1 for r in rows if all(not e.get("unit") for e in r["evidence"])),
        "ratio_answer_has_unit": sum(1 for r in rows if r["operation"] == "ratio" and r.get("unit")),
        "pct_diff_not_pp": sum(1 for r in rows if r["operation"] == "difference" and all(e.get("unit") == "%" for e in r["evidence"]) and r.get("unit") != "pp"),
        "duplicate_questions": len(rows) - len({r["question"] for r in rows}),
    }


def main():
    source_hash = sha256_file(SRC)
    rows = [json.loads(line) for line in open(SRC) if line.strip()]
    manifest = list(csv.DictReader(open(MANIFEST)))
    templates = json.loads(TEMPLATES.read_text())["operations"]
    extra = [json.loads(line) for line in open(EXTRA) if line.strip()]
    alloc = [json.loads(line) for line in open(ALLOC) if line.strip()]
    expanded = [json.loads(line) for line in open(EXPANDED) if line.strip()]
    pool = {r["pool"] for r in alloc}
    h_parents = {r["parent_chart_id"] for r in alloc if r["pool"] == "H"}
    n_parents = {r["parent_chart_id"] for r in alloc if r["pool"] == "N"}
    s_parents = {r["parent_chart_id"] for r in expanded if r["pool"] == "S"}
    by_id = {r["id"]: r for r in rows}
    used_parents = {r["parent_chart_id"] for r in rows}
    used_questions = {r["question"].strip().lower() for r in rows}
    manifest_by_id = {r["id"]: r for r in manifest}

    missing = [x["id"] for x in manifest if x["id"] not in by_id]
    if missing:
        raise SystemExit(f"manifest ids missing: {missing}")

    replacements = [by_id[x["id"]] for x in manifest if x["action"] == "replace"]
    fixes = [by_id[x["id"]] for x in manifest if x["action"] == "fix_unit"]
    if len(replacements) != 10 or len(fixes) != 11:
        raise SystemExit(f"unexpected manifest counts replace={len(replacements)} fix={len(fixes)}")

    unused_extra = [p for p in extra if p["parent_chart_id"] not in used_parents]
    rng = random.Random(SEED)
    rng.shuffle(unused_extra)
    replacement_by_id = {}
    used_new_parents = set()
    changes = []
    ann_cache = {}
    for old in replacements:
        issue = manifest_by_id[old["id"]]["issue_type"]
        candidates = [
            p for p in unused_extra
            if p["parent_chart_id"] not in used_new_parents
            and p["parent_chart_id"] not in h_parents
            and p["parent_chart_id"] not in n_parents
            and p["chart_type"] == old["chart_type"]
            and old["operation"] in p.get("operations_feasible", [])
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
                "id": f"v4_clean_{len(replacement_by_id) + 1:04d}",
                "parent_chart_id": parent["parent_chart_id"],
                "chart_id": parent["chart_id"],
                "image": parent["image"],
                "chart_type": parent["chart_type"],
                "table_path": parent["table_path"],
                "table_sha256": parent["table_sha256"],
                "source": "synthetic_clean",
                "has_process_label": True,
                "has_evidence": True,
                "has_expression": True,
                "target_mode": "evidence_expression_answer",
                "replacement_for": old["id"],
                "cleaning_action": "replace",
                "cleaning_issue": issue,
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
            "issue_type": issue,
            "old_parent": old["parent_chart_id"],
            "new_parent": chosen["parent_chart_id"],
            "old_question": old["question"],
            "new_question": chosen["question"],
            "old_answer": old["answer"],
            "new_answer": chosen["answer"],
            "old_operation": old["operation"],
            "new_operation": chosen["operation"],
            "old_chart_type": old["chart_type"],
            "new_chart_type": chosen["chart_type"],
            "reason": reason,
        })

    fixed_by_id = {}
    for old in fixes:
        m = manifest_by_id[old["id"]]
        new = dict(old)
        new["evidence"] = [dict(e) for e in old["evidence"]]
        evidence_unit = m["evidence_unit"].strip()
        answer_unit = m["answer_unit"].strip()
        if answer_unit == "1":
            answer_unit = ""
        for e in new["evidence"]:
            e["unit"] = evidence_unit
        new["unit"] = answer_unit
        new["answer"] = format_value(new["answer_value"], answer_unit, old["answer"])
        new["cleaning_action"] = "fix_unit"
        new["cleaning_issue"] = m["issue_type"]
        fixed_by_id[old["id"]] = new
        changes.append({
            "action": "fix_unit",
            "id": old["id"],
            "issue_type": m["issue_type"],
            "old_evidence_units": [e.get("unit", "") for e in old["evidence"]],
            "new_evidence_units": [e.get("unit", "") for e in new["evidence"]],
            "old_answer": old["answer"],
            "new_answer": new["answer"],
            "old_unit": old.get("unit", ""),
            "new_unit": new["unit"],
            "reason": "manifest evidence_unit/answer_unit",
        })

    clean = []
    for r in rows:
        if r["id"] in replacement_by_id:
            clean.append(replacement_by_id[r["id"]])
        elif r["id"] in fixed_by_id:
            clean.append(fixed_by_id[r["id"]])
        else:
            clean.append(r)

    before = stats(rows)
    after = stats(clean)
    clean_parents = {r["parent_chart_id"] for r in clean}
    issues = unit_scan(clean)
    checks = {
        "n_2000": len(clean) == 2000,
        "unique_ids": len({r["id"] for r in clean}) == 2000,
        "ops_same": after["by_operation"] == before["by_operation"],
        "chart_types_same": after["by_chart_type"] == before["by_chart_type"],
        "replacements_10": len(replacement_by_id) == 10,
        "fixes_11": len(fixed_by_id) == 11,
        "only_S_parents": clean_parents <= s_parents,
        "no_H_parents": not (clean_parents & h_parents),
        "no_N_parents": not (clean_parents & n_parents),
        "duplicate_questions_same": after["duplicate_questions"] == before["duplicate_questions"],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(CHANGES, "w") as f:
        for x in changes:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(AUDIT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["issue", "count", "ids"])
        for k, v in sorted(issues.items()):
            w.writerow([k, len(v), ",".join(v)])
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "v4/clean_synthesis_2000.py",
        "seed": SEED,
        "source": str(SRC),
        "source_sha256": source_hash,
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256_file(MANIFEST),
        "clean": str(OUT),
        "clean_sha256": sha256_file(OUT),
        "changes": str(CHANGES),
        "changes_sha256": sha256_file(CHANGES),
        "n": len(clean),
        "n_replace": len(replacement_by_id),
        "n_fix_unit": len(fixed_by_id),
        "before": before,
        "after": after,
        "checks": checks,
        "unit_issues_after": {k: len(v) for k, v in issues.items()},
        "parent_pools": {
            "S": len(s_parents),
            "H": len(h_parents),
            "N": len(n_parents),
            "clean_in_S": len(clean_parents & s_parents),
            "clean_in_H": len(clean_parents & h_parents),
            "clean_in_N": len(clean_parents & n_parents),
        },
        "notes": [
            "original source is not modified",
            "replacements use unused S-only parents from s_extra_allocation",
            "unit fixes use replacement_manifest evidence_unit and answer_unit",
            "ratio answer units are normalized to dimensionless; percentage differences use pp",
            "empty evidence units are reported, not auto-filled unless specified by manifest",
        ],
    }
    report["passed"] = all(checks.values()) and not any(
        k in issues for k in ("ratio_answer_has_unit", "pct_diff_not_pp", "answer_unit_mismatch")
    )
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    STATS.write_text(json.dumps({"before": before, "after": after, "unit_issues_after": report["unit_issues_after"]}, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
