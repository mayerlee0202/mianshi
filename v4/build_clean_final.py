#!/usr/bin/env python3
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v4/data/clean_v2/synthesis_2000_clean_v2.jsonl"
EXCLUDE = ROOT / "v4/audit_v2/exclude_52.csv"
H_ALLOC = ROOT / "v4/manifests/h_allocation_v4.jsonl"
ALLOC = ROOT / "v3/manifests/parent_allocation.jsonl"
EXPANDED = ROOT / "v3/manifests/parent_allocation_expanded.jsonl"
OUT_DIR = ROOT / "v4/data/clean_final"
OUT = OUT_DIR / "synthesis_2000_clean_final.jsonl"
DELETION = OUT_DIR / "deletion_record.csv"
REPORT = OUT_DIR / "validation_report.json"
DIST = OUT_DIR / "distribution.json"
PROTOCOL = OUT_DIR / "QC_PROTOCOL.md"
EVAL_FILES = {
    "dev_300": ROOT / "data/processed/dev_300/dev_300.jsonl",
    "val_selection": ROOT / "data/processed/val_selection/selection_300.jsonl",
    "test_clean": ROOT / "data/processed/test_eval/test_clean.jsonl",
    "test_official": ROOT / "data/processed/test_eval/test_official.jsonl",
    "chartqapro_holdout": ROOT / "data/processed/chartqapro_holdout/holdout_300.jsonl",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_eval(expr, evidence):
    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Load,
        ast.Call,
    )
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"disallowed node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "abs"):
                raise ValueError("disallowed call")
    env = {e["id"]: e["value"] for e in evidence}
    return eval(compile(tree, "<expr>", "eval"), {"__builtins__": {"abs": abs}}, env)


def close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def distribution(rows):
    return {
        "n": len(rows),
        "unique_ids": len({r["id"] for r in rows}),
        "unique_parents": len({r["parent_chart_id"] for r in rows}),
        "by_operation": dict(Counter(r["operation"] for r in rows)),
        "by_chart_type": dict(Counter(r["chart_type"] for r in rows)),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "missing_evidence_units": sum(1 for r in rows if all(not e.get("unit") for e in r["evidence"])),
        "duplicate_questions": len(rows) - len({r["question"] for r in rows}),
    }


def audit_rows(rows):
    issues = defaultdict(list)
    for r in rows:
        if len(r["evidence"]) != 2 or [e["id"] for e in r["evidence"]] != ["a", "b"]:
            issues["bad_evidence_structure"].append(r["id"])
            continue
        try:
            value = safe_eval(r["expression"], r["evidence"])
        except Exception:
            issues["expression_error"].append(r["id"])
            value = None
        if value is None or not close(value, r["answer_value"]):
            issues["answer_value_mismatch"].append(r["id"])
        if r["operation"] == "ratio" and r.get("unit"):
            issues["ratio_has_answer_unit"].append(r["id"])
        if r["operation"] == "difference" and all(e.get("unit") == "%" for e in r["evidence"]) and r.get("unit") != "pp":
            issues["pct_diff_not_pp"].append(r["id"])
        if r["operation"] in ("sum", "average", "difference"):
            units = {e.get("unit", "") for e in r["evidence"]}
            if len(units) > 1:
                issues["mixed_evidence_units"].append(r["id"])
            if len(units) == 1 and next(iter(units)) and r.get("unit") != next(iter(units)):
                if not (r["operation"] == "difference" and next(iter(units)) == "%" and r.get("unit") == "pp"):
                    issues["answer_unit_mismatch"].append(r["id"])
        if r.get("unit") in ("%", "pp") and not str(r["answer"]).endswith(r["unit"]):
            issues["answer_string_missing_unit"].append(r["id"])
    issues["duplicate_ids"] = [k for k, n in Counter(x["id"] for x in rows).items() if n > 1]
    issues["duplicate_questions"] = [k for k, n in Counter(x["question"] for x in rows).items() if n > 1]
    return {k: v for k, v in issues.items()}


def leakage(rows):
    h = [json.loads(line) for line in open(H_ALLOC) if line.strip()]
    h_parents = {r["parent_chart_id"] for r in h}
    h_tables = {r["table_sha256"] for r in h}
    clean_parents = {r["parent_chart_id"] for r in rows}
    clean_tables = {r["table_sha256"] for r in rows}
    out = {
        "H_parent_overlap": sorted(clean_parents & h_parents),
        "H_table_overlap": sorted(clean_tables & h_tables),
        "eval_image_overlap": {},
    }
    for name, path in EVAL_FILES.items():
        hashes = set()
        for line in open(path):
            if not line.strip():
                continue
            x = json.loads(line)
            if x.get("image_sha256"):
                hashes.add(x["image_sha256"])
        out["eval_image_overlap"][name] = sorted(clean_parents & hashes)
    return out


def main():
    rows = [json.loads(line) for line in open(SRC) if line.strip()]
    excl = list(csv.DictReader(open(EXCLUDE, encoding="utf-8-sig")))
    excl_ids = {r["id"] for r in excl}
    excl_parents = {r["parent_chart_id"] for r in excl}
    by_id = {r["id"]: r for r in rows}
    missing = sorted(excl_ids - set(by_id))
    if missing:
        raise SystemExit(f"excluded ids missing: {missing}")
    parent_rows = [r for r in rows if r["parent_chart_id"] in excl_parents]
    if {r["id"] for r in parent_rows} != excl_ids:
        raise SystemExit("exclude IDs and parent rows do not match")
    final = [r for r in rows if r["id"] not in excl_ids]
    if len(final) != 1948 or len({r["parent_chart_id"] for r in final}) != 985:
        raise SystemExit(f"unexpected final counts {len(final)} / {len({r['parent_chart_id'] for r in final})}")

    alloc = [json.loads(line) for line in open(ALLOC) if line.strip()]
    expanded = [json.loads(line) for line in open(EXPANDED) if line.strip()]
    h_parents = {r["parent_chart_id"] for r in alloc if r["pool"] == "H"}
    n_parents = {r["parent_chart_id"] for r in alloc if r["pool"] == "N"}
    s_parents = {r["parent_chart_id"] for r in expanded if r["pool"] == "S"}
    parents = {r["parent_chart_id"] for r in final}
    checks = {
        "n_1948": len(final) == 1948,
        "parents_985": len(parents) == 985,
        "removed_52": len(rows) - len(final) == 52,
        "only_S_parents": parents <= s_parents,
        "no_H_parents": not (parents & h_parents),
        "no_N_parents": not (parents & n_parents),
        "no_duplicate_ids": len({r["id"] for r in final}) == len(final),
    }
    issues = audit_rows(final)
    leak = leakage(final)
    checks["no_H_table_overlap"] = not leak["H_table_overlap"]
    checks["no_eval_image_overlap"] = all(not v for v in leak["eval_image_overlap"].values())
    checks["no_expression_or_answer_errors"] = not issues.get("expression_error") and not issues.get("answer_value_mismatch")
    checks["no_ratio_unit_errors"] = not issues.get("ratio_has_answer_unit")
    checks["no_pct_diff_errors"] = not issues.get("pct_diff_not_pp")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DELETION, "w", newline="") as f:
        fields = ["id", "parent_chart_id", "image", "operation", "chart_type", "reason", "action"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in excl:
            w.writerow({k: r.get(k, "") for k in fields})

    before = distribution(rows)
    after = distribution(final)
    dist = {"before": before, "after": after, "removed": {"n": len(excl), "parents": len(excl_parents), "reasons": dict(Counter(r["reason"] for r in excl))}}
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "v4/build_clean_final.py",
        "source": str(SRC),
        "source_sha256": sha256_file(SRC),
        "exclude": str(EXCLUDE),
        "exclude_sha256": sha256_file(EXCLUDE),
        "final": str(OUT),
        "final_sha256": sha256_file(OUT),
        "deletion": str(DELETION),
        "deletion_sha256": sha256_file(DELETION),
        "before": before,
        "after": after,
        "removed": dist["removed"],
        "checks": checks,
        "issues": {k: len(v) for k, v in issues.items()},
        "leakage": leak,
        "passed": all(checks.values()),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    DIST.write_text(json.dumps(dist, ensure_ascii=False, indent=2))
    PROTOCOL.write_text(
        "# clean_final QC protocol\n\n"
        "- clean_final is derived from clean_v2 by excluding 52 pre-flagged samples (26 parents); no new samples are generated.\n"
        "- Final size: 1,948 questions / 985 parents. All parents remain in the S pool; H/N and H table overlaps are zero.\n"
        "- Original blind audit v2 is preserved unchanged. It remains 0/100 and is **not** a 95% human-audit pass.\n"
        "- Formal training is not started. Smoke training is allowed only for engineering checks.\n"
        "- Full training remains gated by the preserved audit_v2 gate.\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
