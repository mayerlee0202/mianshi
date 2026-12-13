#!/usr/bin/env python3
import csv
import importlib.util
import json
import os
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

V3 = Path("/mnt/hdd/lhy/mianshi/v3")
DATA = V3 / "data" / "synthesis_2000" / "synthesis_2000.jsonl"
OUT_DIR = V3 / "data" / "synthesis_2000"
SEED = 42
TARGET = {"bar": 70, "line": 15, "pie": 15}

PILOT = Path("/mnt/hdd/lhy/mianshi/scripts/build_v3_synthesis_pilot.py")
spec = importlib.util.spec_from_file_location("pilotgen", PILOT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def main():
    rows = [json.loads(line) for line in open(DATA) if line.strip()]
    by_type = {}
    for r in rows:
        by_type.setdefault(r["chart_type"], []).append(r)
    rng = random.Random(SEED)
    selected = []
    used = set()
    for op in ["difference", "ratio", "sum", "average"]:
        pool = [r for r in rows if r["operation"] == op]
        by_parent = {}
        for r in pool:
            by_parent.setdefault(r["parent_chart_id"], r)
        items = list(by_parent.values())
        nonbar = [r for r in items if r["chart_type"] != "bar"]
        bar = [r for r in items if r["chart_type"] == "bar"]
        rng.shuffle(nonbar)
        rng.shuffle(bar)
        take = nonbar[: min(5, len(nonbar))]
        need = 25 - len(take)
        if len(bar) < need:
            take += bar
        else:
            take += rng.sample(bar, need)
        if len(take) < 25:
            rest = [r for r in items if r not in take]
            take += rest[: 25 - len(take)]
        for r in take:
            if r["parent_chart_id"] not in used:
                selected.append(r)
                used.add(r["parent_chart_id"])
    if len(selected) < 100:
        used = {r["parent_chart_id"] for r in selected}
        rest = [r for r in rows if r["parent_chart_id"] not in used]
        rng.shuffle(rest)
        for r in rest:
            if len(selected) >= 100:
                break
            selected.append(r)
            used.add(r["parent_chart_id"])
    selected = selected[:100]

    qtexts = Counter()
    results = []
    for r in selected:
        table_path = mod.DATA_ROOT / r["table_path"]
        cells = mod.read_cells(table_path) or []
        ann = mod.chart_annotation(r["chart_id"])
        image_path = mod.DATA_ROOT / r["image"]
        text = mod.ocr_text(image_path)
        evidence_ok = True
        for e in r["evidence"]:
            if not any(abs(c["value"] - e["value"]) <= 1e-6 * max(1.0, abs(e["value"])) for c in cells):
                evidence_ok = False
        try:
            expr_ok = mod.verify(r["expression"], r["evidence"], r["answer_value"])
        except Exception:
            expr_ok = False
        ocr_ok = bool(text) and all(mod.value_visible(e["value"], text) for e in r["evidence"])
        ann_ok = mod.annotation_consistent(cells, ann)
        q = r["question"]
        labels = [e.get("category", "") for e in r["evidence"]] + [e.get("series", "") for e in r["evidence"]]
        grammar_ok = (
            not re.search(r"\bin\s+in\b", q.lower())
            and not re.search(r"\bnan\b", q.lower())
            and len(set(str(x) for x in labels)) >= 2
            and not any(str(x).lower() in ("nan", "none", "null") for x in labels)
        )
        unit = r["evidence"][0].get("unit", "")
        if r["operation"] == "ratio":
            unit_ok = True
        elif r["operation"] == "difference" and unit == "%":
            unit_ok = r["answer"].endswith("pp")
        elif unit == "%":
            unit_ok = r["answer"].endswith("%")
        elif unit in ("billion", "million", "thousand"):
            unit_ok = unit in r["answer"]
        else:
            unit_ok = True
        qtexts[(r["parent_chart_id"], q)] += 1
        results.append(
            {
                "id": r["id"],
                "parent_chart_id": r["parent_chart_id"],
                "chart_type": r["chart_type"],
                "operation": r["operation"],
                "question": q,
                "answer": r["answer"],
                "evidence_json": json.dumps(r["evidence"], ensure_ascii=False),
                "expression": r["expression"],
                "image": r["image"],
                "table_path": r["table_path"],
                "evidence_in_table": "yes" if evidence_ok else "no",
                "expression_ok": "yes" if expr_ok else "no",
                "annotation_ok": "yes" if ann_ok else "no",
                "ocr_visible": "yes" if ocr_ok else "no",
                "grammar_ok": "yes" if grammar_ok else "no",
                "unit_ok": "yes" if unit_ok else "no",
                "question_unique": "pending",
                "manual_pass": "",
                "notes": "",
            }
        )

    for r in results:
        r["question_unique"] = "yes" if qtexts[(r["parent_chart_id"], r["question"])] == 1 else "no"
        checks = [r[k] == "yes" for k in ["evidence_in_table", "expression_ok", "annotation_ok", "ocr_visible", "grammar_ok", "unit_ok", "question_unique"]]
        r["auto_pass"] = "yes" if all(checks) else "no"

    path = OUT_DIR / "audit_100.csv"
    if path.exists():
        os.chmod(path, 0o644)
    fields = list(results[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    auto_passed = sum(1 for r in results if r["auto_pass"] == "yes")
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/audit_v3_synthesis_100.py",
        "n": len(results),
        "auto_passed": auto_passed,
        "auto_pass_rate": auto_passed / len(results) if results else 0,
        "by_chart_type": dict(Counter(r["chart_type"] for r in results)),
        "by_operation": dict(Counter(r["operation"] for r in results)),
        "failed_ids": [r["id"] for r in results if r["auto_pass"] == "no"],
        "criteria": {
            "evidence_in_table": sum(1 for r in results if r["evidence_in_table"] == "yes"),
            "expression_ok": sum(1 for r in results if r["expression_ok"] == "yes"),
            "annotation_ok": sum(1 for r in results if r["annotation_ok"] == "yes"),
            "ocr_visible": sum(1 for r in results if r["ocr_visible"] == "yes"),
            "grammar_ok": sum(1 for r in results if r["grammar_ok"] == "yes"),
            "unit_ok": sum(1 for r in results if r["unit_ok"] == "yes"),
            "question_unique": sum(1 for r in results if r["question_unique"] == "yes"),
        },
        "files": {"audit_csv": str(path)},
        "notes": [
            "automatic audit over 100 stratified samples",
            "manual image spot-check is still required before G0 can pass",
        ],
    }
    report_path = OUT_DIR / "audit_100_report.json"
    if report_path.exists():
        os.chmod(report_path, 0o644)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
