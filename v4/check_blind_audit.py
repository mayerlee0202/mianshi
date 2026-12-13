#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
CSV_PATH = ROOT / "v4/audit/blind_review.csv"
OUT = ROOT / "v4/audit/blind_gate.json"
FIELDS = ["readable", "entity_ok", "unit_ok", "operation_ok", "answer_ok"]
TRUE = {"1", "true", "yes", "y", "pass", "ok"}
FALSE = {"0", "false", "no", "n", "fail", "bad"}


def parse_bool(x):
    s = str(x or "").strip().lower()
    if s in TRUE:
        return True
    if s in FALSE:
        return False
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV_PATH))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    csv_path = Path(args.csv)
    out_path = Path(args.out)
    rows = list(csv.DictReader(open(csv_path)))
    reviewed = []
    incomplete = []
    missing_my_answer = []
    for r in rows:
        vals = {k: parse_bool(r.get(k)) for k in FIELDS}
        if not str(r.get("my_answer", "")).strip():
            missing_my_answer.append(r["id"])
        if any(v is None for v in vals.values()):
            incomplete.append(r["id"])
            continue
        passed = all(vals.values())
        reviewed.append({"id": r["id"], "chart_type": r.get("chart_type"), **vals, "pass": passed})

    n = len(reviewed)
    n_pass = sum(1 for r in reviewed if r["pass"])
    rate = n_pass / n if n else None
    gate = n == 100 and not incomplete and not missing_my_answer and rate is not None and rate >= 0.95
    by_type = {}
    for r in reviewed:
        by_type.setdefault(r["chart_type"], []).append(r["pass"])
    out = {
        "csv": str(csv_path),
        "n_rows": len(rows),
        "n_reviewed": n,
        "n_incomplete": len(incomplete),
        "incomplete_ids": incomplete,
        "n_with_my_answer": n - len(missing_my_answer),
        "missing_my_answer": missing_my_answer,
        "n_pass": n_pass,
        "pass_rate": rate,
        "by_chart_type": {k: {"n": len(v), "pass": sum(v)} for k, v in sorted(by_type.items())},
        "gate": "PASS" if gate else "FAIL",
        "criteria": FIELDS,
        "requirements": "100 rows complete; every row has my_answer and five booleans; >=95% all-five pass; no systematic error left",
        "notes": "This script only checks the filled review; it does not judge chart correctness.",
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
