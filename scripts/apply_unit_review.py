#!/usr/bin/env python3
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
DIR = ROOT / "v4/reports/d2_rescore"
REVIEW = DIR / "unit_review.csv"
OUT_JSON = DIR / "summary_reviewed.json"
OUT_CSV = DIR / "summary_reviewed.csv"
OUT_DECISIONS = DIR / "unit_review_applied.json"

RUNS = ["D2_evidence_E0", "D2_evidence_E4", "D2_expression_E0", "D2_expression_E4"]


def main():
    review_rows = list(csv.DictReader(open(REVIEW)))
    decisions = {}
    for r in review_rows:
        d = (r.get("decision") or "").strip().lower()
        if d not in ("accept", "reject", "escalate"):
            raise SystemExit(f"invalid decision for {r['run']} {r['id']}: {d!r}")
        decisions[(r["run"], r["id"])] = {
            "decision": d,
            "reason": (r.get("review_reason") or "").strip(),
        }

    summary = {}
    for run in RUNS:
        path = DIR / f"{run}_rescored.jsonl"
        rows = [json.loads(line) for line in open(path) if line.strip()]
        for row in rows:
            key = (run, row["id"])
            rec = decisions.get(key)
            if rec is None:
                row["review_decision"] = None
                row["review_reason"] = ""
                row["excluded"] = False
                continue
            row["review_decision"] = rec["decision"]
            row["review_reason"] = rec["reason"]
            row["excluded"] = rec["decision"] == "escalate"
            if rec["decision"] == "reject":
                row["answer_correct"] = False
                row["unit_aware_correct"] = False
                row["strict_joint_correct"] = False
        with open(DIR / f"{run}_reviewed.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        scored = [r for r in rows if not r.get("excluded")]
        n = len(scored)
        def rate(key):
            return sum(1 for r in scored if r.get(key)) / n if n else None
        format_vals = [r["format_compliant"] for r in scored if r.get("format_compliant") is not None]
        summary[run] = {
            "n_total": len(rows),
            "n_scored": n,
            "n_excluded": len(rows) - n,
            "excluded_ids": [r["id"] for r in rows if r.get("excluded")],
            "official_relaxed_accuracy": rate("old_relaxed_correct"),
            "answer_accuracy": rate("answer_correct"),
            "unit_aware_accuracy": rate("unit_aware_correct"),
            "strict_joint_accuracy": rate("strict_joint_correct"),
            "format_compliance_rate": (sum(1 for x in format_vals if x) / len(format_vals)) if format_vals else None,
            "answer_correct": sum(1 for r in scored if r.get("answer_correct")),
            "unit_aware_correct": sum(1 for r in scored if r.get("unit_aware_correct")),
            "strict_joint_correct": sum(1 for r in scored if r.get("strict_joint_correct")),
            "review_decisions": dict(Counter(r.get("review_decision") or "none" for r in rows)),
        }

    OUT_JSON.write_text(json.dumps({"runs": summary}, ensure_ascii=False, indent=2))
    fields = ["run", "n_total", "n_scored", "n_excluded", "answer_correct", "unit_aware_correct", "strict_joint_correct", "official_relaxed_accuracy", "answer_accuracy", "unit_aware_accuracy", "strict_joint_accuracy", "format_compliance_rate"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for run, m in summary.items():
            w.writerow({"run": run, **{k: m[k] for k in fields if k != "run"}})
    OUT_DECISIONS.write_text(json.dumps({
        "n_reviewed": len(review_rows),
        "decisions": dict(Counter(r["decision"].strip().lower() for r in review_rows)),
        "escalated": [{"run": r["run"], "id": r["id"], "reason": r["review_reason"]} for r in review_rows if r["decision"].strip().lower() == "escalate"],
        "rejected": [{"run": r["run"], "id": r["id"], "reason": r["review_reason"]} for r in review_rows if r["decision"].strip().lower() == "reject"],
    }, ensure_ascii=False, indent=2))
    print(json.dumps({"summary": summary, "decisions": dict(Counter(r["decision"].strip().lower() for r in review_rows))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
