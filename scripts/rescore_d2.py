#!/usr/bin/env python3
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from run_inference import parse_final_numeric, parse_strict_output, relaxed_correct, norm_text  # noqa: E402
from scoring import answer_correct, strict_joint, unit_aware_correct  # noqa: E402

RUNS = {
    "D2_evidence_E0": ROOT / "v3/runs/D2_evidence_E0",
    "D2_evidence_E4": ROOT / "v3/runs/D2_evidence_E4",
    "D2_expression_E0": ROOT / "v3/runs/D2_expression_E0",
    "D2_expression_E4": ROOT / "v3/runs/D2_expression_E4",
}
OUT = ROOT / "v4/reports/d2_rescore"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    changed = []
    unit_rows = []
    table = []
    for name, run_dir in RUNS.items():
        cfg = json.loads((run_dir / "run_config.json").read_text())
        max_new = int(cfg.get("max_new_tokens", 512))
        rows = [json.loads(line) for line in open(run_dir / "predictions.jsonl") if line.strip()]
        require_expr = "expression" in name
        strict_rows = []
        for r in rows:
            out = parse_strict_output(
                r.get("raw_output") or "",
                require_answer_tag=True,
                require_evidence=True,
                require_expression=require_expr,
                output_tokens=r.get("output_tokens"),
                max_new_tokens=max_new,
                ended_with_eos=None,
            )
            strict_pred = out["strict_parsed_answer"]
            strict_relaxed = relaxed_correct(r["gold"], strict_pred) if strict_pred else False
            strict_exact = norm_text(r["gold"]) == norm_text(strict_pred) if strict_pred else False
            answer_text = strict_pred if strict_pred else parse_final_numeric(r.get("raw_output") or "")
            answer_ok = answer_correct(r["gold"], answer_text)
            unit_ok, unit_note, unit_review = unit_aware_correct(r["gold"], answer_text, r.get("question", ""))
            joint_ok = strict_joint(unit_ok, out["format_compliant"], out["truncated"])
            row = {
                "run": name,
                "id": r["id"],
                "gold": r["gold"],
                "question": r.get("question", ""),
                "image": r.get("image", ""),
                "chart_type": r.get("chart_type", ""),
                "raw_output": r.get("raw_output"),
                "old_parsed_answer": r.get("parsed_answer"),
                "old_relaxed_correct": bool(r.get("relaxed_correct")),
                "strict_parsed_answer": strict_pred,
                "strict_relaxed_correct": bool(strict_relaxed),
                "strict_exact_match": bool(strict_exact),
                "answer_text": answer_text,
                "answer_correct": bool(answer_ok),
                "unit_aware_correct": bool(unit_ok),
                "unit_note": unit_note,
                "unit_review": bool(unit_review),
                "unit_recommendation": (
                    "accept_unit_variant_pending_image_check"
                    if unit_note.startswith("implicit_")
                    else "reject_prediction"
                    if unit_note == "unit_mismatch"
                    else "manual_scale_check"
                ),
                "strict_joint_correct": bool(joint_ok),
                "answer_tag_present": out["answer_tag_present"],
                "answer_tag_complete": out["answer_tag_complete"],
                "evidence_present": out["evidence_present"],
                "evidence_complete": out["evidence_complete"],
                "expression_present": out["expression_present"],
                "expression_complete": out["expression_complete"],
                "format_compliant": out["format_compliant"],
                "truncated": out["truncated"],
                "parse_failure_reason": out["parse_failure_reason"],
                "output_tokens": r.get("output_tokens"),
            }
            strict_rows.append(row)
            if row["unit_review"]:
                unit_rows.append(row)
            if row["old_relaxed_correct"] != row["strict_relaxed_correct"]:
                changed.append(row)
        n = len(strict_rows)
        entry = {
            "n": n,
            "old_relaxed_accuracy": sum(r["old_relaxed_correct"] for r in strict_rows) / n,
            "strict_relaxed_accuracy": sum(r["strict_relaxed_correct"] for r in strict_rows) / n,
            "answer_accuracy": sum(r["answer_correct"] for r in strict_rows) / n,
            "unit_aware_accuracy": sum(r["unit_aware_correct"] for r in strict_rows) / n,
            "strict_joint_accuracy": sum(r["strict_joint_correct"] for r in strict_rows) / n,
            "unit_review_rate": sum(r["unit_review"] for r in strict_rows) / n,
            "old_correct": sum(r["old_relaxed_correct"] for r in strict_rows),
            "strict_correct": sum(r["strict_relaxed_correct"] for r in strict_rows),
            "answer_correct": sum(r["answer_correct"] for r in strict_rows),
            "unit_aware_correct": sum(r["unit_aware_correct"] for r in strict_rows),
            "strict_joint_correct": sum(r["strict_joint_correct"] for r in strict_rows),
            "answer_tag_present_rate": sum(r["answer_tag_present"] for r in strict_rows) / n,
            "format_compliance_rate": sum(1 for r in strict_rows if r["format_compliant"]) / n,
            "evidence_complete_rate": sum(r["evidence_complete"] for r in strict_rows) / n,
            "expression_complete_rate": sum(r["expression_complete"] for r in strict_rows) / n,
            "truncation_rate": sum(r["truncated"] for r in strict_rows) / n,
            "parse_failure_rate": sum(1 for r in strict_rows if r["parse_failure_reason"]) / n,
            "failure_reasons": dict(Counter(r["parse_failure_reason"] for r in strict_rows if r["parse_failure_reason"])),
            "unit_notes": dict(Counter(r["unit_note"] for r in strict_rows if r["unit_review"])),
        }
        summary[name] = entry
        table.append({"run": name, **entry})
        with open(OUT / f"{name}_rescored.jsonl", "w") as f:
            for row in strict_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(OUT / "changed_samples.jsonl", "w") as f:
        for row in changed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(OUT / "unit_review.csv", "w", newline="") as f:
        fields = ["run", "id", "chart_type", "image", "question", "gold", "answer_text", "unit_note", "unit_recommendation", "decision", "review_reason", "unit_aware_correct", "answer_correct", "format_compliant", "strict_joint_correct", "raw_output"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in unit_rows:
            x = {k: row.get(k, "") for k in fields}
            x["decision"] = ""
            x["review_reason"] = ""
            w.writerow(x)
    with open(OUT / "summary.json", "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(timespec="seconds"), "runs": summary}, f, ensure_ascii=False, indent=2)
    with open(OUT / "summary.csv", "w", newline="") as f:
        fields = ["run", "n", "old_correct", "strict_correct", "answer_correct", "unit_aware_correct", "strict_joint_correct", "old_relaxed_accuracy", "strict_relaxed_accuracy", "answer_accuracy", "unit_aware_accuracy", "strict_joint_accuracy", "unit_review_rate", "format_compliance_rate", "evidence_complete_rate", "expression_complete_rate", "truncation_rate", "parse_failure_rate"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in table:
            w.writerow({k: row[k] for k in fields})
    print(json.dumps({"summary": summary, "changed": len(changed), "out": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
