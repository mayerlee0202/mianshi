#!/usr/bin/env python3
import csv
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from run_inference import parse_final_numeric, relaxed_correct  # noqa: E402
from scoring import answer_correct, strict_joint, unit_aware_correct  # noqa: E402

OUT = ROOT / "v4/reports/prompt_baseline"


def summarize(rows):
    n = len(rows)
    if not n:
        return {}
    def rate(key):
        return sum(1 for r in rows if r[key]) / n
    format_vals = [r["format_compliant"] for r in rows if r["format_compliant"] is not None]
    return {
        "n": n,
        "official_relaxed_accuracy": rate("official_relaxed_correct"),
        "answer_accuracy": rate("answer_correct"),
        "unit_aware_accuracy": rate("unit_aware_correct"),
        "strict_joint_accuracy": rate("strict_joint_correct"),
        "format_compliance_rate": (sum(1 for x in format_vals if x) / len(format_vals)) if format_vals else None,
        "truncation_rate": rate("truncated"),
        "unit_review_rate": rate("unit_review"),
        "official_correct": sum(1 for r in rows if r["official_relaxed_correct"]),
        "answer_correct": sum(1 for r in rows if r["answer_correct"]),
        "unit_aware_correct": sum(1 for r in rows if r["unit_aware_correct"]),
        "strict_joint_correct": sum(1 for r in rows if r["strict_joint_correct"]),
        "unit_notes": dict(Counter(r["unit_note"] for r in rows if r["unit_review"])),
        "by_chart_type": {
            ct: {
                "n": len([r for r in rows if r["chart_type"] == ct]),
                "answer_accuracy": sum(1 for r in rows if r["chart_type"] == ct and r["answer_correct"]) / max(1, len([r for r in rows if r["chart_type"] == ct])),
                "strict_joint_accuracy": sum(1 for r in rows if r["chart_type"] == ct and r["strict_joint_correct"]) / max(1, len([r for r in rows if r["chart_type"] == ct])),
            }
            for ct in sorted({r["chart_type"] for r in rows})
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for split, pattern in [("dev_300", "dev_300_*"), ("val_selection", "val_300_*")]:
        result = {"split": split, "runs": {}, "rows": []}
        for d in sorted(glob.glob(str(ROOT / "v4/predictions" / pattern))):
            pred_path = Path(d) / "predictions.jsonl"
            if not pred_path.exists():
                continue
            name = Path(d).name
            parts = name.split("_")
            model, prompt = parts[-2], parts[-1]
            rows = [json.loads(line) for line in open(pred_path) if line.strip()]
            out_rows = []
            for r in rows:
                if r.get("error"):
                    continue
                raw = r.get("raw_output") or ""
                official_parsed = parse_final_numeric(raw)
                official_ok = relaxed_correct(r["gold"], official_parsed)
                strict_pred = r.get("strict_parsed_answer") or ""
                answer_text = strict_pred if strict_pred else official_parsed
                answer_ok = answer_correct(r["gold"], answer_text)
                unit_ok, unit_note, unit_review = unit_aware_correct(r["gold"], answer_text, r.get("question", ""))
                joint_ok = strict_joint(unit_ok, r.get("format_compliant"), r.get("truncated"))
                out_rows.append(
                    {
                        "id": r["id"],
                        "model": model,
                        "prompt": prompt,
                        "gold": r["gold"],
                        "raw_output": raw,
                        "official_parsed_answer": official_parsed,
                        "strict_parsed_answer": strict_pred,
                        "answer_text": answer_text,
                        "chart_type": r.get("chart_type"),
                        "official_relaxed_correct": bool(official_ok),
                        "answer_correct": bool(answer_ok),
                        "unit_aware_correct": bool(unit_ok),
                        "strict_joint_correct": bool(joint_ok),
                        "unit_note": unit_note,
                        "unit_review": bool(unit_review),
                        "format_compliant": r.get("format_compliant"),
                        "truncated": r.get("truncated"),
                        "parse_failure_reason": r.get("parse_failure_reason"),
                    }
                )
            key = f"{model}_{prompt}"
            result["runs"][key] = summarize(out_rows)
            result["rows"].extend(out_rows)
            with open(OUT / f"{split}_{key}_rescored.jsonl", "w") as f:
                for x in out_rows:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
        (OUT / f"{split}_v2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        fields = [
            "split", "model", "prompt", "n",
            "official_relaxed_accuracy", "answer_accuracy", "unit_aware_accuracy", "strict_joint_accuracy",
            "official_correct", "answer_correct", "unit_aware_correct", "strict_joint_correct",
            "format_compliance_rate", "truncation_rate", "unit_review_rate",
        ]
        with open(OUT / f"{split}_v2.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for key, m in sorted(result["runs"].items()):
                model, prompt = key.rsplit("_", 1)
                w.writerow({"split": split, "model": model, "prompt": prompt, **{k: m.get(k) for k in fields if k not in ("split", "model", "prompt")}})
        print(split, json.dumps({k: {x: (round(v[x], 4) if isinstance(v[x], float) else v[x]) for x in ["n", "official_relaxed_accuracy", "answer_accuracy", "unit_aware_accuracy", "strict_joint_accuracy", "format_compliance_rate"]} for k, v in result["runs"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
