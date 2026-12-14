#!/usr/bin/env python3
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402

METRICS = [
    "answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy",
    "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_f1",
    "operation_type_accuracy", "direction_aware_operation_accuracy",
    "expression_exact_match", "execution_accuracy", "execution_consistency",
    "format_validity",
]


def load_source(path):
    return {r["id"]: r for r in (json.loads(line) for line in open(path) if line.strip())}


def aggregate(rows):
    n = len(rows)
    out = {"n": n}
    for k in METRICS:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
        out[f"n_{k}"] = len(vals)
    out["answer_tag_rate"] = out.get("answer_tag_valid")
    out["fallback_rate"] = out.get("answer_fallback")
    out["by_source"] = {}
    for source in sorted({r.get("source", "") for r in rows}):
        rs = [r for r in rows if r.get("source", "") == source]
        out["by_source"][source] = {
            "n": len(rs),
            "answer_accuracy": sum(1 for r in rs if r["answer_accuracy"]) / len(rs),
            "content_answer_accuracy": sum(1 for r in rs if r["content_answer_accuracy"]) / len(rs),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--prompt", required=True, choices=["P0", "P1", "P2"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    source = load_source(args.source)
    rows = []
    missing = []
    for line in open(args.predictions):
        if not line.strip():
            continue
        p = json.loads(line)
        gold = source.get(p.get("id"))
        if gold is None:
            missing.append(p.get("id"))
            continue
        m = evaluate(p.get("raw_output") or "", gold, prompt=args.prompt)
        rows.append({
            "id": p["id"], "source": gold.get("source", ""),
            "chart_type": gold.get("chart_type", ""), **m,
        })
    report = {
        "predictions": args.predictions,
        "source": args.source,
        "prompt": args.prompt,
        "n_predictions": len(rows),
        "missing_ids": missing,
        "metrics": aggregate(rows),
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
