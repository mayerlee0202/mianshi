#!/usr/bin/env python3
"""Prepared final-evaluation scorer.

Final test datasets are guarded behind --allow-final. During D6 preparation only
the dev_300 branch is functional-tested; no final test question/answer is read.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402
from run_chartqapro_eval import evaluate_predictions_chartqapro  # noqa: E402

DATASETS = {
    "dev_300": {"protocol": "chartqa", "source": "v4/manifests/v3/dev_300_P0.jsonl"},
    "clean": {"protocol": "chartqa", "source": "data/processed/test_eval/test_clean.jsonl", "final": True},
    "official": {"protocol": "chartqa", "source": "data/processed/test_eval/test_official.jsonl", "final": True},
    "chartqapro_holdout": {"protocol": "chartqapro", "source": "data/processed/chartqapro_holdout/holdout_300.jsonl", "final": True},
}


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def aggregate(rows):
    out = {"n": len(rows)}
    keys = ["answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_precision", "evidence_recall", "evidence_f1", "operation_type_accuracy", "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy", "execution_consistency", "format_validity"]
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
    return out


def chartqa_eval(dataset, predictions_path, source_path):
    source = {r["id"]: r for r in load_jsonl(source_path)}
    preds = load_jsonl(predictions_path)
    rows = []
    for p in preds:
        g = source.get(p["id"])
        if g is None:
            continue
        m = evaluate(p.get("raw_output") or "", g, prompt="P0")
        ev = p.get("evidence") or g.get("operation") or ""
        rows.append({"id": p["id"], "model": p.get("experiment"), "source": g.get("source", "unknown"), "chart_type": g.get("chart_type", "unknown"), "operation": ev or g.get("operation") or "unknown", **m})
    groups = {}
    for field in ["source", "chart_type", "operation"]:
        by = defaultdict(list)
        for r in rows: by[str(r.get(field) or "unknown")].append(r)
        groups[field] = {k: aggregate(v) for k, v in sorted(by.items())}
    return {"dataset": dataset, "protocol": "chartqa_P0", "n": len(rows), "overall": aggregate(rows), "by_source": groups["source"], "by_chart_type": groups["chart_type"], "by_operation": groups["operation"]}


def qpro_eval(dataset, predictions_path, source_path):
    source = {r["id"]: r for r in load_jsonl(source_path)}
    preds = load_jsonl(predictions_path)
    official = []
    for p in preds:
        s = source.get(p["id"])
        if s is None: continue
        pred = p.get("prediction", p.get("raw_output", ""))
        official.append({"Answer": s["answers"], "Question Type": s["question_type"], "Year": s["year"], "prediction": pred})
    metrics, per_split = evaluate_predictions_chartqapro(official) if official else ({}, {})
    return {"dataset": dataset, "protocol": "chartqapro_official", "n": len(official), "overall": {"n": len(official), "overall_score": metrics.get("Overall")}, "by_question_type": {k: {"n": len(v), "score": sum(v)/len(v) if v else None} for k, v in per_split.items()}, "by_source": {}, "by_chart_type": {}, "by_operation": {"question_type": {k: {"n": len(v), "score": sum(v)/len(v) if v else None} for k, v in per_split.items()}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-final", action="store_true")
    args = ap.parse_args()
    spec = DATASETS[args.dataset]
    if spec.get("final") and not args.allow_final:
        raise SystemExit("Refusing to read a final test dataset without --allow-final")
    source = Path(args.source) if args.source else ROOT / spec["source"]
    if spec["protocol"] == "chartqa":
        result = chartqa_eval(args.dataset, args.predictions, source)
    else:
        result = qpro_eval(args.dataset, args.predictions, source)
    result["predictions"] = args.predictions
    result["source"] = str(source)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dataset": args.dataset, "n": result["n"], "overall": result["overall"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
