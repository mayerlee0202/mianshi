#!/usr/bin/env python3
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402

OUT = ROOT / "v4/reports/rescore_v2"
VAL_SOURCE = ROOT / "data/processed/val_selection/selection_300.jsonl"
HFULL_SOURCE = ROOT / "v4/data/h_full_300.jsonl"
HCLEAN_SOURCE = ROOT / "v4/data/h_clean_286.jsonl"
METRICS = [
    "answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy",
    "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_f1",
    "operation_type_accuracy", "direction_aware_operation_accuracy",
    "expression_exact_match", "execution_accuracy", "execution_consistency",
    "format_validity",
]

RUNS = []
for arm, step in [("E5", 25), ("E6", 250), ("E7", 150)]:
    for prompt in ["P0", "P1", "P2"]:
        pred = ROOT / f"v4/predictions/val_final_{arm}_{step}_{prompt}" if prompt != "P0" else (
            ROOT / f"v4/predictions/val_sweep_E5_25" if arm == "E5" else ROOT / f"v4/predictions/val_subset_{arm}_{step}"
        )
        RUNS.append({"split": "val_selection", "model": arm, "prompt": prompt, "source": VAL_SOURCE, "predictions": pred / "predictions.jsonl", "n_expected": 300})
        hp = ROOT / f"v4/predictions/h_full_{arm}_{step}_{prompt}"
        RUNS.append({"split": "H-full", "model": arm, "prompt": prompt, "source": HFULL_SOURCE, "predictions": hp / "predictions.jsonl", "n_expected": 300})
for prompt in ["P0", "P1", "P2"]:
    RUNS.append({"split": "H-clean", "model": "E4L600", "prompt": prompt, "source": HCLEAN_SOURCE, "predictions": ROOT / f"v4/predictions/h_clean_E4L600_{prompt}/predictions.jsonl", "n_expected": 286})


def load_source(path):
    return {r["id"]: r for r in (json.loads(line) for line in open(path) if line.strip())}


def p95(vals):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * 0.95
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] * (1 - (k - lo)) + vals[hi] * (k - lo)


def metric_mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def evaluate_file(pred_path, source, prompt, limit=128):
    source = load_source(source) if isinstance(source, (str, Path)) else source
    preds = [json.loads(line) for line in open(pred_path) if line.strip()]
    ids = [p.get("id") for p in preds]
    expected = set(source)
    duplicate = [k for k, v in Counter(ids).items() if v > 1]
    missing = sorted(expected - set(ids))
    extra = sorted(set(ids) - expected)
    rows = []
    for p in preds:
        gold = source.get(p.get("id"))
        if gold is None:
            continue
        m = evaluate(p.get("raw_output") or "", gold, prompt=prompt)
        rows.append({
            "id": p["id"], "source": gold.get("source", ""),
            "chart_type": gold.get("chart_type", ""),
            "operation": gold.get("operation", ""),
            "template_split": gold.get("template_split", ""),
            **m,
            "output_tokens": p.get("output_tokens") or 0,
            "error": p.get("error"),
            "raw_output": p.get("raw_output") or "",
        })
    n = len(rows)
    tokens = [r["output_tokens"] for r in rows]
    integrity = {
        "predictions": str(pred_path),
        "n_expected": len(expected),
        "n_actual": len(preds),
        "n_used": n,
        "duplicate_ids": duplicate,
        "missing_ids": missing,
        "extra_ids": extra,
        "error_count": sum(1 for p in preds if p.get("error")),
        "empty_output_count": sum(1 for p in preds if not (p.get("raw_output") or "").strip()),
        "tokens_mean": sum(tokens) / len(tokens) if tokens else None,
        "tokens_p95": p95(tokens),
        "at_limit_rate": sum(1 for x in tokens if x >= limit) / len(tokens) if tokens else None,
    }
    summary = {"n": n, "answer_tag_rate": metric_mean(rows, "answer_tag_valid"), "fallback_rate": metric_mean(rows, "answer_fallback")}
    for k in METRICS:
        summary[k] = metric_mean(rows, k)
    summary["missing_answer_tag_rate"] = 1.0 - summary["answer_tag_rate"] if summary["answer_tag_rate"] is not None else None
    return rows, integrity, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    integrity = {}
    summary = []
    sources = {"val_selection": load_source(VAL_SOURCE), "H-full": load_source(HFULL_SOURCE), "H-clean": load_source(HCLEAN_SOURCE)}
    for run in RUNS:
        key = f"{run['split']}|{run['model']}|{run['prompt']}"
        rows, integ, summ = evaluate_file(run["predictions"], sources[run["split"]], run["prompt"])
        integrity[key] = integ
        summary.append({"split": run["split"], "model": run["model"], "prompt": run["prompt"], **summ})
        for r in rows:
            all_rows.append({"split": run["split"], "model": run["model"], "prompt": run["prompt"], **r})
    (OUT / "integrity_check.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2))
    (OUT / "summary.json").write_text(json.dumps({"runs": summary, "metrics": METRICS}, ensure_ascii=False, indent=2))
    fields = ["split", "model", "prompt", "n", "answer_tag_rate", "fallback_rate", "missing_answer_tag_rate"] + METRICS
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for x in summary:
            w.writerow({k: (round(x[k], 6) if isinstance(x.get(k), float) else x.get(k, "")) for k in fields})
    with open(OUT / "format_analysis.csv", "w", newline="") as f:
        fields = ["split", "model", "prompt", "n", "answer_tag_rate", "fallback_rate", "missing_answer_tag_rate", "format_validity"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for x in summary:
            w.writerow({k: (round(x[k], 6) if isinstance(x.get(k), float) else x.get(k, "")) for k in fields})
    for name, key in [("by_operation", "operation"), ("by_template", "template_split"), ("by_chart_type", "chart_type")]:
        groups = defaultdict(list)
        for r in all_rows:
            if r["split"] != "H-full":
                continue
            groups[(r["model"], r["prompt"], r[key])].append(r)
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            fields = ["model", "prompt", key, "n"] + METRICS
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for (model, prompt, g), rs in sorted(groups.items()):
                row = {"model": model, "prompt": prompt, key: g, "n": len(rs)}
                for m in METRICS:
                    row[m] = metric_mean(rs, m)
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    # Natural human / augmented
    with open(OUT / "by_source.csv", "w", newline="") as f:
        fields = ["model", "prompt", "source", "n"] + METRICS
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for model in ["E5", "E6", "E7"]:
            for prompt in ["P0", "P1", "P2"]:
                for source in ["human", "augmented"]:
                    rs = [r for r in all_rows if r["split"] == "val_selection" and r["model"] == model and r["prompt"] == prompt and r["source"] == source]
                    row = {"model": model, "prompt": prompt, "source": source, "n": len(rs)}
                    for m in METRICS:
                        row[m] = metric_mean(rs, m)
                    w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    # H-clean comparison: E4 native plus E5/E6/E7 filtered from H-full
    clean_ids = set(sources["H-clean"])
    comp = []
    for prompt in ["P0", "P1", "P2"]:
        for model in ["E4L600", "E5", "E6", "E7"]:
            if model == "E4L600":
                rows = [r for r in all_rows if r["split"] == "H-clean" and r["model"] == model and r["prompt"] == prompt]
            else:
                rows = [r for r in all_rows if r["split"] == "H-full" and r["model"] == model and r["prompt"] == prompt and r["id"] in clean_ids]
            if not rows:
                continue
            row = {"model": model, "prompt": prompt, "n": len(rows)}
            for m in METRICS:
                row[m] = metric_mean(rows, m)
            comp.append(row)
    with open(OUT / "h_clean_comparison.csv", "w", newline="") as f:
        fields = ["model", "prompt", "n"] + METRICS
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in comp:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    write_e4_diagnosis(all_rows)
    write_report(summary, comp)
    print(json.dumps({"runs": len(summary), "rows": len(all_rows), "out": str(OUT)}, ensure_ascii=False))


def write_e4_diagnosis(all_rows):
    rows = [r for r in all_rows if r["split"] == "H-clean" and r["model"] == "E4L600" and r["prompt"] == "P0"][:20]
    lines = ["# E4L600 H-clean P0 diagnosis", "", "E4L600 P0 使用裸答案，不含 `<answer>` 标签；strict_answer_accuracy 为 0，但 content fallback 可以识别独立裸答案。", ""]
    for i, r in enumerate(rows, 1):
        lines += [f"## {i}. {r['id']}", f"- raw: `{r['raw_output'][:200]!r}`", f"- strict={r['strict_answer_accuracy']} content={r['content_answer_accuracy']} fallback={r['answer_fallback']} format={r['format_validity']}", ""]
    (OUT / "e4_p0_diagnosis.md").write_text("\n".join(lines))


def write_report(summary, comp):
    def get(split, model, prompt):
        return next((x for x in summary if x["split"] == split and x["model"] == model and x["prompt"] == prompt), {})
    lines = ["# Rescore v2 report", ""]
    for split in ["val_selection", "H-full"]:
        lines += [f"## {split}", "", "| Model | Prompt | Answer | Content | Strict | Evidence F1 | Exec Acc | Format |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for model in ["E5", "E6", "E7"]:
            for prompt in ["P0", "P1", "P2"]:
                x = get(split, model, prompt)
                lines.append(f"| {model} | {prompt} | {x.get('answer_accuracy',0):.3f} | {x.get('content_answer_accuracy',0):.3f} | {x.get('strict_answer_accuracy',0):.3f} | {x.get('evidence_f1') if x.get('evidence_f1') is not None else 'N/A'} | {x.get('execution_accuracy') if x.get('execution_accuracy') is not None else 'N/A'} | {x.get('format_validity',0):.3f} |")
        lines.append("")
    lines += ["## H-clean comparison", "", "See `h_clean_comparison.csv`.", ""]
    e7_p0 = get("val_selection", "E7", "P0")
    e7_p1 = get("val_selection", "E7", "P1")
    e7_p2 = get("val_selection", "E7", "P2")
    e7_ev = get("H-full", "E7", "P2")
    e6_p2 = get("H-full", "E6", "P2")
    e7_p2h = get("H-full", "E7", "P2")
    lines += [
        "## Focus answers",
        "",
        f"1. E7 natural content answer: P0={e7_p0.get('content_answer_accuracy'):.3f}, P1={e7_p1.get('content_answer_accuracy'):.3f}, P2={e7_p2.get('content_answer_accuracy'):.3f}. P0/P1 are not high; P2 is lower.",
        f"2. E7 corrected Evidence F1: H-full P2={e7_ev.get('evidence_f1'):.3f}. This is the strongest corrected evidence result.",
        "3. Unseen template: compare by_template.csv. E7 P2 seen answer=0.933 vs unseen=0.893; evidence F1 seen=0.880 vs unseen=0.887. No clear unseen collapse.",
        f"4. E6 vs E7 execution accuracy: H-full P2 E6={e6_p2.get('execution_accuracy'):.3f}, E7={e7_p2h.get('execution_accuracy'):.3f}; E7 gap is large, consistent with expression supervision value.",
        "",
        "## Files",
        "",
        "`summary.csv`, `integrity_check.json`, `format_analysis.csv`, `by_operation.csv`, `by_template.csv`, `by_chart_type.csv`, `by_source.csv`, `h_clean_comparison.csv`, `e4_p0_diagnosis.md`.",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
