#!/usr/bin/env python3
import csv
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/d4_3"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v5"))
from chart_eval import evaluate, get_tag, parse_evidence, align_evidence  # noqa: E402
from build_d4_1_audit import normalize_three_field_evidence  # noqa: E402

HFULL = ROOT / "v4/data/h_full_300.jsonl"
MODELS = {
    "E7": ROOT / "v5/predictions/hfull_p2_E7/predictions.jsonl",
    "Mix": ROOT / "v5/predictions/d4_hfull_p2_mix432/predictions.jsonl",
    "E8": ROOT / "v5/predictions/d4_hfull_p2_e8432/predictions.jsonl",
}


def ignore_f1(pred, gold):
    if not pred or not gold:
        return 0.0
    _, pairs = align_evidence(pred, gold)
    tp = sum(1 for p, g in pairs if abs(float(p["value"]) - float(g["value"])) <= 1e-9 * max(1.0, abs(float(g["value"]))))
    fp = len(pred) - tp
    fn = len(gold) - tp
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def main():
    hfull = {r["id"]: r for r in (json.loads(l) for l in open(HFULL) if l.strip())}
    rows = {m: {r["id"]: r for r in (json.loads(l) for l in open(p) if l.strip())} for m, p in MODELS.items()}
    parsed = {}
    for m in MODELS:
        parsed[m] = {}
        for sid, p in rows[m].items():
            n, _, _ = normalize_three_field_evidence(p.get("raw_output") or "")
            ev = get_tag(n, "evidence")
            try:
                items = parse_evidence(ev) if ev is not None else []
                parsed[m][sid] = (True, n, items)
            except Exception:
                parsed[m][sid] = (False, n, [])
    counts = {"common_parseable": 0, "only_Mix_parseable": 0, "only_E8_parseable": 0, "neither_parseable": 0}
    out_rows = []
    for sid in sorted(hfull):
        pm = parsed["Mix"][sid][0]
        pe = parsed["E8"][sid][0]
        if pm and pe: counts["common_parseable"] += 1
        elif pm and not pe: counts["only_Mix_parseable"] += 1
        elif pe and not pm: counts["only_E8_parseable"] += 1
        else: counts["neither_parseable"] += 1
        rec = {"id": sid, "question": hfull[sid].get("question", ""), "gold": hfull[sid].get("answer", ""), "common_parseable": bool(all(parsed[m][sid][0] for m in MODELS))}
        for m in ["E7", "Mix", "E8"]:
            ok, n, items = parsed[m][sid]
            ev = evaluate(n, hfull[sid], "P2")
            rec[f"{m}_parseable"] = bool(ok)
            rec[f"{m}_lenient_evidence_f1"] = ev["evidence_f1"]
            rec[f"{m}_ignore_unit_evidence_f1"] = ignore_f1(items, hfull[sid].get("evidence") or [])
            rec[f"{m}_execution_accuracy"] = bool(ev["execution_accuracy"])
            rec[f"{m}_answer_accuracy"] = bool(ev["answer_accuracy"])
        out_rows.append(rec)
    with open(OUT / "D42_paired_300.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(out_rows)
    with open(OUT / "paired_subset_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subset", "count"], lineterminator="\n"); w.writeheader()
        for k, v in counts.items(): w.writerow({"subset": k, "count": v})
    common = [r for r in out_rows if r["common_parseable"]]
    metric_rows = []
    for m in ["E7", "Mix", "E8"]:
        row = {"model": m, "n": len(common)}
        for key in ["ignore_unit_evidence_f1", "lenient_evidence_f1", "execution_accuracy", "answer_accuracy"]:
            row[key] = sum(float(r[f"{m}_{key}"]) for r in common) / len(common)
        metric_rows.append(row)
    with open(OUT / "paired_common_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(metric_rows)
    integrity = {"n": len(out_rows), "subset_counts": counts, "common_parseable": len(common), "all_pass": len(out_rows) == 300 and counts["common_parseable"] == 251}
    (OUT / "d4_3_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    lines = ["# D4.3 paired parseable-subset audit", "", "This is a post-hoc diagnostic on the H-full 300 predictions; it does not replace the full-set D4/D4.1/D4.2 metrics. Common parseable = all three models' lenient Evidence parse succeeds.", "", f"Subset counts: {counts}", "", "## Common parseable subset (n=251)", "", "| model | ignore-unit Evidence F1 | unit-kept Evidence F1 | execution accuracy | answer accuracy |", "|---|---:|---:|---:|---:|"]
    for r in metric_rows:
        lines.append(f"| {r['model']} | {r['ignore_unit_evidence_f1']*100:.2f}% | {r['lenient_evidence_f1']*100:.2f}% | {r['execution_accuracy']*100:.2f}% | {r['answer_accuracy']*100:.2f}% |")
    lines += ["", "## Interpretation correction", "", "- On the full 300, ignore-unit F1 is E7 93.50%, Mix 85.00%, E8 77.67%; this includes samples where lenient parsing fails and therefore scores zero.", "- On the common parseable 251 subset, ignore-unit F1 is E7 93.82%, Mix 90.84%, E8 91.04%: E8 is essentially at Mix level under this diagnostic. E8 execution accuracy is 87.65% vs Mix 77.29% and E7 88.05% on the same subset.", "- However, E8's unit-kept F1 on the subset is 43.43% vs Mix 61.16% and E7 87.85%, so unit/structure output quality remains a real defect and E9 target.", "- The subset is selected by a post-outcome parse criterion (251/300) and is subject to selection bias; it cannot replace full-set strict scores or the failed preset D4 criteria.", "", "The prior D4.2 statement that full-set ignore-unit decline alone proves a real visual evidence extraction loss is therefore too strong; the defensible statement is: pure parseability/unit effects explain a substantial part, but unit-kept evidence quality still differs strongly and execution/format reliability remains a problem."]
    (OUT / "d4_3_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"counts": counts, "metrics": metric_rows, "integrity": integrity}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
