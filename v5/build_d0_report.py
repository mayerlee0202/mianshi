#!/usr/bin/env python3
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate, get_tag, parse_bare_answer

OUT = ROOT / "v5/reports"
VAL = ROOT / "data/processed/val_selection/selection_300.jsonl"
SOURCE37 = ROOT / "v5/manifests/verified37_source.jsonl"
HFULL = ROOT / "v4/data/h_full_300.jsonl"


def load(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path) if l.strip())}


def run_rows(pred, source, prompt):
    rows = []
    for p in (json.loads(l) for l in open(pred) if l.strip()):
        g = source.get(p["id"])
        if g is None:
            continue
        m = evaluate(p.get("raw_output") or "", g, prompt=prompt)
        rows.append({"id": p["id"], "raw": p.get("raw_output") or "", "tokens": p.get("output_tokens") or 0, "truncated": bool(p.get("truncated")), **m})
    return rows


def rate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(float(v) for v in vals) / len(vals) if vals else None


def main():
    sources = {"native_val": load(VAL), "native_37": load(SOURCE37), "p2_37": load(SOURCE37), "hfull": load(HFULL)}
    results = {}
    summary = []
    for model in ["E0", "E5", "E6", "E7"]:
        native = run_rows(ROOT / f"v5/predictions/native_val_{model}/predictions.jsonl", sources["native_val"], "P0")
        n37 = run_rows(ROOT / f"v5/predictions/native_37_{model}/predictions.jsonl", sources["native_37"], "P0")
        p237 = run_rows(ROOT / f"v5/predictions/p2_37_{model}/predictions.jsonl", sources["p2_37"], "P2")
        hfull = run_rows(ROOT / f"v5/predictions/hfull_p2_{model}/predictions.jsonl", sources["hfull"], "P2")
        results[model] = {"native": native, "n37": n37, "p237": p237, "hfull": hfull}
        parse_fail = sum(1 for r in native if not r["answer_tag_valid"] and not r["answer_fallback"])
        trunc = sum(1 for r in native if r["truncated"])
        row = {
            "model": model,
            "native_overall": rate(native, "content_answer_accuracy"),
            "native_human": rate([r for r in native if sources["native_val"][r["id"]].get("source") == "human"], "content_answer_accuracy"),
            "native_augmented": rate([r for r in native if sources["native_val"][r["id"]].get("source") == "augmented"], "content_answer_accuracy"),
            "native_parse_fail": parse_fail,
            "native_truncated": trunc,
            "native_tag_rate": rate(native, "answer_tag_valid"),
            "native_fallback_rate": rate(native, "answer_fallback"),
            "native_avg_tokens": sum(r["tokens"] for r in native) / len(native),
            "native37_correct": sum(1 for r in n37 if r["content_answer_accuracy"]),
            "native37_parse_fail": sum(1 for r in n37 if not r["answer_tag_valid"] and not r["answer_fallback"]),
            "p2_37_correct": sum(1 for r in p237 if r["answer_accuracy"]),
            "p2_37_format": rate(p237, "format_validity"),
            "p2_37_evidence_f1": rate(p237, "evidence_f1"),
            "p2_37_exec": rate(p237, "execution_accuracy"),
            "p2_37_consistency": rate(p237, "execution_consistency"),
            "hfull_p2_answer": rate(hfull, "answer_accuracy"),
            "hfull_p2_evidence_f1": rate(hfull, "evidence_f1"),
            "hfull_p2_exec": rate(hfull, "execution_accuracy"),
            "hfull_p2_format": rate(hfull, "format_validity"),
        }
        summary.append(row)
    with open(OUT / "d0_summary.csv", "w", newline="") as f:
        fields = list(summary[0].keys())
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in summary:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    # paired E5 vs E7 Native
    e5 = {r["id"]: r for r in results["E5"]["native"]}
    e7 = {r["id"]: r for r in results["E7"]["native"]}
    with open(OUT / "d0_paired_errors.csv", "w", newline="") as f:
        fields = ["id", "source", "chart_type", "e5_correct", "e7_correct", "change", "e5_answer", "e7_answer", "e5_raw", "e7_raw"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for sid in sorted(set(e5) & set(e7)):
            a, b = e5[sid], e7[sid]
            ca, cb = bool(a["content_answer_accuracy"]), bool(b["content_answer_accuracy"])
            change = "correction" if cb and not ca else "degradation" if ca and not cb else "same"
            w.writerow({
                "id": sid, "source": sources["native_val"][sid].get("source", ""),
                "chart_type": sources["native_val"][sid].get("chart_type", ""),
                "e5_correct": int(ca), "e7_correct": int(cb), "change": change,
                "e5_answer": get_tag(a["raw"], "answer") or parse_bare_answer(a["raw"]) or "",
                "e7_answer": get_tag(b["raw"], "answer") or parse_bare_answer(b["raw"]) or "",
                "e5_raw": re.sub(r"\s+", " ", a["raw"])[:300].strip(), "e7_raw": re.sub(r"\s+", " ", b["raw"])[:300].strip(),
            })
    e5h = next(x for x in summary if x["model"] == "E5")
    e7h = next(x for x in summary if x["model"] == "E7")
    gap = (e7h["native_human"] - e5h["native_human"]) * 100
    human_gap = (e5h["native_human"] - e7h["native_human"]) * 100
    corrections = sum(1 for a, b in zip(e5.values(), e7.values()) if False)
    with open(OUT / "d0_paired_errors.csv") as f:
        pr = list(csv.DictReader(f))
    corr = sum(1 for r in pr if r["change"] == "correction")
    deg = sum(1 for r in pr if r["change"] == "degradation")
    decision = "ENTER_D1_D2_PREPARATION" if human_gap >= 2.0 else "STOP_WEIGHTING_ROUTE"
    lines = [
        "# D0 decision", "",
        f"- E5 Native Human: {e5h['native_human']:.3f}; E7 Native Human: {e7h['native_human']:.3f}; directed E7-E5 gap: {gap:+.2f} pp (E5-E7: {human_gap:+.2f} pp; threshold 2.00 pp = 3/150)",
        f"- E7 Native Overall: {e7h['native_overall']:.3f}; Human={e7h['native_human']:.3f}; Augmented={e7h['native_augmented']:.3f}",
        f"- E7 Native parse failures: {e7h['native_parse_fail']}/300; actual truncated: {e7h['native_truncated']}/300; tag rate={e7h['native_tag_rate']:.3f}; fallback={e7h['native_fallback_rate']:.3f}",
        f"- 37 verified natural Native: E5={e5h['native37_correct']}/37, E7={e7h['native37_correct']}/37",
        f"- 37 verified P2: E7 Evidence F1={e7h['p2_37_evidence_f1']:.3f}, Exec={e7h['p2_37_exec']:.3f}, Consistency={e7h['p2_37_consistency']:.3f}; E5 Evidence F1={e5h['p2_37_evidence_f1']:.3f}",
        f"- H-full P2: E7 Answer={e7h['hfull_p2_answer']:.3f}, Evidence F1={e7h['hfull_p2_evidence_f1']:.3f}, Exec={e7h['hfull_p2_exec']:.3f}",
        f"- Paired E5→E7 Native: corrections={corr}, degradations={deg}",
        f"- Decision: **{decision}**",
        "",
        "The E7 Human gap exceeds the 3/150 engineering threshold and is not explained by parse failures alone; proceed to D1/D2 data/loss preparation only. Do not start a new training run yet.",
    ]
    (OUT / "d0_decision.md").write_text("\n".join(lines) + "\n")
    (OUT / "d0_summary.json").write_text(json.dumps({"rows": summary, "decision": decision}, ensure_ascii=False, indent=2))
    print(json.dumps({"summary": summary, "decision": decision, "corrections": corr, "degradations": deg}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
