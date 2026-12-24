#!/usr/bin/env python3
"""Build AI-reviewed exploratory dev300 slices (original rule labels untouched).
Also recompute existing E9 dev300 P2/Direct baselines on the 157/41 binary slice.
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REP = V6 / "reports"
MAN = V6 / "manifests"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(V6 / "scripts"))
from chart_eval import evaluate  # noqa: E402
import evaluate_e10 as ev  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ai_path = REP / "ai_review/dev300_ai.csv"
    with open(ai_path, newline="", encoding="utf-8-sig") as f:
        ai_rows = list(csv.DictReader(f))
    dev_rows = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
    rule_rows = load_jsonl(MAN / "dev300_task_types.jsonl")
    rule_by = {r["id"]: r for r in rule_rows}
    assert len(ai_rows) == 300 and len(dev_rows) == 300 and len(rule_by) == 300
    # Preserve AI provenance; never fill human fields.
    assert all(r["human_confirmed"] == "False" and not any(r[k] for k in ["human_task_type", "human_notes", "human_reviewer", "human_reviewed_at"]) for r in ai_rows)
    enriched = []
    for a, d in zip(ai_rows, dev_rows):
        assert a["id"] == d["id"]
        rl = rule_by[a["id"]]
        enriched.append({
            "id": a["id"], "chart_id": a["chart_id"], "image": a["image"], "question": a["question"],
            "answer": a["answer"], "source": a["source"], "chart_type": a["chart_type"],
            # preserve original rule annotation separately, never overwritten
            "original_rule_task_type": rl["task_type_prelabel"],
            "original_rule_matched_rules": rl.get("matched_rules", ""),
            "original_rule_cues": rl.get("cues", ""),
            "original_rule_confidence": rl.get("confidence", ""),
            "original_rule_annotation_status": rl.get("annotation_status", ""),
            "original_rule_human_confirmed": rl.get("human_confirmed", False),
            # human review remains blank/unconfirmed
            "human_confirmed": False, "human_task_type": "", "human_notes": "", "human_reviewer": "", "human_reviewed_at": "",
            # AI review provenance
            "ai_task_type": a["ai_task_type"], "ai_diff_from_rule": a["ai_diff_from_rule"],
            "ai_review_priority": a["ai_review_priority"], "ai_binary_candidate": a["ai_binary_candidate"],
            "ai_notes": a["ai_notes"], "ai_reviewer": a["ai_reviewer"],
            "ai_binary_label": {"lookup": "lookup", "calculate": "calculate"}.get(a["ai_binary_candidate"], ""),
            "ai_exploratory_unconfirmed": True,
        })
    binary = [r for r in enriched if r["ai_binary_candidate"] in ("lookup", "calculate")]
    priority = [r for r in enriched if r["ai_review_priority"] == "check"]
    other = [r for r in enriched if r["ai_binary_candidate"] == "exclude"]
    assert len(binary) == 198 and Counter(r["ai_binary_candidate"] for r in binary) == {"lookup": 157, "calculate": 41}
    assert len(priority) == 37 and len(other) == 102
    assert not ({r["id"] for r in binary} & {r["id"] for r in priority})
    assert {r["id"] for r in priority} <= {r["id"] for r in other}
    assert len(binary) + len(other) == 300
    write_jsonl(MAN / "dev300_ai_binary_slice.jsonl", binary)
    write_jsonl(MAN / "dev300_ai_priority_check_pending.jsonl", priority)
    write_jsonl(MAN / "dev300_ai_nonbinary_other.jsonl", other)
    write_jsonl(MAN / "dev300_ai_all_300.jsonl", enriched)

    # Existing E9 predictions, filtered in memory only (no inference).
    p2_path = V6 / "predictions/e9_dev300_p2/predictions.jsonl"
    direct_path = V6 / "predictions/e9_dev300_direct/predictions.jsonl"
    p2_all = {p["id"]: p for p in ev.load_jsonl(p2_path)}
    direct_all = {p["id"]: p for p in ev.load_jsonl(direct_path)}
    ids = {r["id"] for r in binary}
    assert ids <= set(p2_all) and ids <= set(direct_all)
    recs_eval = []
    for r in binary:
        rr = dict(r)
        rr["_task_label"] = {"lookup": "lookup", "calculate": "calculate"}[r["ai_binary_candidate"]]
        rr["_task_prelabel"] = r["ai_binary_candidate"]
        rr["_task_label_source"] = "AI-reviewed exploratory binary slice from dev300_ai.csv; human_confirmed=false; original rule labels preserved"
        rr["_confirmed"] = False
        recs_eval.append(rr)
    p2_preds = [p2_all[i] for i in sorted(ids)]
    p2_res = ev.evaluate_structured_records(recs_eval, p2_preds, "dev300_ai_binary", "E9-432", protocol="p2", pred_path=str(p2_path))
    # Direct slice baseline using frozen content_answer_accuracy (P0)
    ok = 0; by_label = {k: [0, 0] for k in ["lookup", "calculate"]}
    for r in binary:
        raw = direct_all[r["id"]].get("raw_output") or ""
        hit = bool(evaluate(raw, r, prompt="P0")["content_answer_accuracy"])
        ok += int(hit); by_label[r["ai_binary_candidate"]][0] += int(hit); by_label[r["ai_binary_candidate"]][1] += 1
    direct_res = {
        "schema": ev.SCHEMA, "scoring_version": "v2", "dataset": "dev300_ai_binary", "protocol": "direct", "model_name": "E9-432",
        "predictions_source_existing": str(direct_path), "n": len(binary),
        "ai_exploratory_unconfirmed": True, "human_confirmed": False,
        "metrics": {"structured_answer_accuracy": ev._ratio(ok, len(binary))},
        "by_ai_binary_label": {k: ev._ratio(v[0], v[1]) for k, v in by_label.items()},
        "note": "Filtered existing E9 Direct predictions only; no new inference; AI labels are exploratory and unconfirmed.",
    }
    outdir = REP / "dev300_ai_binary_baseline"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "e9_432_dev300_ai_binary_p2.json").write_text(json.dumps(p2_res, ensure_ascii=False, indent=2) + "\n")
    (outdir / "e9_432_dev300_ai_binary_direct.json").write_text(json.dumps(direct_res, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "schema": "v6_dev300_ai_review_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_ai": str(ai_path.relative_to(ROOT)), "source_ai_sha256": sha(ai_path),
        "original_rule_manifest_sha256": sha(MAN / "dev300_task_types.jsonl"),
        "original_rule_labels_preserved": True,
        "human_confirmed_filled": False,
        "human_fields_all_blank": all(r["human_confirmed"] is False and not r["human_task_type"] and not r["human_notes"] and not r["human_reviewer"] for r in enriched),
        "counts": {
            "total": 300,
            "ai_binary_slice": len(binary), "ai_binary_lookup": sum(r["ai_binary_candidate"] == "lookup" for r in binary),
            "ai_binary_calculate": sum(r["ai_binary_candidate"] == "calculate" for r in binary),
            "priority_check_pending": len(priority),
            "nonbinary_other": len(other),
        },
        "ai_task_type_counts_all": dict(Counter(r["ai_task_type"] for r in enriched)),
        "ai_task_type_counts_binary_slice": dict(Counter(r["ai_task_type"] for r in binary)),
        "ai_task_type_counts_priority_pending": dict(Counter(r["ai_task_type"] for r in priority)),
        "ai_task_type_counts_nonbinary_other": dict(Counter(r["ai_task_type"] for r in other)),
        "rule_label_to_ai_binary_crosstab": {f"{k}->{v}": c for (k, v), c in sorted(Counter((r["original_rule_task_type"], r["ai_binary_candidate"]) for r in enriched).items())},
        "manifest_files": {
            "binary_slice": {"path": "v6/manifests/dev300_ai_binary_slice.jsonl", "n": len(binary), "sha256": sha(MAN / "dev300_ai_binary_slice.jsonl")},
            "priority_pending": {"path": "v6/manifests/dev300_ai_priority_check_pending.jsonl", "n": len(priority), "sha256": sha(MAN / "dev300_ai_priority_check_pending.jsonl")},
            "nonbinary_other": {"path": "v6/manifests/dev300_ai_nonbinary_other.jsonl", "n": len(other), "sha256": sha(MAN / "dev300_ai_nonbinary_other.jsonl")},
            "all_ai_enriched": {"path": "v6/manifests/dev300_ai_all_300.jsonl", "n": 300, "sha256": sha(MAN / "dev300_ai_all_300.jsonl")},
        },
        "e9_baselines": {
            "p2": str((outdir / "e9_432_dev300_ai_binary_p2.json").relative_to(ROOT)),
            "direct": str((outdir / "e9_432_dev300_ai_binary_direct.json").relative_to(ROOT)),
            "p2_metrics": p2_res["metrics"],
            "direct_metrics": direct_res["metrics"],
            "predictions_source_existing": {"p2": str(p2_path), "direct": str(direct_path)},
            "no_new_inference": True,
        },
        "notes": [
            "AI binary slices are exploratory, AI-reviewed only; human fields remain blank/unconfirmed.",
            "Original rule label manifest v6/manifests/dev300_task_types.jsonl and review HTML/CSV are unchanged.",
            "37 priority=check rows are all outside the binary slice and kept pending unconfirmed.",
        ],
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    def fmt(block):
        if not block: return "—"
        if isinstance(block, dict) and "rate" in block:
            r = block["rate"]; return "—" if r is None else f"{block['numerator']}/{block['denominator']} ({r:.3f})"
        if isinstance(block, dict) and "mean" in block:
            m = block["mean"]; return "—" if m is None else f"{m:.3f} (n={block['n']})"
        return "—"
    md = ["# dev300 AI review slices and E9 exploratory baseline", "",
          "Source: `v6/reports/ai_review/dev300_ai.csv` (AI reviewer provenance retained). **Original rule labels unchanged; human fields remain blank/unconfirmed.**", "",
          "## Slice counts", "",
          "| slice | n | notes |", "|---|---:|---|",
          f"| AI binary exploratory slice | {len(binary)} | lookup {sum(r['ai_binary_candidate']=='lookup' for r in binary)}, calculate {sum(r['ai_binary_candidate']=='calculate' for r in binary)}; ai_binary_candidate only |",
          f"| priority=check pending | {len(priority)} | all exclude; remains pending/unconfirmed |",
          f"| non-binary other | {len(other)} | independent AI task-type stats |", "",
          "AI task-type counts: all `" + json.dumps(summary["ai_task_type_counts_all"], ensure_ascii=False) + "`; binary slice `" + json.dumps(summary["ai_task_type_counts_binary_slice"], ensure_ascii=False) + "`; priority pending `" + json.dumps(summary["ai_task_type_counts_priority_pending"], ensure_ascii=False) + "`; other `" + json.dumps(summary["ai_task_type_counts_nonbinary_other"], ensure_ascii=False) + "`.", "",
          "## E9-432 existing-prediction baseline on the 157/41 AI binary slice", "",
          "| protocol | structured_answer_accuracy | strict_format_validity | evidence_f1 | plan_accuracy_full | plan_accuracy_given_valid | expression_decision_accuracy | lookup_unnecessary_computation_rate |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    pm = p2_res["metrics"]; dm = direct_res["metrics"]
    md.append(f"| Direct | {fmt(dm['structured_answer_accuracy'])} | — | — | — | — | — | — |")
    md.append(f"| P2 | {fmt(pm['structured_answer_accuracy'])} | {fmt(pm['strict_format_validity'])} | {fmt(pm['evidence_f1'])} | {fmt(pm['plan_accuracy_full'])} | {fmt(pm['plan_accuracy_given_valid'])} | {fmt(pm['expression_decision_accuracy'])} | {fmt(pm['lookup_unnecessary_computation_rate'])} |")
    md += ["", "P2 task slices: `" + json.dumps({k: {"n": v["n"], "structured_answer_accuracy": fmt(v["structured_answer_accuracy"])} for k, v in p2_res["task_slices"].items()}, ensure_ascii=False) + "`.", "",
           "Manifests: `v6/manifests/dev300_ai_binary_slice.jsonl`, `dev300_ai_priority_check_pending.jsonl`, `dev300_ai_nonbinary_other.jsonl`, `dev300_ai_all_300.jsonl`.", ""]
    (outdir / "summary.md").write_text("\n".join(md))
    print(json.dumps({"counts": summary["counts"], "p2": pm["structured_answer_accuracy"], "direct": dm["structured_answer_accuracy"], "strict": pm["strict_format_validity"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
