#!/usr/bin/env python3
"""Rule-prelabel dev_300 task types and create offline human-review HTML/CSV.

All labels are explicitly unconfirmed rule prelabels; no test/holdout data is read.
"""
import base64
import csv
import io
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REPORT = V6 / "reports"
MAN = V6 / "manifests"
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import evaluate  # noqa: E402

TASK_TYPES = ["lookup", "arithmetic", "comparison", "counting", "extremum", "other_or_uncertain"]
RULES = {
    "counting": re.compile(r"\bhow many\b.*\b(bars?|points?|data points?|lines?|slices?|segments?|categories|category|columns?|rows?|colors?|series|legend|response options?|options?|items?|countries?|years?|drugs?)\b", re.I),
    "comparison": re.compile(r"\b(difference|compare[ds]?|comparison|more than|less than|greater than|smaller than|higher than|lower than|than|versus|vs\.?|same as|twice|half|multiple of|how many times|how much (more|less|greater|smaller|bigger)|how many (more|fewer))\b", re.I),
    "arithmetic": re.compile(r"\b(sum|total|average|mean|ratio|product|combined|altogether|add(?:ed|ing|ition)?|plus|subtract(?:ed|ion)?|minus|multipl(?:y|ied|ication)|divide[ds]?|divided|percentage change|percent change|increase[ds]?|decrease[ds]?|change[ds]?|growth|grew|rate of change)\b", re.I),
    "extremum": re.compile(r"\b(highest|lowest|largest|smallest|maximum|minimum|greatest|least|most|fewest|top|bottom|peak|max|min)\b", re.I),
}
LOOKUP_PATTERNS = [
    re.compile(r"\bwhat(?:'s| is| was| were) (?:the )?value\b", re.I),
    re.compile(r"\bwhat value\b", re.I),
    re.compile(r"\bwhat(?:'s| is| was| were) (?:the )?(?:number|share|percentage|amount|population|revenue|price|cost|rate|color|name|label)\b", re.I),
    re.compile(r"\bwhat (?:is|was|were|are) .+ (?:in|for|of) (?:19|20)\d\d\b", re.I),
    re.compile(r"\bwhat does .+ (?:represent|denote|mean|show|indicate)\b", re.I),
    re.compile(r"\bwhat does (?:the )?value .+ represent\b", re.I),
    re.compile(r"\bwhat (?:does|do) .+ (?:represent|denote|mean|show|indicate)\b", re.I),
    re.compile(r"\bwhat represents\b", re.I),
    re.compile(r"\bwhat denotes\b", re.I),
    re.compile(r"\bwhich .+ (?:represent|represents|represented|indicated|indicates|corresponds|corresponding)\b", re.I),
    re.compile(r"\bwhich (?:country|year|category|company|region|sector|group|place|bar|color|label|item|party|product|team|person|age|segment) (?:has|had|shows|showed|is|was)\b", re.I),
    re.compile(r"\bwhat is (?:the )?color\b", re.I),
]


def classify(q):
    text = str(q or "")
    matched = {name: bool(pat.search(text)) for name, pat in RULES.items()}
    lookup_match = any(p.search(text) for p in LOOKUP_PATTERNS)
    # Priority chosen to avoid silently labeling all no-keyword questions as lookup.
    primary = None
    for name in ["counting", "comparison", "arithmetic", "extremum"]:
        if matched[name]:
            primary = name
            break
    if primary is None:
        primary = "lookup" if lookup_match else "other_or_uncertain"
    cues = [k for k, v in matched.items() if v] + (["lookup_pattern"] if lookup_match else [])
    return primary, cues


def main():
    REPORT.mkdir(parents=True, exist_ok=True); MAN.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ROOT / "data/processed/dev_300/dev_300.jsonl") if l.strip()]
    assert len(rows) == 300
    labeled = []
    for r in rows:
        primary, cues = classify(r["question"])
        # simple confidence: direct lookup pattern only vs multiple cues; all remain unconfirmed.
        confidence = "medium" if primary == "lookup" else ("high" if len(cues) <= 1 else "medium")
        if primary == "other_or_uncertain":
            confidence = "low"
        labeled.append({
            "id": r["id"], "chart_id": r.get("chart_id"), "image": r["image"], "question": r["question"],
            "answer": r["answer"], "source": r.get("source"), "chart_type": r.get("chart_type"),
            "task_type_prelabel": primary, "matched_rules": ",".join(cues),
            "cues": ",".join(cues), "confidence": confidence, "annotation_method": "rule_prelabel_v1",
            "annotation_status": "rule_prelabel_unconfirmed", "needs_human_review": True,
            "human_confirmed": False, "human_task_type": "", "human_notes": "",
            "human_reviewer": "", "human_reviewed_at": "",
        })
    counts = Counter(x["task_type_prelabel"] for x in labeled)
    by_source = {s: dict(Counter(x["task_type_prelabel"] for x in labeled if x["source"] == s)) for s in sorted({x["source"] for x in labeled})}
    # CSV and JSONL
    with open(REPORT / "dev300_task_types.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(labeled[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(labeled)
    with open(MAN / "dev300_task_types.jsonl", "w") as f:
        for x in labeled: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # Offline HTML with embedded thumbnails and unfilled human fields.
    cards = []
    for x in labeled:
        im = Image.open(ROOT / "data" / x["image"]).convert("RGB"); im.thumbnail((420, 420))
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=68)
        b64 = base64.b64encode(buf.getvalue()).decode()
        opts = "".join(f"<option value='{t}'>{t}</option>" for t in TASK_TYPES)
        cards.append(
            f"<section class='case' data-id='{x['id']}'><h2>{x['id']} <small>{x['source']} · {x['chart_type']}</small></h2>"
            f"<p><b>Question:</b> {x['question']}</p><p><b>Gold answer:</b> <code>{x['answer']}</code></p>"
            f"<img src='data:image/jpeg;base64,{b64}' alt='{x['id']}'>"
            f"<p><b>Prelabel (unconfirmed):</b> <span class='tag'>{x['task_type_prelabel']}</span> cues={x['matched_rules'] or 'none'} confidence={x['confidence']} status={x['annotation_status']}</p>"
            f"<div class='review'><label>Human task type: <select><option value=''>-- select --</option>{opts}</select></label> "
            f"<label><input type='checkbox'> 已人工确认</label> <input type='text' placeholder='reviewer / notes' style='width:280px'></div></section>"
        )
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>dev_300 task-type review</title>"
            "<style>body{font-family:sans-serif;max-width:1150px;margin:auto;padding:20px}.case{border-top:2px solid #ccc;padding:16px 0}img{max-width:420px;display:block}.tag{background:#eef;padding:2px 6px}.review{margin-top:8px}</style></head><body>"
            "<h1>dev_300 task-type human review</h1><p>Rule prelabels only. All 300 samples are <b>unconfirmed</b>; human fields are intentionally blank. No model/test/holdout tuning is performed here.</p>"
            "<p>Prelabel counts: " + json.dumps(dict(counts), ensure_ascii=False) + "</p>"
            + "".join(cards) + "</body></html>")
    (REPORT / "dev300_task_types_review.html").write_text(html)
    # E9 dev_300 predictions: check availability explicitly, do not run inference.
    dev_ids = {x["id"] for x in labeled}
    prediction_dirs = sorted(p for p in (ROOT / "v5/predictions").glob("*") if p.is_dir())
    matches = []
    ref = {"dev_300_predictions_available": False, "dev_300_missing_reason": "No E9 dev_300 prediction manifest found under v5/predictions (only val_selection / nat37 / H-full E9 prediction files exist). No inference was run.", "checked_existing_prediction_dirs": len(prediction_dirs), "matching_dirs": []}
    # Check only likely E9 native dirs to avoid heavy scanning; verify ID overlap of existing native val.
    for name in ["e9eval_native_val_e9432", "e9eval_native_val_e9216"]:
        p = ROOT / "v5/predictions" / name / "predictions.jsonl"
        if p.exists():
            pred_ids = {json.loads(l)["id"] for l in open(p) if l.strip()}
            overlap = len(pred_ids & dev_ids)
            ref.setdefault("checked_existing", []).append({"dir": name, "n": len(pred_ids), "dev300_id_overlap": overlap})
            if overlap:
                matches.append(name)
    ref["matching_dirs"] = matches
    # Reference E9 val_selection native baseline (different split; reproducible from existing files).
    val_pred = ROOT / "v5/predictions/e9eval_native_val_e9432/predictions.jsonl"
    val_src = ROOT / "data/processed/val_selection/selection_300.jsonl"
    if val_pred.exists() and val_src.exists():
        src = {r["id"]: r for r in map(json.loads, open(val_src))}
        pr = [json.loads(l) for l in open(val_pred) if l.strip()]
        ok = 0; ref_by_source = {}
        for p in pr:
            rec = src[p["id"]]; m = evaluate(p.get("raw_output") or "", rec, prompt="P0")
            ok += int(bool(m["content_answer_accuracy"]))
            ref_by_source.setdefault(rec.get("source"), []).append(bool(m["content_answer_accuracy"]))
        ref["val_selection_native_reference"] = {"n": len(pr), "content_answer_accuracy": ok / len(pr) if pr else None, "correct": ok, "by_source": {k: sum(v) / len(v) for k, v in ref_by_source.items()}, "note": "not dev_300; reference only"}
    summary = {
        "schema": "v6_dev300_task_type_annotation_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n": len(labeled), "counts": dict(counts), "counts_by_source": by_source,
        "all_unconfirmed": all(not x["human_confirmed"] for x in labeled),
        "human_reviewed_count": 0,
        "classification_rules": {
            "priority": ["counting", "comparison", "arithmetic", "extremum", "lookup_pattern", "other_or_uncertain"],
            "counting_pattern": RULES["counting"].pattern,
            "comparison_pattern": RULES["comparison"].pattern,
            "arithmetic_pattern": RULES["arithmetic"].pattern,
            "extremum_pattern": RULES["extremum"].pattern,
            "lookup_patterns": [p.pattern for p in LOOKUP_PATTERNS],
            "caution": "No arithmetic keyword does NOT automatically imply lookup; unmatched questions are other_or_uncertain. All labels are rule prelabels and need human confirmation.",
        },
        "files": {"csv": "v6/reports/dev300_task_types.csv", "jsonl": "v6/manifests/dev300_task_types.jsonl", "html": "v6/reports/dev300_task_types_review.html"},
        "e9_baseline": ref,
    }
    (REPORT / "dev300_annotation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    md = ["# dev_300 task-type annotation summary", "", f"n={len(labeled)}; human_confirmed=0/{len(labeled)}; status=`rule_prelabel_unconfirmed`.", "",
          "| task_type prelabel | count |", "|---|---:|", *[f"| {k} | {v} |" for k, v in counts.most_common()], "",
          "By source:", f"`{json.dumps(by_source, ensure_ascii=False)}`", "",
          "Rules are heuristic and explicitly unconfirmed; questions without arithmetic-like cues are **not** automatically lookup (unmatched -> other_or_uncertain).", "",
          f"Offline review HTML: `v6/reports/dev300_task_types_review.html`; CSV: `v6/reports/dev300_task_types.csv`.", "",
          "E9 dev_300 baseline: " + json.dumps(ref, ensure_ascii=False), ""]
    (REPORT / "dev300_annotation_summary.md").write_text("\n".join(md))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
