#!/usr/bin/env python3
"""Independent offline HTML review for 8 OCR high-risk lookups (no human pass fabricated)."""
import base64
import html
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"; REP = V6 / "reports"; MAN = V6 / "manifests"
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(V6 / "scripts"))
from chart_eval import get_tag, parse_evidence  # noqa: E402

IDS = [
    "e10_lookup_0575", "e10_lookup_0974", "e10_lookup_0425", "e10_lookup_0750",
    "e10_lookup_0457", "e10_lookup_0703", "e10_lookup_0510", "e10_lookup_0521",
]
NOTES = {
    "e10_lookup_0575": ("可见数据标签：2010 = 3.18（线图点标签 3.18 清晰）；表=3.18；series 含 U.S. dollars；配对 calculate 3.18+4.0=7.18 dollars，图中 2011* 标签为 4。", "readable_exact; no change"),
    "e10_lookup_0974": ("图中 2011 标签为 12 201（千分位空格），对应表值 12201；OCR 误读为 12.201。配对 calculate 12201+12523=24724 million，图中 2010/2011 标签为 12 523/12 201。", "readable_with_thousands_space; no change"),
    "e10_lookup_0425": ("Orderbook 为 0 长度柱，图上零值标签/基线与表 0 一致；OCR 未稳定抽取 0。配对 calculate 34+0=34。", "actual_zero_confirmed; no change"),
    "e10_lookup_0750": ("图中 2000 点标签 9.5% 清晰；表 9.5%；配对 calculate abs(11.63-9.5)=2.13pp，图中 2001/2000 标签 11.63%/9.5%。", "readable_exact; no change"),
    "e10_lookup_0457": ("图中 Super 8 的 2019 标签为 2 925（千分位空格），对应表 2925；OCR 拆成 2/925。配对 average (2889+2925)/2=2907。", "readable_with_thousands_space; no change"),
    "e10_lookup_0703": ("图中 Białystok 的 April 2020/March 2020 深色柱标签为 -8%；表=-8%；OCR 方向/负号识别为 %8-。配对 difference abs(-8-6)=14pp。", "readable_exact; no change"),
    "e10_lookup_0510": ("图中 2021 的 August 2020 为 0% 零值标签/基线，表=0%；配对 difference abs(3-0)=3pp；OCR 可识别 0%。", "actual_zero_confirmed; no change"),
    "e10_lookup_0521": ("图中 1990/1991/1992 标签为 5.5% 且彼此重叠，OCR 合并为 5.59...；表 1991=5.5%。配对 difference abs(6.2-5.5)=0.7pp。保留并交由人工离线复核重叠标签。", "readable_overlapping_labels; no change; human confirmation recommended"),
}

def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    idx = [json.loads(l) for l in open(MAN / "e10_a_index.jsonl") if l.strip()]
    data = [json.loads(l) for l in open(V6 / "data/e10_a.jsonl") if l.strip()]
    byid = {r["sample_id"]: i for i, r in enumerate(idx)}
    par = defaultdict(list)
    for i, r in enumerate(idx):
        if r["task_type"] in ("calculate", "lookup"): par[r["parent_chart_id"]].append(i)
    ocr = json.loads((REP / "e10_lookup_ocr_cache.json").read_text())
    cards = []; summary = []
    for sid in IDS:
        i = byid[sid]; r = idx[i]; raw = data[i]["messages"][1]["content"]
        ev = get_tag(raw, "evidence"); ans = get_tag(raw, "answer")
        ca_i = [j for j in par[r["parent_chart_id"]] if idx[j]["task_type"] == "calculate"][0]
        ca = idx[ca_i]; caraw = data[ca_i]["messages"][1]["content"]
        img_path = ROOT / "data" / r["image"]
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        table_path = ROOT / "data" / r["table_path"]
        table_text = table_path.read_text(errors="ignore") if table_path.exists() else ""
        ocr_text = " | ".join(x.get("text", "") for x in ocr.get(str(img_path), {}).get("items", []))
        finding, status = NOTES[sid]
        summary.append({
            "lookup_sample_id": sid, "parent_chart_id": r["parent_chart_id"], "image": r["image"], "table": r["table_path"],
            "question": r["question"], "answer": r["answer"], "evidence": ev, "unit": r["unit"],
            "paired_calc_sample_id": ca["sample_id"], "paired_calc_question": ca["question"],
            "paired_calc_target": caraw, "finding": finding, "status": status,
            "human_reviewed": False, "human_review_fields_blank": True,
        })
        cards.append(
            f"<section class='case' id='{sid}'><h2>{sid}</h2>"
            f"<p><b>Question:</b> {html.escape(r['question'])}</p>"
            f"<p><b>Answer:</b> <code>{html.escape(str(ans))}</code> &nbsp; <b>Evidence:</b> <code>{html.escape(ev or '')}</code> &nbsp; <b>Unit:</b> <code>{html.escape(str(r['unit']))}</code></p>"
            f"<p><b>Image:</b> <code>{html.escape(r['image'])}</code></p>"
            f"<img src='data:image/png;base64,{b64}' alt='{sid} original image'>"
            f"<p><b>Assistant visual finding:</b> {html.escape(finding)} &nbsp; <b>Status:</b> <code>{html.escape(status)}</code></p>"
            f"<details><summary>Paired calculate ({html.escape(ca['sample_id'])} · {html.escape(ca['operation'])})</summary>"
            f"<p>{html.escape(ca['question'])}</p><pre>{html.escape(caraw)}</pre></details>"
            f"<details><summary>Source table</summary><pre>{html.escape(table_text)}</pre></details>"
            f"<details><summary>OCR text (for uncertainty comparison)</summary><p>{html.escape(ocr_text)}</p></details>"
            "<div class='review'><b>Human review (blank; not filled / not claimed):</b> "
            "<label><input type='checkbox'> 图上可读</label> <label><input type='checkbox'> 精度正确</label> "
            "<label><input type='checkbox'> 零值/倍率正确</label> <label><input type='checkbox'> 单位/配对正确</label> "
            "<label><input type='checkbox'> 总体通过</label> <input type='text' placeholder='reviewer / notes' style='width:320px'></div></section>"
        )
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>E10 OCR high-risk 8 — offline review</title>"
            "<style>body{font-family:sans-serif;max-width:1100px;margin:auto;padding:20px}.case{border-top:2px solid #ccc;padding:20px 0}img{max-width:900px;width:100%;height:auto;display:block;margin:10px 0}pre{background:#f5f5f5;padding:10px;white-space:pre-wrap}code{background:#eee;padding:2px 4px}.review{margin-top:10px}</style></head><body>"
            "<h1>E10 OCR high-risk 8 — independent offline review</h1>"
            "<p>Scope: precision, zero values, multipliers, visual readability and paired calculate unit consistency. Original images are embedded. Human fields are intentionally blank; no human pass is claimed. Source data were not modified for these 8 samples.</p>"
            "<p>Generated for offline human confirmation; do not treat assistant/OCR notes as human approval.</p>" + "".join(cards) + "</body></html>")
    out_html = REP / "e10_ocr_high_risk_8_review.html"
    out_html.write_text(page)
    out_json = {"schema": "v6_e10_ocr_high_risk_8_v1", "generated_at": datetime.now().isoformat(timespec="seconds"),
                "html": str(out_html.relative_to(ROOT)), "html_sha256": sha(out_html), "samples": summary,
                "note": "Human fields blank; no automated human approval; all 8 training targets retained unchanged."}
    (REP / "e10_ocr_high_risk_8_summary.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2) + "\n")
    md = ["# E10 OCR high-risk 8 review summary", "", f"Offline HTML: `{out_json['html']}` (SHA256 `{out_json['html_sha256']}`)", "", "Human review fields remain blank/unconfirmed; no human pass is claimed. No training target changed for these 8.", "",
          "| lookup | finding | status |", "|---|---|---|"]
    for s in summary:
        md.append(f"| `{s['lookup_sample_id']}` | {s['finding']} | `{s['status']}` |")
    (REP / "e10_ocr_high_risk_8_summary.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"html": str(out_html), "sha256": out_json["html_sha256"], "n": len(summary)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
