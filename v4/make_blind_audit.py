#!/usr/bin/env python3
import argparse
import csv
import html
import json
import os
import random
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v4/data/synthesis_2000_ordered.jsonl"
OUT = ROOT / "v4/audit"
G0 = ROOT / "v3/data/synthesis_2000/gate_G0.json"
SEED = 42
QUOTAS = {"difference": 30, "ratio": 20, "sum": 25, "average": 25}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--g0", default=str(G0))
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    g0 = Path(args.g0)
    rows = [json.loads(line) for line in open(src) if line.strip()]
    seen = set()
    if g0.exists():
        seen = {x["id"] for x in json.loads(g0.read_text()).get("items", [])}
    rng = random.Random(SEED)
    selected = []
    used_parents = set()
    for op, need in QUOTAS.items():
        pool = [r for r in rows if r["operation"] == op and r["id"] not in seen]
        by_parent = {}
        for r in pool:
            if r["parent_chart_id"] not in used_parents:
                by_parent.setdefault(r["parent_chart_id"], r)
        items = list(by_parent.values())
        rng.shuffle(items)
        if len(items) < need:
            raise SystemExit(f"insufficient {op}: {len(items)} < {need}")
        picked = items[:need]
        selected.extend(picked)
        used_parents.update(r["parent_chart_id"] for r in picked)
    if len(selected) != 100:
        raise SystemExit(f"selected {len(selected)}")
    selected.sort(key=lambda r: r["id"])

    out.mkdir(parents=True, exist_ok=True)
    blind_path = out / "blind_items.jsonl"
    ref_path = out / "reference_answers.jsonl"
    csv_path = out / "blind_review.csv"
    html_path = out / "blind_review.html"
    report_path = out / "sampling_report.json"
    for p in [blind_path, ref_path, csv_path, html_path, report_path]:
        if p.exists():
            os.chmod(p, 0o644)

    blind = []
    refs = []
    for r in selected:
        blind.append(
            {
                "id": r["id"],
                "image": r["image"],
                "chart_type": r["chart_type"],
                "question": r["question"],
            }
        )
        refs.append(
            {
                "id": r["id"],
                "image": r["image"],
                "chart_type": r["chart_type"],
                "operation": r["operation"],
                "question": r["question"],
                "answer": r["answer"],
                "answer_value": r["answer_value"],
                "evidence": r["evidence"],
                "expression": r["expression"],
                "table_path": r["table_path"],
                "template_family_id": r["template_family_id"],
            }
        )
    with open(blind_path, "w") as f:
        for x in blind:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(ref_path, "w") as f:
        for x in refs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    fields = [
        "id", "chart_type", "question", "image",
        "my_entity", "my_values", "my_unit", "my_operation", "my_answer",
        "readable", "entity_ok", "unit_ok", "operation_ok", "answer_ok",
        "pass", "reason", "notes",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for x in blind:
            w.writerow({**{k: x[k] for k in ["id", "chart_type", "question", "image"]}, **{k: "" for k in fields[4:]}})

    cards = []
    for i, x in enumerate(blind, 1):
        img = "../../data/" + x["image"]
        cards.append(
            f'<section class="card"><h3>{i}. {html.escape(x["id"])} · {html.escape(x["chart_type"])}</h3>'
            f'<p>{html.escape(x["question"])}</p>'
            f'<img src="{html.escape(img)}" loading="lazy"></section>'
        )
    page = """<!doctype html><html><head><meta charset="utf-8"><title>ChartFocus blind audit</title>
<style>body{font-family:sans-serif;max-width:1200px;margin:20px auto} .card{border:1px solid #ccc;padding:12px;margin:16px 0} img{max-width:100%;max-height:480px} h3{margin:0 0 8px}</style>
</head><body><h1>ChartFocus blind audit</h1><p>只根据图片和问题作答，不要查看 reference_answers.jsonl。先在 blind_review.csv 填写 my_entity / my_values / my_unit / my_operation / my_answer；全部填完后，再打开 reference_answers.jsonl 对照，填写 readable / entity_ok / unit_ok / operation_ok / answer_ok。</p>""" + "\n".join(cards) + "</body></html>"
    html_path.write_text(page)

    report = {
        "n": len(selected),
        "quotas": QUOTAS,
        "by_operation": dict(Counter(r["operation"] for r in selected)),
        "by_chart_type": dict(Counter(r["chart_type"] for r in selected)),
        "unique_parents": len({r["parent_chart_id"] for r in selected}),
        "excluded_g0_manual": len(seen),
        "source": str(src),
        "files": {
            "blind": str(blind_path),
            "reference": str(ref_path),
            "audit_csv": str(csv_path),
            "html": str(html_path),
        },
        "notes": [
            "blind items hide answer, table, evidence, expression and operation",
            "reference answers are in a separate file and must not be opened during blind review",
            "reviewer first records my_entity, my_values, my_unit, my_operation, my_answer from the image and question only",
            "after all 100 first-pass answers are recorded, compare with reference_answers.jsonl",
            "five criteria: readable, entity_ok, unit_ok, operation_ok, answer_ok",
            "100 samples are not a full 2000-question review",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for p in [blind_path, ref_path, html_path, report_path]:
        os.chmod(p, 0o444)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
