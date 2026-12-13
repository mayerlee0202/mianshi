#!/usr/bin/env python3
import csv
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v4/data/clean_v2/synthesis_2000_clean_v2.jsonl"
CLEAN_V1 = ROOT / "v4/data/clean/synthesis_2000_clean.jsonl"
ORDERED = ROOT / "v4/data/synthesis_2000_ordered.jsonl"
AUDIT_OLD = ROOT / "v4/audit/blind_items.jsonl"
AUDIT_CLEAN = ROOT / "v4/audit_clean/blind_items.jsonl"
CHANGES_V1 = ROOT / "v4/data/clean/cleaning_changes.jsonl"
CHANGES_V2 = ROOT / "v4/data/clean_v2/cleaning_changes_v2.jsonl"
FOLLOWUP = ROOT / "v4/audit/followup.csv"
OUT = ROOT / "v4/audit_v2"
SEED = 20261215
OP_TARGET = {"difference": 30, "ratio": 20, "sum": 25, "average": 25}
CHART_TARGET = {"pie": 10, "line": 10, "bar": 80}


def load_ids(path):
    return [json.loads(line)["id"] for line in open(path) if line.strip()]


def main():
    rows = [json.loads(line) for line in open(SRC) if line.strip()]
    by_id = {r["id"]: r for r in rows}
    v1 = {json.loads(line)["id"]: json.loads(line) for line in open(CLEAN_V1) if line.strip()}
    ordered = {json.loads(line)["id"]: json.loads(line) for line in open(ORDERED) if line.strip()}

    prior_ids = set(load_ids(AUDIT_OLD)) | set(load_ids(AUDIT_CLEAN))
    prior_parents = set()
    for i in prior_ids:
        r = by_id.get(i) or v1.get(i) or ordered.get(i)
        if r:
            prior_parents.add(r["parent_chart_id"])

    changed_ids = set()
    for line in open(CHANGES_V1):
        x = json.loads(line)
        changed_ids.add(x.get("old_id") or x.get("id"))
        changed_ids.add(x.get("new_id"))
    for line in open(CHANGES_V2):
        x = json.loads(line)
        changed_ids.add(x.get("old_id") or x.get("id"))
        changed_ids.add(x.get("new_id"))
    for x in csv.DictReader(open(FOLLOWUP, encoding="utf-8-sig")):
        changed_ids.add(x["id"])
    changed_ids.discard(None)
    changed_parents = set()
    for i in changed_ids:
        r = by_id.get(i) or v1.get(i)
        if r:
            changed_parents.add(r["parent_chart_id"])

    excluded = prior_parents | changed_parents
    parent_rows = defaultdict(list)
    for r in rows:
        if r["parent_chart_id"] not in excluded:
            parent_rows[r["parent_chart_id"]].append(r)
    parent_ids = list(parent_rows)
    print(f"prior_parents={len(prior_parents)} changed_parents={len(changed_parents)} excluded={len(excluded)} pool_parents={len(parent_ids)}")

    selected = None
    for attempt in range(50000):
        rng = random.Random(SEED + attempt)
        parents = parent_ids[:]
        rng.shuffle(parents)
        used = set()
        chosen = []
        op_count = Counter()
        chart_count = Counter()
        ok = True
        for chart in ("pie", "line"):
            need = CHART_TARGET[chart]
            for p in parents:
                if p in used or chart_count[chart] >= need:
                    continue
                opts = [r for r in parent_rows[p] if r["chart_type"] == chart and op_count[r["operation"]] < OP_TARGET[r["operation"]]]
                if not opts:
                    continue
                r = rng.choice(opts)
                chosen.append(r)
                used.add(p)
                op_count[r["operation"]] += 1
                chart_count[chart] += 1
            if chart_count[chart] != need:
                ok = False
                break
        if not ok:
            continue
        for op, need in OP_TARGET.items():
            for p in parents:
                if op_count[op] >= need:
                    break
                if p in used:
                    continue
                opts = [r for r in parent_rows[p] if r["chart_type"] == "bar" and r["operation"] == op]
                if not opts:
                    continue
                r = rng.choice(opts)
                chosen.append(r)
                used.add(p)
                op_count[op] += 1
                chart_count["bar"] += 1
            if op_count[op] != need:
                ok = False
                break
        if ok and len(chosen) == 100 and chart_count == Counter(CHART_TARGET) and op_count == Counter(OP_TARGET):
            selected = chosen
            print("sampling_attempts", attempt + 1)
            break
    if selected is None:
        raise SystemExit("could not satisfy chart/op targets after exclusions")

    selected.sort(key=lambda r: r["id"])
    assert len({r["id"] for r in selected}) == 100
    assert len({r["parent_chart_id"] for r in selected}) == 100
    assert not ({r["parent_chart_id"] for r in selected} & prior_parents)
    assert not ({r["parent_chart_id"] for r in selected} & changed_parents)

    OUT.mkdir(parents=True, exist_ok=True)
    blind_path = OUT / "blind_items.jsonl"
    ref_path = OUT / "reference_answers.jsonl"
    csv_path = OUT / "blind_review.csv"
    html_path = OUT / "blind_review.html"
    report_path = OUT / "sampling_report.json"
    for p in [blind_path, ref_path, csv_path, html_path, report_path]:
        if p.exists():
            p.chmod(0o644)

    blind = []
    refs = []
    for r in selected:
        blind.append({
            "id": r["id"], "image": r["image"], "chart_type": r["chart_type"],
            "question": r["question"], "parent_chart_id": r["parent_chart_id"],
            "operation": r["operation"],
        })
        refs.append({
            "id": r["id"], "image": r["image"], "chart_type": r["chart_type"],
            "operation": r["operation"], "question": r["question"],
            "answer": r["answer"], "answer_value": r["answer_value"],
            "evidence": r["evidence"], "expression": r["expression"],
            "table_path": r["table_path"], "template_family_id": r["template_family_id"],
        })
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
    page = """<!doctype html><html><head><meta charset="utf-8"><title>ChartFocus blind audit v2</title>
<style>body{font-family:sans-serif;max-width:1200px;margin:20px auto}.card{border:1px solid #ccc;padding:12px;margin:16px 0}img{max-width:100%;max-height:480px}h3{margin:0 0 8px}</style>
</head><body><h1>ChartFocus blind audit v2</h1><p>只根据图片和问题作答，不要查看 reference_answers.jsonl。先填 my_*，全部完成后对照参考标注填五项。</p>""" + "\n".join(cards) + "</body></html>"
    html_path.write_text(page)

    regression = []
    seen = set()
    for line in open(CHANGES_V1):
        x = json.loads(line)
        cid = x.get("new_id") or x.get("id")
        if cid in by_id and cid not in seen:
            seen.add(cid)
            r = by_id[cid]
            regression.append({"id": cid, "original_id": x.get("old_id") or x.get("id"), "action": x.get("action"), "reason": x.get("reason", ""), **{k: r[k] for k in ["parent_chart_id", "image", "chart_type", "question", "operation", "answer", "unit"]}})
    for x in csv.DictReader(open(FOLLOWUP, encoding="utf-8-sig")):
        cid = x["id"]
        if cid in by_id and cid not in seen:
            seen.add(cid)
            r = by_id[cid]
            regression.append({"id": cid, "original_id": cid, "action": x["action"], "reason": x["reason"], **{k: r[k] for k in ["parent_chart_id", "image", "chart_type", "question", "operation", "answer", "unit"]}})
    for line in open(CHANGES_V2):
        x = json.loads(line)
        cid = x.get("new_id") or x.get("id")
        if cid in by_id and cid not in seen:
            seen.add(cid)
            r = by_id[cid]
            regression.append({"id": cid, "original_id": x.get("old_id") or x.get("id"), "action": x.get("action"), "reason": x.get("reason", ""), **{k: r[k] for k in ["parent_chart_id", "image", "chart_type", "question", "operation", "answer", "unit"]}})
    with open(OUT / "regression_fixed.jsonl", "w") as f:
        for x in regression:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT / "regression_fixed.csv", "w", newline="") as f:
        fields = ["id", "original_id", "action", "reason", "parent_chart_id", "image", "chart_type", "question", "operation", "answer", "unit"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for x in regression:
            w.writerow({k: x.get(k, "") for k in fields})

    report = {
        "n": len(selected),
        "unique_parents": len({r["parent_chart_id"] for r in selected}),
        "by_operation": dict(Counter(r["operation"] for r in selected)),
        "by_chart_type": dict(Counter(r["chart_type"] for r in selected)),
        "prior_parents": len(prior_parents),
        "changed_parents": len(changed_parents),
        "excluded_parents": len(excluded),
        "pool_parents": len(parent_ids),
        "excluded_prior_overlap": 0,
        "excluded_changed_overlap": 0,
        "regression_fixed": len(regression),
        "files": {
            "blind": str(blind_path), "reference": str(ref_path),
            "audit_csv": str(csv_path), "html": str(html_path),
            "regression": str(OUT / "regression_fixed.jsonl"),
        },
        "notes": [
            "all parents from the previous two blind audits are excluded",
            "parents of all changed/fixed samples are excluded from blind and listed in regression_fixed",
            "chart coverage is pie 10 / line 10 / bar 80",
            "operation quotas are 30/20/25/25",
            "100 samples are not a full 2000-question review",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
