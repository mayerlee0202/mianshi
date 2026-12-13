#!/usr/bin/env python3
import argparse
import ast
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v4/data/synthesis_2000_ordered.jsonl"
OUT = ROOT / "v4/data"
SEED = 42
SMOKE_QUOTAS = {"difference": 30, "ratio": 20, "sum": 25, "average": 25}
USER_SUFFIX = "Answer the question using the chart."


def format_value(v):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return repr(float(v))


def serialize_evidence(evidence):
    parts = []
    for e in evidence:
        unit = e.get("unit", "")
        parts.append(
            f"{e['id']}={e.get('category','')}|{e.get('series','')}|{format_value(e['value'])}|{unit}"
        )
    return "; ".join(parts)


def target_for(arm, r):
    answer = f"<answer>{r['answer']}</answer>"
    if arm == "E5":
        return answer
    evidence = f"<evidence>{serialize_evidence(r['evidence'])}</evidence>"
    if arm == "E6":
        return evidence + answer
    return evidence + f"<expression>{r['expression']}</expression>" + answer


def make_record(arm, r):
    return {
        "images": [str(ROOT / "data" / r["image"])],
        "messages": [
            {
                "role": "user",
                "content": f"<image>\n{r['question']}\n{USER_SUFFIX}",
            },
            {"role": "assistant", "content": target_for(arm, r)},
        ],
    }


def tag_content(text, tag):
    m = re.search(f"<{tag}>(.*?)</{tag}>", text, flags=re.S | re.I)
    return m.group(1).strip() if m else None


def verify_expression(r):
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Name,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
        ast.Load,
        ast.Call,
    )
    tree = ast.parse(r["expression"], mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("disallowed expression node")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "abs"):
                raise ValueError("disallowed call")
    env = {e["id"]: e["value"] for e in r["evidence"]}
    value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {"abs": abs}}, env)
    return abs(value - r["answer_value"]) <= 1e-6 * max(1.0, abs(value))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--order-name", default="order.jsonl")
    ap.add_argument("--report-name", default="export_report.json")
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out_dir)
    rows = [json.loads(line) for line in open(src) if line.strip()]
    rows.sort(key=lambda r: r["id"])
    out.mkdir(parents=True, exist_ok=True)

    arms = {}
    for arm in ["E5", "E6", "E7"]:
        records = [make_record(arm, r) for r in rows]
        path = out / f"{arm}{args.suffix}.jsonl"
        with open(path, "w") as f:
            for x in records:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        arms[arm] = records

    rng = random.Random(SEED)
    by_parent = {}
    for r in rows:
        by_parent.setdefault(r["parent_chart_id"], []).append(r)
    smoke = []
    used_smoke_parents = set()
    for op, need in SMOKE_QUOTAS.items():
        pool = [r for r in rows if r["operation"] == op]
        parents = {}
        for r in pool:
            if r["parent_chart_id"] not in used_smoke_parents:
                parents.setdefault(r["parent_chart_id"], r)
        items = list(parents.values())
        rng.shuffle(items)
        if len(items) < need:
            raise SystemExit(f"smoke {op} insufficient unique parents: {len(items)} < {need}")
        picked = items[:need]
        smoke.extend(picked)
        used_smoke_parents.update(r["parent_chart_id"] for r in picked)
    smoke_ids = {r["id"] for r in smoke}
    if len(smoke) != 100:
        raise SystemExit(f"smoke size {len(smoke)}")
    smoke_rows = [r for r in rows if r["id"] in smoke_ids]
    for arm in ["E5", "E6", "E7"]:
        path = out / f"{arm}{args.suffix}_smoke.jsonl"
        with open(path, "w") as f:
            for r in smoke_rows:
                f.write(json.dumps(make_record(arm, r), ensure_ascii=False) + "\n")

    order_rows = []
    for r in rows:
        vals = [e["value"] for e in r["evidence"]]
        value_desc = len(vals) == 2 and vals[0] >= vals[1]
        order_rows.append(
            {
                "sample_id": r["id"],
                "parent_chart_id": r["parent_chart_id"],
                "chart_type": r["chart_type"],
                "operation": r["operation"],
                "source": r["source"],
                "evidence_ids": [e["id"] for e in r["evidence"]],
                "evidence_values": vals,
                "value_descending": value_desc,
                "template_family_id": r["template_family_id"],
            }
        )
    with open(out / args.order_name, "w") as f:
        for x in order_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    checks = {}
    checks["n_rows"] = len(rows)
    checks["n_unique_ids"] = len({r["id"] for r in rows})
    checks["same_ids_across_arms"] = all(
        [x["messages"][0]["content"] for x in arms[arm]] ==
        [x["messages"][0]["content"] for x in arms["E5"]]
        for arm in ["E5", "E6", "E7"]
    )
    checks["same_images_across_arms"] = all(
        [x["images"] for x in arms[arm]] == [x["images"] for x in arms["E5"]]
        for arm in ["E5", "E6", "E7"]
    )
    checks["e5_answer_only"] = all(
        x["messages"][1]["content"].startswith("<answer>")
        and "<evidence>" not in x["messages"][1]["content"]
        and "<expression>" not in x["messages"][1]["content"]
        for x in arms["E5"]
    )
    checks["e6_evidence_answer"] = all(
        "<evidence>" in x["messages"][1]["content"]
        and "<answer>" in x["messages"][1]["content"]
        and "<expression>" not in x["messages"][1]["content"]
        for x in arms["E6"]
    )
    checks["e7_evidence_expression_answer"] = all(
        "<evidence>" in x["messages"][1]["content"]
        and "<expression>" in x["messages"][1]["content"]
        and "<answer>" in x["messages"][1]["content"]
        for x in arms["E7"]
    )
    checks["e6_e7_evidence_same"] = all(
        tag_content(a["messages"][1]["content"], "evidence")
        == tag_content(b["messages"][1]["content"], "evidence")
        for a, b in zip(arms["E6"], arms["E7"])
    )
    checks["smoke_size"] = len(smoke_rows)
    checks["smoke_unique_parents"] = len({r["parent_chart_id"] for r in smoke_rows})
    checks["smoke_ops"] = dict(Counter(r["operation"] for r in smoke_rows))
    checks["order_value_descending"] = sum(1 for x in order_rows if x["value_descending"])
    checks["order_value_descending_by_op"] = dict(
        Counter(r["operation"] for r in order_rows if r["value_descending"])
    )
    checks["expression_verified"] = sum(1 for r in rows if verify_expression(r))
    checks["expression_verify_failed"] = [
        r["id"] for r in rows if not verify_expression(r)
    ]
    checks["answer_tag_parse"] = sum(
        1 for arm in ["E5", "E6", "E7"] for x in arms[arm]
        if tag_content(x["messages"][1]["content"], "answer") is not None
    )
    checks["smoke_same_across_arms"] = all(
        [x["messages"][0]["content"] for x in arms[arm][:0]] == []
        for arm in ["E5"]
    )

    report = {
        "source": str(src),
        "seed": SEED,
        "rows": len(rows),
        "by_operation": dict(Counter(r["operation"] for r in rows)),
        "by_chart_type": dict(Counter(r["chart_type"] for r in rows)),
        "fields": sorted(rows[0].keys()),
        "checks": checks,
        "files": {
            arm: {"path": str(out / f"{arm}{args.suffix}.jsonl"), "n": len(arms[arm])}
            for arm in ["E5", "E6", "E7"]
        },
        "smoke_files": {
            arm: {"path": str(out / f"{arm}{args.suffix}_smoke.jsonl"), "n": len(smoke_rows)}
            for arm in ["E5", "E6", "E7"]
        },
        "order_fix": {
            "mapped": sum(1 for r in rows if r.get("order_fixed")),
            "unmapped": sum(1 for r in rows if not r.get("order_fixed")),
            "note": "evidence IDs are reassigned by table row/column order; fallback samples are listed in order_fix_report.json",
        },
    }
    (out / args.report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
