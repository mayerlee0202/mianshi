#!/usr/bin/env python3
import ast
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v3/data/synthesis_2000/synthesis_2000.jsonl"
OUT = ROOT / "v4/data/synthesis_2000_ordered.jsonl"
REPORT = ROOT / "v4/data/order_fix_report.json"


def parse_num(x):
    if x is None:
        return None
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None
    s = s.strip("%").replace(",", "")
    s = re.sub(r"[$€£¥]", "", s)
    s = re.sub(r"(?i)\s*(billion|million|thousand)$", "", s)
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*[GgMmBbKk]$", s)
    if m:
        s = m.group(1)
    try:
        return float(s)
    except ValueError:
        return None


def norm_label(x):
    s = re.sub(r"\s+", " ", str(x).strip())
    return s.strip(" ,;:")


def find_positions(table_path, evidence):
    df = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    index_col = df.columns[0]
    rows = [norm_label(x) for x in df[index_col].tolist()]
    cols = [norm_label(c) for c in df.columns[1:]]
    pos = []
    for e in evidence:
        category = norm_label(e.get("category", ""))
        series = norm_label(e.get("series", ""))
        value = e.get("value")
        ri = rows.index(category) if category in rows else None
        ci = cols.index(series) if series in cols else None
        found = None
        if ri is not None and ci is not None:
            raw = df.iloc[ri][df.columns[ci + 1]]
            v = parse_num(raw)
            if v is not None and abs(v - value) <= 1e-6 * max(1.0, abs(value)):
                found = (ri, ci)
        if found is None:
            for r_i, row in df.iterrows():
                for c_i, col in enumerate(df.columns[1:]):
                    v = parse_num(row[col])
                    if v is not None and abs(v - value) <= 1e-6 * max(1.0, abs(value)):
                        if norm_label(row[index_col]) == category and norm_label(col) == series:
                            found = (int(r_i), c_i)
                            break
                if found:
                    break
        pos.append(found)
    return pos


def verify_expression(expr, evidence, answer_value):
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
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("disallowed node")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "abs"):
                raise ValueError("disallowed call")
    env = {e["id"]: e["value"] for e in evidence}
    value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {"abs": abs}}, env)
    return abs(value - answer_value) <= 1e-6 * max(1.0, abs(value))


def main():
    rows = [json.loads(line) for line in open(SRC) if line.strip()]
    out = []
    stats = Counter()
    details = []
    for r in rows:
        evidence = [dict(e) for e in r["evidence"]]
        try:
            positions = find_positions(ROOT / "data" / r["table_path"], evidence)
        except Exception as e:
            positions = [None] * len(evidence)
            stats["table_error"] += 1
        if any(p is None for p in positions):
            stats["unmapped"] += 1
            ordered = evidence
            order_fixed = False
        else:
            order = sorted(range(len(evidence)), key=lambda i: positions[i])
            ordered = [evidence[i] for i in order]
            order_fixed = True
            stats["mapped"] += 1
        old_ids = [e["id"] for e in evidence]
        new_ids = ["a", "b"]
        for e, new_id in zip(ordered, new_ids):
            e["id"] = new_id
        old_expr = r["expression"]
        if r["operation"] == "difference":
            new_expr = "abs(a-b)"
            stats["difference_abs"] += 1
        elif r["operation"] == "ratio":
            first_old = old_ids[ordered.index(evidence[0])] if False else None
            new_expr = "a/b" if ordered[0] is evidence[0] else "b/a"
            stats["ratio_adjusted"] += 1 if new_expr != old_expr else 0
        else:
            new_expr = old_expr
        try:
            ok = verify_expression(new_expr, ordered, r["answer_value"])
        except Exception:
            ok = False
        if not ok:
            stats["expression_failed"] += 1
            new_expr = old_expr
            ordered = evidence
            order_fixed = False
        new_row = dict(r)
        new_row["evidence"] = ordered
        new_row["expression"] = new_expr
        new_row["original_expression"] = old_expr
        new_row["order_fixed"] = order_fixed
        out.append(new_row)
        vals = [e["value"] for e in ordered]
        details.append(
            {
                "id": r["id"],
                "operation": r["operation"],
                "order_fixed": order_fixed,
                "value_descending": len(vals) == 2 and vals[0] >= vals[1],
                "old_expression": old_expr,
                "new_expression": new_expr,
            }
        )

    with open(OUT, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {
        "source": str(SRC),
        "output": str(OUT),
        "n": len(out),
        "mapped": stats["mapped"],
        "unmapped": stats["unmapped"],
        "table_error": stats["table_error"],
        "expression_failed": stats["expression_failed"],
        "difference_abs": stats["difference_abs"],
        "ratio_adjusted": stats["ratio_adjusted"],
        "value_descending_before": sum(1 for r in rows if len(r["evidence"]) == 2 and r["evidence"][0]["value"] >= r["evidence"][1]["value"]),
        "value_descending_after": sum(1 for d in details if d["value_descending"]),
        "by_operation_value_descending_after": dict(Counter(d["operation"] for d in details if d["value_descending"])),
        "details": details,
        "notes": [
            "evidence IDs are reassigned by table row/column order when mapping succeeds",
            "difference expressions use abs(a-b) to preserve the positive magnitude",
            "ratio expressions use b/a when table order reverses the original operands",
            "unmapped or expression-failed samples fall back to the original order and are counted",
        ],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
