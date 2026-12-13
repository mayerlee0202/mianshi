#!/usr/bin/env python3
import argparse
import ast
import csv
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
DEFAULT_ANNOTATIONS = DATA_ROOT / "processed" / "interventions" / "annotation_template.csv"
DEFAULT_OUT = DATA_ROOT / "processed" / "interventions" / "validation"
ARITHMETIC_OPS = {"difference", "sum", "average", "ratio", "percentage_change", "percentage_share"}
NON_ARITHMETIC_OPS = {"comparison", "argmax", "argmin", "lookup", "count", "other"}
ALL_OPS = ARITHMETIC_OPS | NON_ARITHMETIC_OPS


def norm_text(x):
    return re.sub(r"\s+", " ", str(x).strip().lower())


def parse_num(x):
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    if s.endswith("%"):
        s = s[:-1]
    s = s.replace(",", "")
    s = re.sub(r"[$€£¥]", "", s)
    s = re.sub(r"(?i)\s*(billion|million|thousand)$", "", s)
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*([GgMmBbKk])$", s)
    if m:
        s = m.group(1)
    try:
        return float(s)
    except ValueError:
        return None


def table_values(path):
    vals = []
    try:
        df = pd.read_csv(path)
        for c in df.columns:
            vals.append(str(c))
            vals.extend(str(v) for v in df[c].tolist())
    except Exception:
        pass
    return vals


def value_in_table(value, vals):
    v = parse_num(value)
    if v is not None:
        for raw in vals:
            x = parse_num(raw)
            if x is None:
                continue
            if abs(x - v) <= 0.02 * max(abs(x), abs(v), 1e-9):
                return True
        return False
    nv = norm_text(value)
    return any(norm_text(raw) == nv for raw in vals)


def check_expression(expr, evidence):
    tree = ast.parse(expr, mode="eval")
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
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"disallowed expression node: {type(node).__name__}")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    ids = {e["id"] for e in evidence}
    unknown = names - ids
    if unknown:
        raise ValueError(f"unknown variables: {sorted(unknown)}")
    env = {e["id"]: float(e["value"]) for e in evidence}
    value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, env)
    if not math.isfinite(value):
        raise ValueError("non-finite expression result")
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    path = Path(args.annotations)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        rows = list(csv.DictReader(open(path)))
    else:
        rows = [json.loads(line) for line in open(path) if line.strip()]

    pending, excluded, verified, rejected = [], [], [], []
    reasons = Counter()
    for r in rows:
        flag = norm_text(r.get("verified_computation", ""))
        if flag in {"", "pending"}:
            pending.append(r)
            reasons["pending"] += 1
            continue
        if flag in {"no", "false", "0", "exclude", "excluded"}:
            excluded.append(r)
            reasons["excluded"] += 1
            continue
        if flag not in {"yes", "true", "1"}:
            rejected.append({**r, "reason": f"invalid verified_computation: {flag}"})
            reasons["invalid_verified_flag"] += 1
            continue

        try:
            evidence = json.loads(r.get("evidence_json", ""))
            if not isinstance(evidence, list) or not evidence:
                raise ValueError("evidence_json must be a non-empty list")
            ids = [str(e.get("id", "")) for e in evidence]
            if any(not x for x in ids) or len(set(ids)) != len(ids):
                raise ValueError("evidence ids must be non-empty and unique")
            for e in evidence:
                if parse_num(e.get("value")) is None:
                    raise ValueError(f"invalid evidence value for {e.get('id')}")
            vals = table_values(DATA_ROOT / r["table_path"])
            for e in evidence:
                if not value_in_table(e["value"], vals):
                    raise ValueError(f"evidence value not found in table: {e['id']}={e['value']}")

            op = norm_text(r.get("operation", ""))
            if op not in ALL_OPS:
                raise ValueError(f"invalid operation: {op}")
            expr = str(r.get("expression", "")).strip()
            computed = None
            if op in ARITHMETIC_OPS:
                if not expr:
                    raise ValueError("arithmetic operation requires expression")
                computed = check_expression(expr, evidence)
                gold = parse_num(r["answer"])
                if gold is None:
                    raise ValueError("arithmetic operation requires numeric gold answer")
                if gold == 0:
                    ok = abs(computed) <= 1e-6
                else:
                    ok = abs(computed - gold) / abs(gold) <= 0.05
                if not ok:
                    raise ValueError(f"expression result {computed} does not match answer {gold}")
            elif expr:
                computed = check_expression(expr, evidence)

            verified.append({**r, "computed_value": computed})
            reasons["verified"] += 1
        except Exception as e:
            rejected.append({**r, "reason": f"{type(e).__name__}: {e}"})
            reasons["rejected"] += 1

    report = {
        "annotations": str(path),
        "n_rows": len(rows),
        "pending": len(pending),
        "excluded": len(excluded),
        "verified": len(verified),
        "rejected": len(rejected),
        "reasons": dict(reasons),
        "operation_counts": dict(Counter(norm_text(r.get("operation", "")) for r in verified)),
        "notes": [
            "only verified_computation=yes is checked",
            "evidence values must appear in the chart table",
            "arithmetic expressions are restricted to bound evidence ids and basic operators",
            "verified rows can be used for I3/I4; rejected rows need correction",
        ],
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for name, rows_out in [("verified.jsonl", verified), ("rejected.jsonl", rejected), ("pending.jsonl", pending), ("excluded.jsonl", excluded)]:
        p = out_dir / name
        if p.exists():
            os.chmod(p, 0o644)
        with open(p, "w") as f:
            for r in rows_out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
