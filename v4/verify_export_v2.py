#!/usr/bin/env python3
import argparse
import ast
import csv
import json
import re
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
SRC = ROOT / "v4/data/clean_final/synthesis_2000_clean_final.jsonl"
DIR = ROOT / "v4/data/clean_final"
OUT_JSON = DIR / "export_verification_final.json"
OUT_CSV = DIR / "export_verification_final.csv"
ARMS = ["E5", "E6", "E7"]


def tag(text, name):
    m = re.search(f"<{name}>(.*?)</{name}>", text, flags=re.S | re.I)
    return m.group(1).strip() if m else None


def parse_evidence(text):
    if text is None:
        return None
    items = []
    for part in text.split("; "):
        if not part.strip():
            continue
        key, rest = part.split("=", 1)
        fields = rest.split("|")
        if len(fields) != 4:
            raise ValueError(f"bad evidence item: {part!r}")
        items.append({
            "id": key.strip(),
            "category": fields[0],
            "series": fields[1],
            "value": float(fields[2]),
            "unit": fields[3],
        })
    return items


def safe_eval(expr, evidence):
    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Load,
        ast.Call,
    )
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"disallowed node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "abs"):
                raise ValueError("disallowed call")
    env = {e["id"]: e["value"] for e in evidence}
    return eval(compile(tree, "<expr>", "eval"), {"__builtins__": {"abs": abs}}, env)


def close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--data-dir", default=str(DIR))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--out-csv", default=str(OUT_CSV))
    args = ap.parse_args()
    src = Path(args.src)
    data_dir = Path(args.data_dir)
    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    source = [json.loads(line) for line in open(src) if line.strip()]
    source.sort(key=lambda r: r["id"])
    failures = []
    rows = []
    counts = {"answer": 0, "evidence": 0, "expression": 0, "unit": 0}
    for arm in ARMS:
        records = [json.loads(line) for line in open(data_dir / f"{arm}.jsonl") if line.strip()]
        if len(records) != len(source):
            failures.append({"arm": arm, "reason": f"record count {len(records)} != {len(source)}"})
            continue
        for i, (r, rec) in enumerate(zip(source, records)):
            target = rec["messages"][1]["content"]
            user = rec["messages"][0]["content"]
            image = rec["images"][0]
            expected_user = f"<image>\n{r['question']}\nAnswer the question using the chart."
            answer_ok = tag(target, "answer") == r["answer"]
            counts["answer"] += 1
            evidence_ok = True
            expression_ok = True
            evidence_items = None
            if arm == "E5":
                evidence_ok = "<evidence>" not in target and "<expression>" not in target
                expression_ok = "<expression>" not in target
            else:
                evidence_items = parse_evidence(tag(target, "evidence"))
                evidence_ok = evidence_items == r["evidence"]
                if evidence_ok:
                    counts["evidence"] += len(evidence_items)
                    counts["unit"] += len(evidence_items)
                if arm == "E6":
                    expression_ok = "<expression>" not in target
                else:
                    expr = tag(target, "expression")
                    expression_ok = expr == r["expression"]
                    if expression_ok and evidence_items is not None:
                        try:
                            expression_ok = close(safe_eval(expr, evidence_items), r["answer_value"])
                        except Exception:
                            expression_ok = False
                    counts["expression"] += 1
            user_ok = user == expected_user
            image_ok = image == str(ROOT / "data" / r["image"])
            ok = bool(answer_ok and evidence_ok and expression_ok and user_ok and image_ok)
            if not ok:
                failures.append({
                    "arm": arm, "id": r["id"], "answer_ok": answer_ok,
                    "evidence_ok": evidence_ok, "expression_ok": expression_ok,
                    "user_ok": user_ok, "image_ok": image_ok,
                })
            rows.append({
                "arm": arm, "id": r["id"], "answer_ok": int(answer_ok),
                "evidence_ok": int(evidence_ok), "expression_ok": int(expression_ok),
                "user_ok": int(user_ok), "image_ok": int(image_ok), "status": "PASS" if ok else "FAIL",
            })
    smoke = {}
    for arm in ARMS:
        p = data_dir / f"{arm}_smoke.jsonl"
        smoke[arm] = sum(1 for line in open(p) if line.strip())
    report = {
        "source": str(src),
        "arms": ARMS,
        "n_source": len(source),
        "n_records": len(rows),
        "checks": counts,
        "smoke_counts": smoke,
        "failures": failures,
        "passed": not failures and all(v == 100 for v in smoke.values()),
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with open(out_csv, "w", newline="") as f:
        fields = ["arm", "id", "answer_ok", "evidence_ok", "expression_ok", "user_ok", "image_ok", "status"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
