#!/usr/bin/env python3
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
CLEAN_INDEX = DATA_ROOT / "processed" / "audit" / "clean_index.jsonl"
OUT_DIR = DATA_ROOT / "processed" / "reasoning_pilot"
SEED = 20261209
N_CANDIDATES = 200
OP_RE = re.compile(
    r"difference|minus|how much more|how much less|sum|total|add|addition|combined|average|mean|ratio|times",
    re.IGNORECASE,
)
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(x):
    s = str(x).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def parse_num(x):
    if x is None:
        return None
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None, None
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    s = s.replace(",", "")
    s = re.sub(r"[$€£¥]", "", s)
    s = re.sub(r"(?i)\s*(billion|million|thousand)$", "", s)
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*([GgMmBbKk])$", s)
    unit = ""
    if m:
        s = m.group(1)
        unit = m.group(2).upper()
    try:
        v = float(s)
    except ValueError:
        return None, None
    if pct:
        unit = "%"
    return v, unit


def table_cells(path):
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return None
    if df.shape[0] == 0 or df.shape[1] < 2 or df.shape[0] > 30 or df.shape[1] > 12:
        return None
    index_col = df.columns[0]
    cells = []
    for _, row in df.iterrows():
        row_label = str(row[index_col]).strip()
        if not row_label:
            continue
        for col in df.columns[1:]:
            raw = str(row[col]).strip()
            val, unit = parse_num(raw)
            if val is None:
                continue
            cells.append(
                {
                    "row": row_label,
                    "col": str(col).strip(),
                    "raw": raw,
                    "value": val,
                    "unit": unit,
                }
            )
    return cells


def match_labels(cells, question):
    q = norm_text(question)
    rows = sorted({c["row"] for c in cells if len(norm_text(c["row"])) >= 2 and norm_text(c["row"]) in q})
    cols = sorted({c["col"] for c in cells if len(norm_text(c["col"])) >= 2 and norm_text(c["col"]) in q})
    return rows, cols


def evidence_for(c, eid):
    parts = {"id": eid, "category": c["row"], "series": c["col"], "value": c["value"]}
    if c["unit"]:
        parts["unit"] = c["unit"]
    return parts


def try_expression(operation, vals):
    if operation == "difference":
        return vals[0] - vals[1]
    if operation == "sum":
        return sum(vals)
    if operation == "average":
        return sum(vals) / len(vals)
    if operation == "ratio":
        if vals[1] == 0:
            return None
        return vals[0] / vals[1]
    return None


def match_gold(computed, gold):
    if computed is None:
        return False
    if not math.isfinite(computed):
        return False
    if gold == 0:
        return abs(computed) <= 1e-6
    return abs(computed - gold) / abs(gold) <= 0.05


def op_from_question(q):
    ql = q.lower()
    if re.search(r"difference|minus|how much more|how much less", ql):
        return "difference"
    if re.search(r"average|mean", ql):
        return "average"
    if re.search(r"ratio|times", ql):
        return "ratio"
    if re.search(r"sum|total|add|addition|combined", ql):
        return "sum"
    return None


def build_one(r):
    gold, _ = parse_num(r["answer"])
    if gold is None:
        return None, "non_numeric_gold"
    op = op_from_question(r["question"])
    if op is None:
        return None, "no_operation"
    table_path = DATA_ROOT / "ChartQA" / "ChartQA Dataset" / "train" / "tables" / f"{r['chart_id']}.csv"
    cells = table_cells(table_path)
    if not cells:
        return None, "table_unusable"
    rows, cols = match_labels(cells, r["question"])
    combos = []
    if rows and cols:
        scoped = [c for c in cells if c["row"] in rows and c["col"] in cols]
        if len(scoped) >= 2:
            combos.append(scoped[:2])
    if len(rows) >= 2 and len(cols) == 1:
        scoped = [c for c in cells if c["row"] in rows and c["col"] == cols[0]]
        if len(scoped) >= 2:
            combos.append(scoped[:2])
    if len(cols) >= 2 and len(rows) == 1:
        scoped = [c for c in cells if c["col"] in cols and c["row"] == rows[0]]
        if len(scoped) >= 2:
            combos.append(scoped[:2])
    if op == "average" and re.search(r"all (the )?(numbers|values|bars)", r["question"], re.IGNORECASE):
        combos.append(cells[:])
    if not combos:
        return None, "no_entity_match"

    accepted = []
    for combo in combos:
        vals = [c["value"] for c in combo]
        if op in ("difference", "sum", "ratio") and len(vals) < 2:
            continue
        computed = try_expression(op, vals)
        if not match_gold(computed, gold):
            continue
        evidence = [evidence_for(c, chr(ord("a") + i)) for i, c in enumerate(combo)]
        if op == "difference":
            expr = "a-b"
        elif op == "sum":
            expr = "+".join(chr(ord("a") + i) for i in range(len(vals)))
        elif op == "average":
            expr = f"({' + '.join(chr(ord('a') + i) for i in range(len(vals)))})/{len(vals)}"
        else:
            expr = "a/b"
        accepted.append(
            {
                "evidence": evidence,
                "operation": op,
                "expression": expr,
                "computed": computed,
            }
        )
    if not accepted:
        return None, "expression_mismatch"
    if len(accepted) > 1:
        unique = {(a["operation"], tuple(e["value"] for e in a["evidence"])) for a in accepted}
        if len(unique) > 1:
            return None, "ambiguous"
    return accepted[0], "accepted"


def main():
    rows = [json.loads(line) for line in open(CLEAN_INDEX) if line.strip()]
    eval_shas = {
        r["image_sha256"]
        for r in rows
        if r.get("dataset") == "chartqa" and r.get("split") in ("val", "test") and r.get("image_sha256")
    }
    train = [
        r
        for r in rows
        if r.get("dataset") == "chartqa"
        and r.get("split") == "train"
        and r.get("usable")
        and r.get("image_sha256")
        and r["image_sha256"] not in eval_shas
        and OP_RE.search(r.get("question", ""))
    ]
    rng = random.Random(SEED)
    if len(train) > N_CANDIDATES:
        train = rng.sample(train, N_CANDIDATES)
    train.sort(key=lambda r: r["record_id"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    accepted_path = OUT_DIR / "accepted.jsonl"
    rejected_path = OUT_DIR / "rejected.jsonl"
    candidates_path = OUT_DIR / "candidates_200.jsonl"
    for p in [accepted_path, rejected_path, candidates_path]:
        if p.exists():
            os.chmod(p, 0o644)

    reasons = Counter()
    op_counts = Counter()
    accepted = []
    rejected = []
    with open(candidates_path, "w") as fc, open(accepted_path, "w") as fa, open(rejected_path, "w") as fr:
        for i, r in enumerate(train):
            item = {
                "id": r["record_id"],
                "chart_id": r["chart_id"],
                "source": r["source"],
                "chart_type": r["chart_type"],
                "image": r["image"],
                "question": r["question"],
                "answer": r["answer"],
            }
            fc.write(json.dumps(item, ensure_ascii=False) + "\n")
            built, reason = build_one(r)
            reasons[reason] += 1
            if built:
                out = {**item, **built}
                accepted.append(out)
                fa.write(json.dumps(out, ensure_ascii=False) + "\n")
                op_counts[built["operation"]] += 1
            else:
                rejected.append({**item, "reason": reason})
                fr.write(json.dumps({**item, "reason": reason}, ensure_ascii=False) + "\n")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_reasoning_pilot.py",
        "clean_index_sha256": sha256_file(CLEAN_INDEX),
        "seed": SEED,
        "candidates": len(train),
        "accepted": len(accepted),
        "yield": round(len(accepted) / len(train), 4) if train else 0,
        "accepted_by_operation": dict(op_counts),
        "rejection_reasons": dict(reasons),
        "notes": [
            "rule-based pilot; entity matching uses table row/column labels present in the question",
            "candidate accepted only if a generated expression matches the gold answer within 5%",
            "gold-answer matching can still admit semantically wrong evidence; manual audit is required",
        ],
    }
    (OUT_DIR / "pilot_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
