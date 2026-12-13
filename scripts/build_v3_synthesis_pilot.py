#!/usr/bin/env python3
import ast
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
from rapidocr_onnxruntime import RapidOCR

DATA_ROOT = Path("/mnt/hdd/lhy/mianshi/data")
V3 = Path("/mnt/hdd/lhy/mianshi/v3")
ALLOCATION = V3 / "manifests" / "parent_allocation.jsonl"
TEMPLATES = V3 / "manifests" / "template_families.json"
OUT_DIR = V3 / "data" / "synthesis_pilot"
SEED = 42
QUOTAS = {"difference": 60, "ratio": 40, "sum": 50, "average": 50}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_rng(tag):
    digest = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def parse_num(raw):
    if raw is None:
        return None, None
    s = str(raw).strip()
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


def decimals(raw):
    s = str(raw).strip().replace("%", "").replace(",", "")
    if "." in s:
        return len(s.split(".")[1])
    return 0


def clean_label(x):
    s = re.sub(r"\s+", " ", str(x).strip())
    return s.strip(" ,;:").strip()


def bad_label(x):
    s = clean_label(x)
    if len(s) < 2 or s.lower() in ("nan", "none", "null"):
        return True
    if re.search(r"(?i)\b(the|and|of|to|in|for|with|at|by|from|about|than)$", s):
        return True
    if s.count("(") != s.count(")"):
        return True
    if re.fullmatch(r"\d+\.\d+", s):
        return True
    return False


_OCR = None
_OCR_CACHE = {}


def ocr_text(image_path):
    global _OCR
    if image_path in _OCR_CACHE:
        return _OCR_CACHE[image_path]
    if _OCR is None:
        _OCR = RapidOCR()
    try:
        res, _ = _OCR(str(image_path))
    except Exception:
        res = None
    texts = []
    for item in res or []:
        try:
            texts.append(str(item[1]))
        except Exception:
            continue
    norm = normalize_ocr(" ".join(texts))
    _OCR_CACHE[image_path] = norm
    return norm


def normalize_ocr(s):
    s = s.lower().replace(" ", "").replace(",", "")
    s = s.replace("%", "").replace("$", "").replace("€", "").replace("£", "")
    return s


def value_visible(value, text):
    variants = {
        f"{value:g}",
        f"{value:.1f}",
        f"{value:.2f}",
        str(int(round(value))) if abs(value - round(value)) < 1e-9 else f"{value:g}",
    }
    for v in variants:
        if normalize_ocr(v) in text:
            return True
    return False


def unit_from_label(label):
    s = str(label)
    if "%" in s:
        return "%"
    m = re.search(r"(?i)\b(millions?|billions?|thousands?)\b", s)
    if m:
        return m.group(1).lower().rstrip("s")
    if re.search(r"(?i)\bdollars?\b", s):
        return "dollars"
    return ""


def chart_annotation(chart_id):
    path = DATA_ROOT / "ChartQA" / "ChartQA Dataset" / "train" / "annotations" / f"{chart_id}.json"
    if not path.exists():
        return None
    try:
        a = json.loads(path.read_text())
    except Exception:
        return None
    models = a.get("models")
    if not isinstance(models, list) or not models:
        return None
    if a.get("type") == "pie":
        out = []
        for m in models:
            if not isinstance(m, dict):
                continue
            label = str(m.get("text_label") or m.get("name") or "")
            val, _ = parse_num(m.get("value"))
            if label and val is not None:
                out.append((label, val))
        return {"type": "pie", "items": out}
    values = []
    for m in models:
        if not isinstance(m, dict):
            continue
        for y in m.get("y") or []:
            v, _ = parse_num(y)
            if v is not None:
                values.append(v)
    return {"type": "xy", "values": values} if values else None


def annotation_consistent(cells, ann):
    if ann is None:
        return True
    if ann["type"] == "pie":
        matched = 0
        for c in cells:
            label = c["row"].lower()
            for alabel, aval in ann["items"]:
                al = alabel.lower()
                if label in al or al in label:
                    matched += 1
                    if abs(c["value"] - aval) > 0.02 * max(abs(aval), 1e-9):
                        return False
        return True
    if not ann["values"]:
        return True
    matched = 0
    for c in cells:
        if any(abs(c["value"] - v) <= 0.02 * max(abs(v), 1e-9) for v in ann["values"]):
            matched += 1
    return matched / len(cells) >= 0.5


def read_cells(table_path):
    try:
        df = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    except Exception:
        return None
    if df.shape[0] == 0 or df.shape[1] < 2 or df.shape[0] > 30 or df.shape[1] > 12:
        return None
    index_col = df.columns[0]
    cells = []
    for _, row in df.iterrows():
        row_label = clean_label(row[index_col])
        if not row_label or bad_label(row_label):
            continue
        for col in df.columns[1:]:
            col_label = clean_label(col)
            if bad_label(col_label):
                continue
            raw = str(row[col]).strip()
            v, unit = parse_num(raw)
            if v is None:
                continue
            if decimals(raw) > 2:
                continue
            if not unit:
                unit = unit_from_label(col_label)
            cells.append(
                {
                    "row": row_label,
                    "col": col_label,
                    "raw": raw,
                    "value": v,
                    "unit": unit,
                }
            )
    return cells


def same_unit(a, b):
    return a["unit"] == b["unit"]


def candidate_pairs(cells):
    cells = [c for c in cells if decimals(c["raw"]) <= 2]
    by_row = defaultdict(list)
    by_col = defaultdict(list)
    for c in cells:
        by_row[c["row"]].append(c)
        by_col[c["col"]].append(c)
    pairs = []
    for row, row_cells in by_row.items():
        row_cells = sorted(row_cells, key=lambda c: c["col"])
        for i in range(len(row_cells)):
            for j in range(i + 1, len(row_cells)):
                a, b = row_cells[i], row_cells[j]
                if same_unit(a, b):
                    if a["col"] == b["col"] or "nan" in row.lower():
                        continue
                    pairs.append(
                        {
                            "a": a,
                            "b": b,
                            "context": f"{row}",
                            "a_label": a["col"],
                            "b_label": b["col"],
                        }
                    )
    for col, col_cells in by_col.items():
        col_cells = sorted(col_cells, key=lambda c: c["row"])
        for i in range(len(col_cells)):
            for j in range(i + 1, len(col_cells)):
                a, b = col_cells[i], col_cells[j]
                if same_unit(a, b):
                    if a["row"] == b["row"] or "nan" in col.lower():
                        continue
                    pairs.append(
                        {
                            "a": a,
                            "b": b,
                            "context": f"the {col} column",
                            "a_label": a["row"],
                            "b_label": b["row"],
                        }
                    )
    return pairs


def format_value(v, unit):
    if abs(v - round(v)) < 1e-9:
        s = str(int(round(v)))
    else:
        s = f"{v:.2f}".rstrip("0").rstrip(".")
    if unit in ("%", "pp"):
        s += unit
    elif unit:
        s += " " + unit
    return s


def build_question(operation, a_label, b_label, context, templates, seen=True):
    family = templates[operation]["seen" if seen else "unseen"]
    t = family[random.randrange(len(family))]
    return t["template"].format(a=a_label, b=b_label, context=context), t["id"]


def make_candidate(operation, a, b, context, a_label, b_label, templates):
    if operation == "difference":
        if a["value"] < b["value"]:
            a, b = b, a
            a_label, b_label = b_label, a_label
        computed = a["value"] - b["value"]
        if abs(computed) <= 1e-12:
            return None
        expr = "a-b"
        unit = a["unit"] or b["unit"]
        if unit == "%":
            unit = "pp"
    elif operation == "sum":
        computed = a["value"] + b["value"]
        expr = "a+b"
        unit = a["unit"] or b["unit"]
    elif operation == "average":
        computed = (a["value"] + b["value"]) / 2
        expr = "(a+b)/2"
        unit = a["unit"] or b["unit"]
    elif operation == "ratio":
        if b["value"] == 0 or a["value"] == 0:
            return None
        computed = a["value"] / b["value"]
        expr = "a/b"
        unit = ""
    else:
        return None
    answer = format_value(computed, unit)
    q, family_id = build_question(operation, a_label, b_label, context, templates)
    evidence = [
        {
            "id": "a",
            "category": a["row"],
            "series": a["col"],
            "value": a["value"],
            "unit": a["unit"],
        },
        {
            "id": "b",
            "category": b["row"],
            "series": b["col"],
            "value": b["value"],
            "unit": b["unit"],
        },
    ]
    return {
        "question": q,
        "operation": operation,
        "expression": expr,
        "answer": answer,
        "answer_value": computed,
        "unit": unit,
        "evidence": evidence,
        "template_family_id": family_id,
        "template_seen": True,
    }


def verify(expr, evidence, answer_value):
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
    )
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"disallowed node {type(node).__name__}")
    env = {e["id"]: e["value"] for e in evidence}
    value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, env)
    if not math.isfinite(value):
        raise ValueError("non-finite")
    if abs(value - answer_value) > 1e-6 * max(1.0, abs(value)):
        raise ValueError("answer mismatch")
    return True


def main():
    allocations = [json.loads(line) for line in open(ALLOCATION) if line.strip()]
    s_parents = [x for x in allocations if x["pool"] == "S"]
    templates = json.loads(TEMPLATES.read_text())["operations"]
    random.seed(SEED)
    rng = random.Random(SEED)
    shuffled = s_parents[:]
    rng.shuffle(shuffled)

    used = set()
    accepted = []
    rejected = []
    annotations = {}
    image_texts = {}
    reasons = Counter()
    for operation, quota in QUOTAS.items():
        need = quota
        for parent in shuffled:
            if need == 0:
                break
            sha = parent["parent_chart_id"]
            if sha in used:
                continue
            if operation not in parent.get("operations_feasible", []):
                continue
            table_path = DATA_ROOT / parent["table_path"]
            cells = read_cells(table_path)
            if not cells:
                reasons["table_unusable"] += 1
                continue
            if sha not in annotations:
                annotations[sha] = chart_annotation(parent["chart_id"])
            if not annotation_consistent(cells, annotations[sha]):
                reasons["annotation_mismatch"] += 1
                continue
            pairs = candidate_pairs(cells)
            if not pairs:
                reasons["no_pair"] += 1
                continue
            made = None
            for pair in pairs:
                cand = make_candidate(
                    operation,
                    pair["a"],
                    pair["b"],
                    pair["context"],
                    pair["a_label"],
                    pair["b_label"],
                    templates,
                )
                if cand is None:
                    continue
                try:
                    verify(cand["expression"], cand["evidence"], cand["answer_value"])
                except Exception:
                    continue
                img_path = DATA_ROOT / parent["image"]
                if sha not in image_texts:
                    image_texts[sha] = ocr_text(img_path)
                text = image_texts[sha]
                if not text:
                    reasons["ocr_empty"] += 1
                    continue
                if not all(value_visible(e["value"], text) for e in cand["evidence"]):
                    reasons["ocr_value_missing"] += 1
                    continue
                made = cand
                break
            if made is None:
                reasons["generation_failed"] += 1
                continue
            item = {
                "id": f"v3_pilot_{len(accepted) + 1:04d}",
                "parent_chart_id": sha,
                "chart_id": parent["chart_id"],
                "image": parent["image"],
                "chart_type": parent["chart_type"],
                "table_path": parent["table_path"],
                "table_sha256": parent["table_sha256"],
                "source": "synthetic",
                "has_process_label": True,
                "has_evidence": True,
                "has_expression": True,
                "target_mode": "evidence_expression_answer",
                **made,
            }
            accepted.append(item)
            used.add(sha)
            need -= 1
        if need:
            reasons[f"quota_unfilled_{operation}"] += need

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "pilot_200.jsonl"
    rejected_path = OUT_DIR / "rejected.jsonl"
    for p in [path, rejected_path]:
        if p.exists():
            os.chmod(p, 0o644)
    with open(path, "w") as f:
        for x in accepted:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(rejected_path, "w") as f:
        for x in rejected:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/build_v3_synthesis_pilot.py",
        "allocation_sha256": sha256_file(ALLOCATION),
        "templates_sha256": sha256_file(TEMPLATES),
        "seed": SEED,
        "requested": QUOTAS,
        "accepted": len(accepted),
        "accepted_by_operation": dict(Counter(x["operation"] for x in accepted)),
        "accepted_by_chart_type": dict(Counter(x["chart_type"] for x in accepted)),
        "unique_parents": len({x["parent_chart_id"] for x in accepted}),
        "rejection_reasons": dict(reasons),
        "files": {
            "accepted": str(path),
            "accepted_sha256": sha256_file(path),
            "rejected": str(rejected_path),
            "rejected_sha256": sha256_file(rejected_path),
        },
        "notes": [
            "only S parents and seen template families are used",
            "values with more than two decimals are excluded",
            "one question per parent in this pilot",
            "automated verifier checks expression execution and answer match",
        ],
    }
    report_path = OUT_DIR / "pilot_report.json"
    if report_path.exists():
        os.chmod(report_path, 0o644)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for p in [path, rejected_path, report_path]:
        os.chmod(p, 0o444)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
