#!/usr/bin/env python3
"""Full 974-lookup audit for scale/percent/zero/visibility issues using table+OCR.

Outputs deterministic flags separately from auto-uncertain cases. No auto row is
called a human pass; OCR/tables are development artifacts only.
"""
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
REP = V6 / "reports"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(V6 / "scripts"))
from chart_eval import get_tag, parse_evidence, parse_value, norm_unit, norm_text  # noqa: E402
import build_e10_data as b  # noqa: E402

OCR_CACHE = REP / "e10_lookup_ocr_cache.json"
ALLOWED_UNITS = {norm_unit(x) for x in ["", "%", "million", "billion", "thousand", "dollars", "USD", "pp"]}
PERCENT = norm_unit("%")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def norm_ocr(s):
    return re.sub(r"[\s,\u00a0\u202f]", "", str(s or "").lower())


def num_variants(v):
    vals = set()
    if abs(v - round(v)) < 1e-9:
        vals.add(str(int(round(v))))
    vals.add(f"{v:g}")
    # exact decimal representations used by source tables (e.g. 1.0, 37.0)
    for fmt in [".1f", ".2f"]:
        s = f"{v:{fmt}}".rstrip("0").rstrip(".")
        if s:
            vals.add(s)
    vals.add(f"{v:.1f}")
    vals.add(f"{v:.2f}")
    return sorted(vals, key=lambda x: (-len(x), x))


def find_numeric_matches(text, v):
    matches = []
    seen = set()
    for var in num_variants(v):
        pat = re.compile(r"(?<![0-9.])" + re.escape(var) + r"(?![0-9]|\.[0-9])")
        for m in pat.finditer(text):
            key = (m.start(), m.end())
            if key in seen:
                continue
            seen.add(key)
            tail = text[m.end():m.end() + 16]
            suffix = ""
            if tail.startswith("%"):
                suffix = "%"
            elif tail.startswith("percent"):
                suffix = "%"
            else:
                ms = re.match(r"(million|billion|thousand|k(?![a-z])|m(?![a-z])|b(?![a-z]))", tail)
                if ms:
                    suffix = ms.group(1)
            prefix = text[:m.start()]
            pure_context = not re.search(r"[a-z]", prefix)
            matches.append({"variant": var, "start": m.start(), "end": m.end(), "suffix": suffix, "tail": tail[:12], "prefix": prefix[-12:], "pure_context": pure_context})
    return sorted(matches, key=lambda x: x["start"])


def scale_unit(suffix):
    return {"k": "thousand", "thousand": "thousand", "m": "million", "million": "million", "b": "billion", "billion": "billion"}.get(suffix)


def main():
    idx = [json.loads(l) for l in open(V6 / "manifests/e10_a_index.jsonl") if l.strip()]
    data = load_jsonl(V6 / "data/e10_a.jsonl")
    ocr_cache = json.loads(OCR_CACHE.read_text())
    rows = []
    for i, m in enumerate(idx):
        if m["task_type"] != "lookup":
            continue
        raw = data[i]["messages"][1]["content"]
        ev_text = get_tag(raw, "evidence")
        item = parse_evidence(ev_text, allow_empty=False)[0]
        v = float(item["value"]); unit = norm_unit(m.get("unit", ""))
        ocr_info = ocr_cache.get(str(ROOT / "data" / m["image"]), {})
        ocr_items = ocr_info.get("items", [])
        ocr_item_norms = [norm_ocr(x.get("text", "")) for x in ocr_items if str(x.get("text", "")).strip()]
        # Table cell lookup
        tp = ROOT / "data" / m["table_path"]
        df = pd.read_csv(tp, dtype=str, keep_default_na=False)
        row_col = df.columns[0]
        col = None
        for c in df.columns[1:]:
            if c == item["series"]:
                col = c; break
        raw_cell = ""
        if col is not None:
            def nc(x): return norm_text(b._v3.clean_label(x)).replace("-", " ")
            tgt = nc(item["category"])
            for ri, cat in enumerate(df[row_col].tolist()):
                cnorm = nc(cat)
                if cnorm == tgt or cnorm.replace("-", " ") == tgt:
                    raw_cell = str(df.iloc[ri][col]).strip(); break
        parent_vals = []
        for c in df.columns[1:]:
            for x in df[c].tolist():
                s = str(x).strip()
                if s == "" or s.lower() == "nan" or re.fullmatch(r"0+(?:\.0+)?%?", s):
                    parent_vals.append((str(c), s))
        parent_zero_nan = len(parent_vals)
        flags = []; uncertain = []
        uncertain_zero = False
        if unit not in ALLOWED_UNITS:
            flags.append("unit_outside_schema")
        # target table cell checks
        raw_v, raw_unit = b._v3.parse_num(raw_cell) if raw_cell else (None, None)
        if raw_cell == "" or raw_cell.lower() == "nan" or raw_v is None:
            flags.append("table_target_missing_or_unparseable")
        else:
            if abs(float(raw_v) - v) > 1e-9 * max(1.0, abs(v)):
                flags.append("table_target_value_mismatch")
            raw_unit_norm = norm_unit(raw_unit)
            if raw_cell.endswith("%") and unit != PERCENT:
                flags.append("table_percent_unit_missing")
            if raw_unit_norm and raw_unit_norm not in (unit, "thousand" if raw_unit_norm == "k" else raw_unit_norm) and not (raw_unit_norm in ("K", "M", "B")):
                pass
            if re.search(r"(?i)^\s*-?0+(?:\.0+)?\s*%?$", raw_cell):
                uncertain_zero = True
            else:
                uncertain_zero = False
        # OCR numeric matching
        matches = []
        for oi, ot in enumerate(ocr_item_norms):
            for mt in find_numeric_matches(ot, v):
                mt["ocr_item_index"] = oi
                matches.append(mt)
        pure_matches = [mt for mt in matches if mt.get("pure_context")]
        exact_visible = bool(matches)
        suffix_mismatch = []
        for mt in pure_matches:
            suf = mt["suffix"]
            if suf == "%" and unit != PERCENT:
                suffix_mismatch.append("chart_percent_suffix_but_unit_not_percent")
            elif suf in ("k", "thousand") and unit != "thousand":
                suffix_mismatch.append("chart_thousand_suffix_but_unit_not_thousand")
            elif suf in ("m", "million") and unit != "million":
                suffix_mismatch.append("chart_million_suffix_but_unit_not_million")
            elif suf in ("b", "billion") and unit != "billion":
                suffix_mismatch.append("chart_billion_suffix_but_unit_not_billion")
        flags.extend(sorted(set(suffix_mismatch)))
        if matches and not pure_matches:
            uncertain.append("ocr_numeric_context_merged_with_text")
        # decimal/percent suffix check for sub-1 values only, in a pure numeric OCR label
        if unit != PERCENT and 0 < abs(v) < 1:
            pct_val = v * 100.0
            pms = []
            for oi, ot in enumerate(ocr_item_norms):
                for mt in find_numeric_matches(ot, pct_val):
                    if mt.get("pure_context") and mt.get("suffix") == "%":
                        pms.append(mt)
            if pms:
                flags.append("decimal_percent_scale_mismatch")
        # exact visibility / merged / rounded fallback
        merged_hit = False
        if not exact_visible:
            for ot in ocr_item_norms:
                for var in num_variants(v):
                    if var in ot:
                        merged_hit = True
                        break
                if merged_hit:
                    break
        if merged_hit and not exact_visible:
            uncertain.append("ocr_numeric_merged_or_partial")
        rounded_hits = []
        if not exact_visible:
            for rv in sorted({round(v), round(v, 1), round(v, 2)}):
                if abs(rv - v) <= 1e-12:
                    continue
                if any(find_numeric_matches(ot, rv) for ot in ocr_item_norms):
                    rounded_hits.append(rv)
            if rounded_hits:
                uncertain.append("visible_rounded_only_not_exact")
            if not merged_hit and not rounded_hits:
                uncertain.append("no_visible_exact_value_in_ocr")
        if uncertain_zero:
            uncertain.append("table_target_zero_requires_manual_review")
        # context visibility
        cat_norm = norm_ocr(item["category"])
        ser_norm = norm_ocr(item["series"])
        category_visible = bool(cat_norm and any(cat_norm in ot for ot in ocr_item_norms))
        series_visible = bool(ser_norm and any(ser_norm in ot for ot in ocr_item_norms))
        if not category_visible and not series_visible:
            uncertain.append("context_labels_not_confirmed_in_ocr")
        if len(matches) > 1:
            uncertain.append("numeric_value_multiple_ocr_occurrences")
        if parent_zero_nan > 0:
            uncertain.append("parent_table_contains_zero_or_nan_cells")
        # any suffix mismatch also uncertain? deterministic flag enough
        flags = sorted(set(flags))
        uncertain = sorted(set(uncertain))
        if flags:
            status = "flag"
        elif uncertain:
            status = "needs_manual_review"
        else:
            status = "auto_consistent_unconfirmed"
        rows.append({
            "sample_id": m["sample_id"], "parent_chart_id": m["parent_chart_id"], "chart_type": m["chart_type"],
            "image": m["image"], "question": m["question"], "answer": m["answer"], "unit": unit,
            "value": item["value"], "category": item["category"], "series": item["series"],
            "table_path": m["table_path"], "table_raw": raw_cell, "parent_table_zero_or_nan_count": parent_zero_nan,
            "ocr_exact_visible": exact_visible, "ocr_match_count": len(matches),
            "ocr_matches": json.dumps(matches[:5], ensure_ascii=False),
            "category_visible_in_ocr": category_visible, "series_visible_in_ocr": series_visible,
            "auto_status": status, "flag_reasons": ";".join(flags), "uncertain_reasons": ";".join(uncertain),
            "ocr_text_excerpt": " | ".join(x.get("text", "") for x in ocr_items)[:500],
            "human_verified": False,
        })
    # CSV
    csv_path = REP / "e10_lookup_full_audit.csv"
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    status_counts = Counter(r["auto_status"] for r in rows)
    flag_counts = Counter(); unc_counts = Counter()
    for r in rows:
        for x in r["flag_reasons"].split(";"):
            if x: flag_counts[x] += 1
        for x in r["uncertain_reasons"].split(";"):
            if x: unc_counts[x] += 1
    flagged = [r["sample_id"] for r in rows if r["auto_status"] == "flag"]
    uncertain_ids = [r["sample_id"] for r in rows if r["auto_status"] == "needs_manual_review"]
    auto_consistent = [r["sample_id"] for r in rows if r["auto_status"] == "auto_consistent_unconfirmed"]
    summary = {
        "schema": "v6_e10_lookup_full_audit_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n": len(rows),
        "auto_status_counts": dict(status_counts),
        "flag_reason_counts": dict(flag_counts),
        "uncertain_reason_counts": dict(unc_counts),
        "flagged_sample_ids": flagged,
        "needs_manual_review_sample_ids": uncertain_ids,
        "auto_consistent_unconfirmed_sample_ids": auto_consistent,
        "flagged_by_chart_type": dict(Counter(r["chart_type"] for r in rows if r["auto_status"] == "flag")),
        "needs_manual_review_by_chart_type": dict(Counter(r["chart_type"] for r in rows if r["auto_status"] == "needs_manual_review")),
        "note": "No row is a human pass. Deterministic flags and OCR-uncertain rows are recorded separately; auto_consistent_unconfirmed still requires human review.",
        "csv": str(csv_path.relative_to(ROOT)),
    }
    (REP / "e10_lookup_full_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
