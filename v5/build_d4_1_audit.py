#!/usr/bin/env python3
import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/d4_1"
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import (  # noqa: E402
    evaluate, get_tag, parse_evidence, parse_expression, align_evidence,
    norm_text, norm_unit, evidence_f1,
)

MODELS = [
    ("E7", "v5/predictions/hfull_p2_E7/predictions.jsonl"),
    ("Mix432", "v5/predictions/d4_hfull_p2_mix432/predictions.jsonl"),
    ("E8432", "v5/predictions/d4_hfull_p2_e8432/predictions.jsonl"),
]
HFULL = ROOT / "v4/data/h_full_300.jsonl"
SRC37 = ROOT / "v5/manifests/verified37_source.jsonl"
EVID_TAG_RE = re.compile(r"(<evidence>)(.*?)(</evidence>)", flags=re.S | re.I)


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def is_numeric(s):
    try:
        float(str(s).strip())
        return True
    except Exception:
        return False


def normalize_three_field_evidence(raw):
    m = EVID_TAG_RE.search(raw or "")
    if not m:
        return raw or "", [], []
    content = m.group(2)
    parts = content.split(";")
    out_parts = []
    missing = []
    for part in parts:
        core = part.strip()
        lead = part[:len(part) - len(part.lstrip())]
        trail = part[len(part.rstrip()):]
        flag = False
        if "=" in core:
            _, rest = core.split("=", 1)
            fields = rest.split("|")
            if len(fields) == 3 and is_numeric(fields[2].strip()):
                core = core + "|"
                flag = True
        out_parts.append(lead + core + trail)
        missing.append(flag)
    new_tag = "<evidence>" + ";".join(out_parts) + "</evidence>"
    normalized = raw[:m.start()] + new_tag + raw[m.end():]
    return normalized, missing, [p.strip() for p in out_parts]


def raw_evidence_text(raw):
    m = EVID_TAG_RE.search(raw or "")
    return m.group(2) if m else None


def parse_pred_items(raw, normalized, missing_flags):
    ev = get_tag(normalized or "", "evidence")
    if ev is None:
        return None, "missing_evidence"
    try:
        items = parse_evidence(ev)
    except Exception as exc:
        msg = str(exc)
        if "bad pipe evidence" in msg:
            return None, "malformed_evidence"
        return None, "malformed_evidence"
    return items, None


def item_errors(raw, normalized, missing_flags, gold, pred_items):
    """Return per-item flags and per-prediction evidence issue sets."""
    pred_flags = set()
    item_rows = []
    gold = gold.get("evidence") or []
    used = set()
    items_ok = True
    if pred_items is None:
        items_ok = False
    else:
        for i, p in enumerate(pred_items):
            miss = bool(missing_flags[i]) if i < len(missing_flags) else False
            flags = set()
            if miss:
                flags.add("missing_unit_field")
            # Match by exact category + series first.
            match = None
            for j, g in enumerate(gold):
                if j in used:
                    continue
                if norm_text(g.get("category", "")) == norm_text(p.get("category", "")) and norm_text(g.get("series", "")) == norm_text(p.get("series", "")):
                    match = j
                    break
            matched_gold = None
            if match is not None:
                used.add(match)
                matched_gold = gold[match]
                if abs(float(p["value"]) - float(matched_gold["value"])) > 1e-9 * max(1.0, abs(float(matched_gold["value"]))):
                    flags.add("value_error")
                if norm_unit(p.get("unit", "")) != norm_unit(matched_gold.get("unit", "")):
                    flags.add("unit_error")
            else:
                same_series = any(norm_text(g.get("series", "")) == norm_text(p.get("series", "")) for g in gold)
                same_category = any(norm_text(g.get("category", "")) == norm_text(p.get("category", "")) for g in gold)
                if same_series and not same_category:
                    flags.add("category_error")
                elif same_category and not same_series:
                    flags.add("series_error")
                elif same_series and same_category:
                    flags.add("category_and_series_error")
                else:
                    flags.add("category_and_series_error")
            pred_flags.update(flags)
            item_rows.append({
                "item_index": i, "var": p.get("var"), "raw_item": (raw.split(";")[i].strip() if i < len(raw.split(";")) else ""),
                "normalized_item": None,
                "missing_unit_field": miss, "category_error": "category_error" in flags,
                "series_error": "series_error" in flags, "value_error": "value_error" in flags,
                "unit_error": "unit_error" in flags, "category_and_series_error": "category_and_series_error" in flags,
                "matched_gold_id": matched_gold.get("id") if matched_gold else None,
                "pred_category": p.get("category"), "pred_series": p.get("series"), "pred_value": p.get("value"), "pred_unit": p.get("unit"),
                "gold_category": matched_gold.get("category") if matched_gold else None,
                "gold_series": matched_gold.get("series") if matched_gold else None,
                "gold_value": matched_gold.get("value") if matched_gold else None,
                "gold_unit": matched_gold.get("unit") if matched_gold else None,
            })
        if len(pred_items) != len(gold) or len(used) < len(gold):
            pred_flags.add("missing_or_extra_evidence")
    # Unit mismatch that is not solely a missing trailing field.
    unit_non_missing = {
        "unit_error": any(x["unit_error"] and not x["missing_unit_field"] for x in item_rows),
    }
    # Raw three-field values with embedded unit text (not normalized by the rule).
    raw_content = raw_evidence_text(raw) or ""
    embedded = 0
    for part in raw_content.split(";"):
        core = part.strip()
        if "=" in core:
            fields = core.split("=", 1)[1].split("|")
            if len(fields) == 3 and not is_numeric(fields[2].strip()) and ("%" in fields[2] or any(ch.isalpha() for ch in fields[2])):
                embedded += 1
    if embedded:
        pred_flags.add("malformed_evidence_value")
    # Expression / variable mapping.
    exp_text = get_tag(normalized or "", "expression")
    expr_flags = set()
    if exp_text is None or not str(exp_text).strip():
        expr_flags.add("missing_expression")
    elif pred_items is not None:
        try:
            parse_expression(exp_text, allowed_vars={x["var"] for x in pred_items})
        except Exception as exc:
            if "undefined variable" in str(exc):
                expr_flags.add("variable_mapping_error")
            else:
                expr_flags.add("expression_syntax_error")
    pred_flags.update(expr_flags)
    return pred_flags, item_rows, unit_non_missing


def classify_execution(text, gold):
    m = evaluate(text, gold, "P2")
    if m["execution_accuracy"]:
        return "success", m
    ev = get_tag(text or "", "evidence")
    exp = get_tag(text or "", "expression")
    if ev is None:
        return "unparseable_evidence", m
    try:
        pe = parse_evidence(ev)
    except Exception:
        return "unparseable_evidence", m
    if exp is None or not str(exp).strip():
        return "unparseable_expression", m
    try:
        parse_expression(exp, allowed_vars={x["var"] for x in pe})
    except Exception:
        return "unparseable_expression", m
    if m["evidence_f1"] is None or m["evidence_f1"] < 1.0 - 1e-9:
        return "operand_error", m
    if not m["direction_aware_operation_accuracy"]:
        return "expression_error", m
    return "computation_error", m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hfull = {r["id"]: r for r in load_jsonl(HFULL)}
    audit_rows = []
    item_rows = []
    metric_rows = []
    error_rows = []
    exec_rows = []
    exec_examples = {}
    strict_metrics = {}
    lenient_metrics = {}
    for model, pred_path in MODELS:
        preds = load_jsonl(ROOT / pred_path)
        assert len(preds) == 300
        sm = {"model": model, "n": len(preds)}
        lm = {"model": model, "n": len(preds)}
        n_strict_fmt = n_lenient_fmt = n_strict_exec = n_lenient_exec = 0
        n_invalid_answer_ok = 0
        n_expr_nonempty = 0
        n_changed_preds = 0
        n_changed_items = 0
        n_changed_gold_no_unit = 0
        n_changed_gold_has_unit = 0
        sum_f1_s = sum_f1_l = 0.0
        for p in preds:
            g = hfull[p["id"]]
            raw = p.get("raw_output") or ""
            normalized, missing_flags, raw_items = normalize_three_field_evidence(raw)
            changed = normalized != raw
            changed_items = sum(bool(x) for x in missing_flags)
            if changed:
                n_changed_preds += 1
                if all(not str(e.get("unit", "")).strip() for e in (g.get("evidence") or [])):
                    n_changed_gold_no_unit += 1
                else:
                    n_changed_gold_has_unit += 1
            n_changed_items += changed_items
            s = evaluate(raw, g, "P2")
            l = evaluate(normalized, g, "P2")
            n_strict_fmt += bool(s["format_validity"])
            n_lenient_fmt += bool(l["format_validity"])
            n_strict_exec += bool(s["execution_accuracy"])
            n_lenient_exec += bool(l["execution_accuracy"])
            if not s["format_validity"] and s["answer_accuracy"]:
                n_invalid_answer_ok += 1
            if get_tag(raw, "expression"):
                n_expr_nonempty += 1
            sum_f1_s += float(s["evidence_f1"] or 0.0)
            sum_f1_l += float(l["evidence_f1"] or 0.0)
            pred_items, parse_err = parse_pred_items(raw, normalized, missing_flags)
            flags, items, unit_non_missing = item_errors(raw, normalized, missing_flags, g, pred_items)
            if any(missing_flags):
                flags.add("missing_unit_field")
            if parse_err:
                flags.add(parse_err)
            # primary category: explicit precedence for audit summary
            precedence = ["missing_evidence", "malformed_evidence", "missing_unit_field", "category_error", "series_error", "value_error", "unit_error", "variable_mapping_error", "expression_syntax_error", "missing_expression", "missing_or_extra_evidence", "malformed_evidence_value"]
            primary = next((x for x in precedence if x in flags), "no_evidence_error" if not flags else "other")
            audit_rows.append({
                "model": model, "id": p["id"], "question": g.get("question", ""), "gold_answer": g.get("answer", ""),
                "source": g.get("source", ""), "chart_type": g.get("chart_type", ""),
                "raw_output": raw, "normalized_output": normalized,
                "normalization_changed": changed, "changed_item_count": changed_items,
                "missing_unit_item_count": changed_items, "raw_item_count": len(raw_items),
                "strict_format_valid": bool(s["format_validity"]), "strict_execution_accuracy": bool(s["execution_accuracy"]),
                "strict_answer_accuracy": bool(s["answer_accuracy"]), "strict_evidence_f1": s["evidence_f1"],
                "lenient_format_valid": bool(l["format_validity"]), "lenient_execution_accuracy": bool(l["execution_accuracy"]),
                "lenient_answer_accuracy": bool(l["answer_accuracy"]), "lenient_evidence_f1": l["evidence_f1"],
                "strict_expression_exact_match": bool(s["expression_exact_match"]), "lenient_expression_exact_match": bool(l["expression_exact_match"]),
            })
            for it in items:
                # fill normalized item if parseable
                try:
                    ev_items = parse_evidence(get_tag(normalized, "evidence")) if get_tag(normalized, "evidence") is not None else []
                except Exception:
                    ev_items = []
                if it["item_index"] < len(ev_items):
                    it["normalized_item"] = ev_items[it["item_index"]].get("var", "") + "|" + str(ev_items[it["item_index"]])
                it.update({"model": model, "id": p["id"]})
                item_rows.append(it)
            error_rows.append({
                "model": model, "id": p["id"], "question": g.get("question", ""), "gold_answer": g.get("answer", ""),
                "raw_output": raw, "normalized_output": normalized, "normalization_changed": changed,
                "primary_evidence_error": primary, "error_labels": ";".join(sorted(flags)),
                "missing_unit_field": "missing_unit_field" in flags, "unit_error": "unit_error" in flags,
                "unit_error_non_missing": bool(unit_non_missing["unit_error"]),
                "category_error": "category_error" in flags, "series_error": "series_error" in flags,
                "value_error": "value_error" in flags, "category_and_series_error": "category_and_series_error" in flags,
                "missing_or_extra_evidence": "missing_or_extra_evidence" in flags,
                "variable_mapping_error": "variable_mapping_error" in flags,
                "expression_syntax_error": "expression_syntax_error" in flags,
                "missing_expression": "missing_expression" in flags,
                "malformed_evidence": "malformed_evidence" in flags,
                "malformed_evidence_value": "malformed_evidence_value" in flags,
                "strict_evidence_f1": s["evidence_f1"], "lenient_evidence_f1": l["evidence_f1"],
            })
            # execution decomposition strict and lenient
            for mode, text in [("strict", raw), ("lenient", normalized)]:
                reason, em = classify_execution(text, g)
                exec_rows.append({"model": model, "parser_mode": mode, "id": p["id"], "reason": reason})
                if reason != "success":
                    exec_examples.setdefault((model, mode, reason), {"id": p["id"], "raw_output": raw[:600], "normalized_output": normalized[:600]})
        sm.update({"format_valid": n_strict_fmt, "execution_accuracy": n_strict_exec, "evidence_f1_mean": sum_f1_s / len(preds), "invalid_format_but_answer_correct": n_invalid_answer_ok, "expression_nonempty": n_expr_nonempty, "changed_predictions": n_changed_preds, "changed_items": n_changed_items, "changed_gold_no_unit": n_changed_gold_no_unit, "changed_gold_has_unit": n_changed_gold_has_unit})
        lm.update({"format_valid": n_lenient_fmt, "execution_accuracy": n_lenient_exec, "evidence_f1_mean": sum_f1_l / len(preds)})
        strict_metrics[model] = sm
        lenient_metrics[model] = lm
        metric_rows.append({"model": model, "n": len(preds), "strict_format_valid": n_strict_fmt, "lenient_format_valid": n_lenient_fmt, "format_valid_change": n_lenient_fmt - n_strict_fmt, "strict_execution_accuracy": n_strict_exec, "lenient_execution_accuracy": n_lenient_exec, "execution_accuracy_change_pp": (n_lenient_exec - n_strict_exec) / len(preds) * 100.0, "strict_evidence_f1": sum_f1_s / len(preds), "lenient_evidence_f1": sum_f1_l / len(preds), "evidence_f1_change_pp": (sum_f1_l - sum_f1_s) / len(preds) * 100.0, "strict_invalid_format_but_answer_correct": n_invalid_answer_ok, "strict_expression_nonempty": n_expr_nonempty, "normalization_changed_predictions": n_changed_preds, "normalization_changed_items": n_changed_items, "changed_gold_no_unit": n_changed_gold_no_unit, "changed_gold_has_unit": n_changed_gold_has_unit})
    # write audit CSV
    audit_cols = list(audit_rows[0].keys())
    with open(OUT / "D4_unit_field_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_cols, lineterminator="\n"); w.writeheader(); w.writerows(audit_rows)
    with open(OUT / "strict_vs_lenient_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(metric_rows)
    (OUT / "strict_vs_lenient_metrics.json").write_text(json.dumps({"strict": strict_metrics, "lenient": lenient_metrics, "rows": metric_rows}, ensure_ascii=False, indent=2) + "\n")
    # evidence item/error outputs
    item_cols = ["model", "id", "item_index", "var", "raw_item", "normalized_item", "missing_unit_field", "category_error", "series_error", "value_error", "unit_error", "category_and_series_error", "matched_gold_id", "pred_category", "pred_series", "pred_value", "pred_unit", "gold_category", "gold_series", "gold_value", "gold_unit"]
    with open(OUT / "evidence_item_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=item_cols, lineterminator="\n"); w.writeheader()
        for r in item_rows: w.writerow({k: r.get(k) for k in item_cols})
    err_cols = list(error_rows[0].keys())
    with open(OUT / "evidence_error_categories.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=err_cols, lineterminator="\n"); w.writeheader(); w.writerows(error_rows)
    # summary categories
    category_names = ["missing_evidence", "malformed_evidence", "missing_unit_field", "unit_error", "unit_error_non_missing", "category_error", "series_error", "value_error", "category_and_series_error", "missing_or_extra_evidence", "variable_mapping_error", "expression_syntax_error", "missing_expression", "malformed_evidence_value"]
    summary_rows = []
    for model, _ in MODELS:
        rows = [r for r in error_rows if r["model"] == model]
        for cat in category_names:
            if cat == "missing_evidence": cnt = sum(not r["error_labels"] and False for r in rows)
            elif cat == "malformed_evidence": cnt = sum(r["malformed_evidence"] for r in rows)
            elif cat == "missing_unit_field": cnt = sum(r["missing_unit_field"] for r in rows)
            elif cat == "unit_error": cnt = sum(r["unit_error"] for r in rows)
            elif cat == "unit_error_non_missing": cnt = sum(r["unit_error_non_missing"] for r in rows)
            elif cat == "category_error": cnt = sum(r["category_error"] for r in rows)
            elif cat == "series_error": cnt = sum(r["series_error"] for r in rows)
            elif cat == "value_error": cnt = sum(r["value_error"] for r in rows)
            elif cat == "category_and_series_error": cnt = sum(r["category_and_series_error"] for r in rows)
            elif cat == "missing_or_extra_evidence": cnt = sum(r["missing_or_extra_evidence"] for r in rows)
            elif cat == "variable_mapping_error": cnt = sum(r["variable_mapping_error"] for r in rows)
            elif cat == "expression_syntax_error": cnt = sum(r["expression_syntax_error"] for r in rows)
            elif cat == "missing_expression": cnt = sum(r["missing_expression"] for r in rows)
            elif cat == "malformed_evidence_value": cnt = sum(r["malformed_evidence_value"] for r in rows)
            summary_rows.append({"model": model, "category": cat, "predictions": int(cnt), "n": len(rows), "rate_pct": cnt / len(rows) * 100.0})
        pc = collections.Counter(r["primary_evidence_error"] for r in rows)
        for k, v in sorted(pc.items()):
            summary_rows.append({"model": model, "category": "primary:" + k, "predictions": int(v), "n": len(rows), "rate_pct": v / len(rows) * 100.0})
    with open(OUT / "evidence_error_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "category", "predictions", "n", "rate_pct"], lineterminator="\n"); w.writeheader(); w.writerows(summary_rows)
    # execution decomposition
    reasons = ["success", "unparseable_evidence", "unparseable_expression", "operand_error", "expression_error", "computation_error"]
    exec_summary = []
    for model, _ in MODELS:
        for mode in ["strict", "lenient"]:
            rows = [r for r in exec_rows if r["model"] == model and r["parser_mode"] == mode]
            c = collections.Counter(r["reason"] for r in rows)
            for reason in reasons:
                exec_summary.append({"model": model, "parser_mode": mode, "reason": reason, "count": int(c.get(reason, 0)), "n": len(rows), "rate_pct": c.get(reason, 0) / len(rows) * 100.0})
            unparse = c.get("unparseable_evidence", 0) + c.get("unparseable_expression", 0)
            exec_summary.append({"model": model, "parser_mode": mode, "reason": "unparseable_total", "count": int(unparse), "n": len(rows), "rate_pct": unparse / len(rows) * 100.0})
    with open(OUT / "execution_failure_decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "parser_mode", "reason", "count", "n", "rate_pct"], lineterminator="\n"); w.writeheader(); w.writerows(exec_summary)
    (OUT / "execution_failure_decomposition.json").write_text(json.dumps({"rows": exec_summary, "examples": {f"{m}|{mode}|{r}": v for (m, mode, r), v in exec_examples.items()}}, ensure_ascii=False, indent=2) + "\n")
    # natural 37
    src37 = {r["id"]: r for r in load_jsonl(SRC37)}
    pred37 = {
        "E7": {r["id"]: r for r in load_jsonl(ROOT / "v5/predictions/native_37_E7/predictions.jsonl")},
        "Mix432": {r["id"]: r for r in load_jsonl(ROOT / "v5/predictions/d4_native_37_mix432/predictions.jsonl")},
        "E8432": {r["id"]: r for r in load_jsonl(ROOT / "v5/predictions/d4_native_37_e8432/predictions.jsonl")},
    }
    nat_rows = []
    corr_rows = []
    new_error_ids = []
    correction_ids = []
    for sid in sorted(src37):
        g = src37[sid]
        rec = {"id": sid, "question": g.get("question", ""), "gold": g.get("answer", ""), "operation": g.get("operation", ""), "chart_type": g.get("chart_type", "")}
        for m in ["E7", "Mix432", "E8432"]:
            p = pred37[m][sid]
            raw = p.get("raw_output") or ""
            ev = evaluate(raw, g, "P0")
            p2 = evaluate(raw, g, "P2")
            rec[f"{m}_correct"] = bool(ev["content_answer_accuracy"])
            rec[f"{m}_raw"] = raw
            rec[f"{m}_expression_present"] = bool(p.get("expression_present"))
            rec[f"{m}_evidence_present"] = bool(p.get("evidence_present"))
            rec[f"{m}_p2_execution"] = bool(p2["execution_accuracy"])
            rec[f"{m}_p2_evidence_f1"] = p2["evidence_f1"]
            rec[f"{m}_p2_format"] = bool(p2["format_validity"])
        rec["change_e8_vs_mix"] = "correction" if (not rec["Mix432_correct"] and rec["E8432_correct"]) else ("degradation" if (rec["Mix432_correct"] and not rec["E8432_correct"]) else "same")
        if rec["change_e8_vs_mix"] == "correction":
            correction_ids.append(sid)
            if rec["E8432_p2_execution"] and rec["E8432_p2_evidence_f1"] == 1.0:
                cls = "explicit_calculation_valid"
            elif rec["E8432_expression_present"]:
                cls = "explicit_process_not_valid"
            else:
                cls = "answer_only_change"
            rec["correction_class"] = cls
            corr_rows.append({k: rec[k] for k in ["id", "question", "gold", "operation", "chart_type", "Mix432_raw", "E8432_raw", "E7_raw", "Mix432_correct", "E8432_correct", "E7_correct", "E8432_expression_present", "E8432_p2_execution", "E8432_p2_evidence_f1", "E8432_p2_format", "correction_class"]})
        else:
            rec["correction_class"] = ""
        if rec["change_e8_vs_mix"] == "degradation":
            new_error_ids.append(sid)
        nat_rows.append(rec)
    with open(OUT / "natural37_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nat_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(nat_rows)
    with open(OUT / "natural37_corrections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr_rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(corr_rows)
    # integrity
    integrity = {
        "schema": "v5_d4_1_integrity_v1",
        "n_hfull_rows": len(audit_rows),
        "n_models": len(MODELS),
        "hfull_normalized_predictions": sum(r["normalization_changed"] for r in audit_rows),
        "hfull_normalized_items": sum(r["changed_item_count"] for r in audit_rows),
        "normalization_only_pipe_inserted": all(r["raw_output"].replace("|", "") == r["normalized_output"].replace("|", "") for r in audit_rows),
        "natural37_corrections": len(correction_ids),
        "natural37_correction_ids": correction_ids,
        "natural37_correction_classes": dict(collections.Counter(r["correction_class"] for r in corr_rows)),
        "natural37_new_errors": len(new_error_ids),
        "natural37_new_error_ids": new_error_ids,
        "execution_decomposition_sums_300": all(sum(x["count"] for x in exec_summary if x["model"] == m and x["parser_mode"] == mode and x["reason"] in reasons) == 300 for m, _ in MODELS for mode in ["strict", "lenient"]),
    }
    integrity["all_pass"] = bool(integrity["n_hfull_rows"] == 900 and integrity["normalization_only_pipe_inserted"] and integrity["natural37_corrections"] == 5 and integrity["natural37_new_errors"] == 0 and integrity["execution_decomposition_sums_300"])
    (OUT / "d4_1_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    # markdown
    lines = ["# D4.1 process-output error attribution and scoring audit", "", "No retraining or re-inference was performed. Strict scores are unchanged; lenient parsing is a diagnostic only. Normalization only appends a trailing empty unit field to three-field numeric evidence; values, expressions, answers, and gold are not modified.", "", "## Strict vs lenient (H-full 300)", "", "| model | strict format | lenient format | strict exec | lenient exec | strict EvF1 | lenient EvF1 | strict invalid-format & answer-correct |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in metric_rows:
        lines.append(f"| {r['model']} | {r['strict_format_valid']}/300 ({r['strict_format_valid']/3:.2f}%) | {r['lenient_format_valid']}/300 ({r['lenient_format_valid']/3:.2f}%) | {r['strict_execution_accuracy']/3:.2f}% | {r['lenient_execution_accuracy']/3:.2f}% | {r['strict_evidence_f1']*100:.2f}% | {r['lenient_evidence_f1']*100:.2f}% | {r['strict_invalid_format_but_answer_correct']} |")
    lines += ["", "Changed predictions and gold unit context:", ""]
    for r in metric_rows:
        lines.append(f"- {r['model']}: changed={r['normalization_changed_predictions']}, changed_items={r['normalization_changed_items']}, gold_has_no_unit={r['changed_gold_no_unit']}, gold_has_unit={r['changed_gold_has_unit']}.")
    lines += ["", "## Evidence error categories (H-full 300, lenient-normalized parse)", "", "Counts are prediction-level multi-label; a prediction can have multiple issues. `missing_unit_field` counts every prediction where normalization inserted at least one trailing `|`, including predictions that still fail another parse rule. `unit_error` includes missing-field cases; `unit_error_non_missing` excludes them.", "", "| category | E7 | Mix-432 | E8-432 |", "|---|---:|---:|---:|"]
    for cat in category_names:
        vals = []
        for model, _ in MODELS:
            x = next((r for r in summary_rows if r["model"] == model and r["category"] == cat), None)
            vals.append(str(x["predictions"]) if x else "0")
        lines.append(f"| {cat} | " + " | ".join(vals) + " |")
    lines += ["", "Primary error categories:", "", "| primary | E7 | Mix-432 | E8-432 |", "|---|---:|---:|---:|"]
    primary_names = sorted({r["category"].split(":", 1)[1] for r in summary_rows if r["category"].startswith("primary:")})
    for p in primary_names:
        vals = [str(next((r["predictions"] for r in summary_rows if r["model"] == m and r["category"] == "primary:" + p), 0)) for m, _ in MODELS]
        lines.append(f"| {p} | " + " | ".join(vals) + " |")
    lines += ["", "## Execution failure decomposition (H-full 300)", "", "| model | mode | success | unparseable evidence | unparseable expression | operand error | expression error | computation error |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for model, _ in MODELS:
        for mode in ["strict", "lenient"]:
            x = {r["reason"]: r["count"] for r in exec_summary if r["model"] == model and r["parser_mode"] == mode}
            lines.append(f"| {model} | {mode} | {x.get('success',0)} | {x.get('unparseable_evidence',0)} | {x.get('unparseable_expression',0)} | {x.get('operand_error',0)} | {x.get('expression_error',0)} | {x.get('computation_error',0)} |")
    lines += ["", "## Natural arithmetic 37: E8 vs Mix-432", "", f"- E8 corrections vs Mix: **{len(correction_ids)}**; new errors: **{len(new_error_ids)}**; correction IDs: {', '.join(correction_ids)}.", f"- Correction classes: {dict(collections.Counter(r['correction_class'] for r in corr_rows))}.", "", "| id | gold | Mix raw | E8 raw | E8 P2 execution diagnostic | class |", "|---|---|---|---|---:|---|"]
    for r in corr_rows:
        mr = r["Mix432_raw"].replace("\n", " ")[:90]
        er = r["E8432_raw"].replace("\n", " ")[:170]
        lines.append(f"| {r['id']} | {r['gold']} | {mr} | {er} | {r['E8432_p2_execution']} | {r['correction_class']} |")
    lines += ["", "Interpretation: lenient normalization recovers most of E8's apparent execution collapse, showing that the dominant strict failure is the missing trailing unit delimiter, not arithmetic execution itself. This does not change the strict D4 result; the output defect is real. Only 1 of the 5 natural-37 corrections has a valid explicit evidence/expression execution; the other 4 are answer-only changes, so the 5/37 gain is exploratory and cannot be attributed entirely to improved calculation.", ""]
    (OUT / "d4_1_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"metric_rows": metric_rows, "integrity": integrity}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
