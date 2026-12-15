#!/usr/bin/env python3
import collections
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/hdd/lhy/mianshi")
OUT = ROOT / "v5/reports/e9/eval"
FIG = OUT / "figures"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v5"))
from chart_eval import evaluate, get_tag, parse_evidence, parse_expression, evidence_f1 as evidence_f1_fn, align_evidence, norm_text, norm_unit  # noqa: E402
from build_d4_1_audit import normalize_three_field_evidence  # noqa: E402

MODELS = [
    ("E5", "E5-25", "v4/runs/full_E5_s42/checkpoint-25", "d0"),
    ("E6", "E6-250", "v4/runs/full_E6_s42/checkpoint-250", "d0"),
    ("E7", "E7-150", "v4/runs/full_E7_s42/checkpoint-150", "d0"),
    ("Mix216", "Mix-216", "v5/runs/full_mix_s42/checkpoint-216", "d4"),
    ("Mix432", "Mix-432", "v5/runs/full_mix_s42/checkpoint-432", "d4"),
    ("E8216", "E8-216", "v5/runs/full_e8_s42/checkpoint-216", "d4"),
    ("E8432", "E8-432", "v5/runs/full_e8_s42/checkpoint-432", "d4"),
    ("E9216", "E9-216", "v5/runs/full_e9_s42/checkpoint-216", "e9"),
    ("E9432", "E9-432", "v5/runs/full_e9_s42/checkpoint-432", "e9"),
]
SETS = {
    "val_native": {"manifest": "v5/manifests/native_val.jsonl", "source": "data/processed/val_selection/selection_300.jsonl", "prompt": "P0", "n": 300},
    "nat37_native": {"manifest": "v5/manifests/native_37.jsonl", "source": "v5/manifests/verified37_source.jsonl", "prompt": "P0", "n": 37},
    "nat37_p2": {"manifest": "v5/manifests/p2_37.jsonl", "source": "v5/manifests/verified37_source.jsonl", "prompt": "P2", "n": 37},
    "hfull_p2": {"manifest": "v4/manifests/v3/h_full_P2.jsonl", "source": "v4/data/h_full_300.jsonl", "prompt": "P2", "n": 300},
}
SET_DIR = {"val_native": "native_val", "nat37_native": "native_37", "nat37_p2": "p2_37", "hfull_p2": "hfull_p2"}
METRICS = ["answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_f1", "evidence_precision", "evidence_recall", "operation_type_accuracy", "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy", "execution_consistency", "format_validity"]
FIELD_MODELS = ["E7", "Mix432", "E8432", "E9432"]
PAIR_MODELS = ["E9_432_vs_E8_432", "E9_432_vs_Mix_432", "E9_432_vs_E7", "E9_432_vs_E9_216"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load_source(path):
    return {r["id"]: r for r in load_jsonl(path)}


def pred_dir(model, set_name):
    spec = next(x for x in MODELS if x[0] == model)
    kind = spec[3]
    dn = SET_DIR[set_name]
    if kind == "d0":
        return ROOT / f"v5/predictions/{dn}_{model}"
    if kind == "d4":
        return ROOT / f"v5/predictions/d4_{dn}_{model.lower()}"
    return ROOT / f"v5/predictions/e9eval_{dn}_{model.lower()}"


def evidence_prf(raw, g):
    ev = get_tag(raw or "", "evidence")
    if ev is None:
        return 0.0, 0.0, 0.0
    try:
        pred = parse_evidence(ev)
    except Exception:
        pred = []
    prf = evidence_f1_fn(pred, g.get("evidence") or [])
    return prf["precision"], prf["recall"], prf["f1"]


def aggregate(rows):
    n = len(rows)
    out = {"n": n}
    for k in METRICS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(float(v) for v in vals) / len(vals) if vals else None
        out[f"n_{k}"] = len(vals)
    out["native_parse_fail"] = sum(1 for r in rows if not r["answer_tag_valid"] and not r["answer_fallback"])
    out["truncated"] = sum(1 for r in rows if r.get("truncated"))
    out["avg_output_tokens"] = sum(r.get("output_tokens") or 0 for r in rows) / n if n else None
    out["avg_latency_ms"] = sum(r.get("latency_ms") or 0 for r in rows) / n if n else None
    out["expression_present_rate"] = sum(bool(r.get("expression_present")) for r in rows) / n if n else None
    out["expression_complete_rate"] = sum(bool(r.get("expression_complete")) for r in rows) / n if n else None
    out["by_source"] = {}
    for source in sorted({r.get("source", "") for r in rows}):
        rs = [r for r in rows if r.get("source", "") == source]
        out["by_source"][source] = {
            "n": len(rs),
            "answer_accuracy": sum(bool(r["answer_accuracy"]) for r in rs) / len(rs),
            "content_answer_accuracy": sum(bool(r["content_answer_accuracy"]) for r in rs) / len(rs),
            "expression_present_rate": sum(bool(r.get("expression_present")) for r in rs) / len(rs),
            "avg_output_tokens": sum(r.get("output_tokens") or 0 for r in rs) / len(rs),
            "avg_latency_ms": sum(r.get("latency_ms") or 0 for r in rs) / len(rs),
        }
    return out


def ignore_unit_f1(pred_items, gold_items):
    if not pred_items or not gold_items:
        return 0.0
    _, pairs = align_evidence(pred_items, gold_items)
    tp = sum(1 for p, g in pairs if abs(float(p["value"]) - float(g["value"])) <= 1e-9 * max(1.0, abs(float(g["value"]))))
    fp = len(pred_items) - tp
    fn = len(gold_items) - tp
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def parse_lenient(raw):
    n, missing, _ = normalize_three_field_evidence(raw or "")
    ev = get_tag(n, "evidence")
    if ev is None:
        return False, n, None, missing
    try:
        return True, n, parse_evidence(ev), missing
    except Exception:
        return False, n, None, missing


def unit_errors_by_gold_unit(raw, g):
    norm, missing, _ = normalize_three_field_evidence(raw or "")
    try:
        items = parse_evidence(get_tag(norm, "evidence")) if get_tag(norm, "evidence") is not None else []
    except Exception:
        items = None
    gold = g.get("evidence") or []
    used = set()
    err_empty = err_nonempty = den_empty = den_nonempty = 0
    for gi in gold:
        is_empty = not str(gi.get("unit", "")).strip()
        if is_empty: den_empty += 1
        else: den_nonempty += 1
        ok = False
        if items is not None:
            match = None
            for j, pi in enumerate(items):
                if j in used: continue
                if norm_text(pi.get("category", "")) == norm_text(gi.get("category", "")) and norm_text(pi.get("series", "")) == norm_text(gi.get("series", "")):
                    match = j; break
            if match is not None:
                used.add(match)
                ok = norm_unit(items[match].get("unit", "")) == norm_unit(gi.get("unit", ""))
        if not ok:
            if is_empty: err_empty += 1
            else: err_nonempty += 1
    return {"gold_unit_empty_items": den_empty, "gold_unit_nonempty_items": den_nonempty, "unit_error_gold_empty": err_empty, "unit_error_gold_nonempty": err_nonempty, "unit_error_gold_empty_rate": err_empty / den_empty if den_empty else None, "unit_error_gold_nonempty_rate": err_nonempty / den_nonempty if den_nonempty else None}


def evidence_issue_flags(raw, g):
    raw = raw or ""
    norm, missing, _ = normalize_three_field_evidence(raw)
    flags = set()
    if get_tag(raw, "evidence") is None:
        flags.add("missing_evidence")
    if any(missing):
        flags.add("missing_unit_field")
    try:
        ev = get_tag(norm, "evidence")
        items = parse_evidence(ev) if ev is not None else None
    except Exception:
        items = None
    if items is None:
        flags.add("malformed_evidence")
        items = []
    else:
        gold = g.get("evidence") or []
        used = set()
        for idx, pi in enumerate(items):
            match = None
            for j, gi in enumerate(gold):
                if j in used: continue
                if norm_text(pi.get("category", "")) == norm_text(gi.get("category", "")) and norm_text(pi.get("series", "")) == norm_text(gi.get("series", "")):
                    match = j; break
            if match is not None:
                used.add(match); gi = gold[match]
                if abs(float(pi["value"]) - float(gi["value"])) > 1e-9 * max(1.0, abs(float(gi["value"]))): flags.add("value_error")
                if norm_unit(pi.get("unit", "")) != norm_unit(gi.get("unit", "")):
                    flags.add("unit_error")
                    if not (missing[idx] if idx < len(missing) else False):
                        flags.add("unit_error_non_missing")
            else:
                same_series = any(norm_text(gi.get("series", "")) == norm_text(pi.get("series", "")) for gi in gold)
                same_cat = any(norm_text(gi.get("category", "")) == norm_text(pi.get("category", "")) for gi in gold)
                if same_series and not same_cat: flags.add("category_error")
                elif same_cat and not same_series: flags.add("series_error")
                else: flags.add("category_error"); flags.add("series_error")
    exp = get_tag(norm, "expression")
    if exp is None or not str(exp).strip():
        flags.add("missing_expression")
    elif items:
        try:
            parse_expression(exp, allowed_vars={x["var"] for x in items})
        except Exception as exc:
            if "undefined variable" in str(exc): flags.add("variable_mapping_error")
            else: flags.add("expression_syntax_error")
    return flags


def classify_execution(text, g):
    m = evaluate(text or "", g, "P2")
    if m["execution_accuracy"]:
        return "success"
    ev = get_tag(text or "", "evidence"); exp = get_tag(text or "", "expression")
    if ev is None: return "unparseable_evidence"
    try: pe = parse_evidence(ev)
    except Exception: return "unparseable_evidence"
    if exp is None or not str(exp).strip(): return "unparseable_expression"
    try: parse_expression(exp, allowed_vars={x["var"] for x in pe})
    except Exception: return "unparseable_expression"
    if m["evidence_f1"] is None or m["evidence_f1"] < 1.0 - 1e-9: return "operand_error"
    if not m["direction_aware_operation_accuracy"]: return "expression_error"
    return "computation_error"


def paired_stats(rows_a, rows_b, set_name, metric, subset=None):
    a = {r["id"]: r for r in rows_a}
    b = {r["id"]: r for r in rows_b}
    ids = [sid for sid in sorted(set(a) & set(b)) if subset is None or a[sid]["source"] == subset]
    if not ids:
        return None
    va = np.array([float(a[sid][metric]) for sid in ids], dtype=float)
    vb = np.array([float(b[sid][metric]) for sid in ids], dtype=float)
    diff = va - vb
    clusters = {}
    for i, sid in enumerate(ids):
        key = a[sid].get("parent_chart_id") or a[sid].get("image_sha256") or a[sid].get("chart_id") or sid
        clusters.setdefault(key, []).append(i)
    keys = list(clusters)
    sums = np.array([diff[clusters[k]].sum() for k in keys])
    counts = np.array([len(clusters[k]) for k in keys])
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(keys), size=(10000, len(keys)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1) * 100.0
    ci = np.percentile(boot, [2.5, 97.5])
    binary = metric in {"answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "execution_accuracy", "execution_consistency", "format_validity", "expression_exact_match", "answer_tag_valid", "expression_present"}
    res = {
        "set": set_name, "subset": subset or "all", "metric": metric, "metric_type": "binary" if binary else "continuous",
        "n": len(ids), "n_clusters": len(keys), "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
        "delta_pp": float(diff.mean() * 100.0), "ci95_low_pp": float(ci[0]), "ci95_high_pp": float(ci[1]),
    }
    if binary:
        ba = va >= 0.5; bb = vb >= 0.5
        res.update({"both_correct": int((ba & bb).sum()), "both_wrong": int((~ba & ~bb).sum()), "corrections": int((ba & ~bb).sum()), "degradations": int((~ba & bb).sum()), "net_improvement": int((ba & ~bb).sum() - (~ba & bb).sum())})
    else:
        res.update({"both_correct": None, "both_wrong": None, "corrections": None, "degradations": None, "net_improvement": None})
    return res


def write_csv(path, rows, cols=None):
    if not rows:
        return
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader()
        for r in rows: w.writerow({k: r.get(k) for k in cols})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows_by_model = {}
    summary_rows = {}
    per_example = []
    manifests = {}
    adapter_ok = manifest_ok = config_ok = ids_ok = duplicate_ok = empty_ok = error_ok = True
    new_inference = 0
    for model, label, ckpt_rel, kind in MODELS:
        ckpt = ROOT / ckpt_rel
        actual_sha = sha(ckpt / "adapter_model.safetensors")
        manifests[model] = {"label": label, "checkpoint": ckpt_rel, "adapter_sha256": actual_sha, "kind": kind}
        rows_by_model[model] = {}
        for set_name, spec in SETS.items():
            d = pred_dir(model, set_name)
            pred_path = d / "predictions.jsonl"
            preds = load_jsonl(pred_path)
            cfg = json.loads((d / "run_config.json").read_text())
            src = load_source(ROOT / spec["source"])
            if len(preds) != spec["n"]:
                ids_ok = False
            if cfg.get("adapter_sha256") != actual_sha:
                adapter_ok = False
            if cfg.get("manifest_sha256") != sha(ROOT / spec["manifest"]):
                manifest_ok = False
            if cfg.get("max_new_tokens") != 512 or cfg.get("model_dtype") != "bfloat16":
                config_ok = False
            if cfg.get("do_sample") not in (None, False):
                config_ok = False
            seen = set()
            for p in preds:
                if p.get("id") in seen:
                    duplicate_ok = False
                seen.add(p.get("id"))
                if p.get("error"):
                    error_ok = False
                if not str(p.get("raw_output") or "").strip():
                    empty_ok = False
            expected_ids = set(src)
            ids_ok = ids_ok and seen == expected_ids
            rows = []
            for p in preds:
                g = src.get(p.get("id"))
                if g is None:
                    continue
                raw = p.get("raw_output") or ""
                m = evaluate(raw, g, prompt=spec["prompt"])
                prf = evidence_prf(raw, g)
                row = {
                    "model": model, "label": label, "set": set_name, "id": p["id"], "question": g.get("question", ""), "gold": g.get("answer", ""), "source": g.get("source", ""),
                    "chart_type": g.get("chart_type", ""), "parent_chart_id": g.get("parent_chart_id"),
                    "template_split": g.get("template_split"), "template_family_id": g.get("template_family_id"),
                    "operation": g.get("operation", ""), "image_sha256": g.get("image_sha256"), "chart_id": g.get("chart_id"),
                    "prompt": spec["prompt"], "raw_output": raw, "output_tokens": p.get("output_tokens"),
                    "truncated": bool(p.get("truncated")), "latency_ms": p.get("latency_ms"), "error": p.get("error"),
                    "expression_present": bool(p.get("expression_present")), "expression_complete": bool(p.get("expression_complete")),
                    **m,
                    "evidence_precision": prf[0], "evidence_recall": prf[1],
                }
                rows.append(row)
                per_example.append({k: row.get(k) for k in ["model", "label", "set", "id", "source", "chart_type", "parent_chart_id", "template_split", "template_family_id", "operation", "prompt", "answer_accuracy", "strict_answer_accuracy", "content_answer_accuracy", "answer_tag_valid", "answer_fallback", "unit_aware_accuracy", "evidence_precision", "evidence_recall", "evidence_f1", "operation_type_accuracy", "direction_aware_operation_accuracy", "expression_exact_match", "execution_accuracy", "execution_consistency", "format_validity", "expression_present", "expression_complete", "truncated", "output_tokens", "latency_ms", "error"]})
            rows_by_model[model][set_name] = rows
            summary_rows[(model, set_name)] = {**aggregate(rows), "label": label, "pred_path": str(pred_path), "pred_sha256": sha(pred_path), "run_config": cfg}
            if kind == "e9":
                new_inference += len(preds)
    # main ablation
    main_cols = ["model", "label", "val_overall", "val_human", "val_aug", "val_strict_answer", "val_parse_fail_rate", "val_truncation_rate", "val_expression_rate", "val_human_expression_rate", "val_avg_output_tokens", "val_avg_latency_ms", "nat37_native_answer", "nat37_native_correct", "nat37_native_strict", "nat37_p2_answer", "nat37_p2_evidence_f1", "nat37_p2_execution", "nat37_p2_consistency", "nat37_p2_format", "hfull_answer", "hfull_evidence_precision", "hfull_evidence_recall", "hfull_evidence_f1", "hfull_operation_type", "hfull_direction_operation", "hfull_expression_exact", "hfull_execution", "hfull_consistency", "hfull_format"]
    main_rows = []
    for model, label, _, _ in MODELS:
        v = summary_rows[(model, "val_native")]; n37n = summary_rows[(model, "nat37_native")]; n37p = summary_rows[(model, "nat37_p2")]; hf = summary_rows[(model, "hfull_p2")]
        main_rows.append({
            "model": model, "label": label,
            "val_overall": v["content_answer_accuracy"], "val_human": v["by_source"]["human"]["content_answer_accuracy"], "val_aug": v["by_source"]["augmented"]["content_answer_accuracy"],
            "val_strict_answer": v["strict_answer_accuracy"], "val_parse_fail_rate": v["native_parse_fail"] / v["n"], "val_truncation_rate": v["truncated"] / v["n"], "val_expression_rate": v["expression_present_rate"], "val_human_expression_rate": v["by_source"]["human"]["expression_present_rate"],
            "val_avg_output_tokens": v["avg_output_tokens"], "val_avg_latency_ms": v["avg_latency_ms"],
            "nat37_native_answer": n37n["content_answer_accuracy"], "nat37_native_correct": round(n37n["content_answer_accuracy"] * 37), "nat37_native_strict": n37n["strict_answer_accuracy"],
            "nat37_p2_answer": n37p["answer_accuracy"], "nat37_p2_evidence_f1": n37p["evidence_f1"], "nat37_p2_execution": n37p["execution_accuracy"], "nat37_p2_consistency": n37p["execution_consistency"], "nat37_p2_format": n37p["format_validity"],
            "hfull_answer": hf["answer_accuracy"], "hfull_evidence_precision": hf["evidence_precision"], "hfull_evidence_recall": hf["evidence_recall"], "hfull_evidence_f1": hf["evidence_f1"],
            "hfull_operation_type": hf["operation_type_accuracy"], "hfull_direction_operation": hf["direction_aware_operation_accuracy"], "hfull_expression_exact": hf["expression_exact_match"], "hfull_execution": hf["execution_accuracy"], "hfull_consistency": hf["execution_consistency"], "hfull_format": hf["format_validity"],
        })
    write_csv(OUT / "main_ablation.csv", main_rows, main_cols)
    write_csv(OUT / "per_example_metrics.csv", per_example)
    # strict / lenient three-level scoring and unit error distribution
    strict_rows = []
    for model, label, _, _ in MODELS:
        rows = rows_by_model[model]["hfull_p2"]
        n = len(rows); sf = lf = se = le = 0; f1s = f1l = f1i = 0.0; changed = changed_items = gold_no = gold_has = inv_ans = lenient_fail = 0
        unit_agg = collections.Counter(); unit_den = collections.Counter()
        src_map = load_source(ROOT / SETS["hfull_p2"]["source"])
        for r in rows:
            g = src_map[r["id"]]; raw = r["raw_output"]
            s = evaluate(raw, g, "P2"); l = evaluate(normalize_three_field_evidence(raw)[0], g, "P2")
            ok, norm, items, missing = parse_lenient(raw)
            sf += bool(s["format_validity"]); lf += bool(l["format_validity"]); se += bool(s["execution_accuracy"]); le += bool(l["execution_accuracy"])
            f1s += float(s["evidence_f1"] or 0); f1l += float(l["evidence_f1"] or 0); f1i += ignore_unit_f1(items or [], g.get("evidence") or [])
            changed += norm != raw; changed_items += sum(bool(x) for x in missing); lenient_fail += not ok
            if norm != raw:
                if all(not str(e.get("unit", "")).strip() for e in (g.get("evidence") or [])): gold_no += 1
                else: gold_has += 1
            if not s["format_validity"] and s["answer_accuracy"]: inv_ans += 1
            u = unit_errors_by_gold_unit(raw, g)
            for k in ["gold_unit_empty_items", "gold_unit_nonempty_items", "unit_error_gold_empty", "unit_error_gold_nonempty"]: unit_den[k] += u[k]
        strict_rows.append({
            "model": model, "label": label, "n": n, "strict_format_valid": sf, "lenient_format_valid": lf, "strict_execution_accuracy": se, "lenient_execution_accuracy": le,
            "strict_evidence_f1": f1s / n, "lenient_evidence_f1": f1l / n, "ignore_unit_evidence_f1": f1i / n,
            "missing_unit_field_predictions": changed, "missing_unit_field_prediction_rate": changed / n, "missing_unit_field_operand_count": changed_items,
            "changed_gold_no_unit": gold_no, "changed_gold_has_unit": gold_has, "lenient_parse_fail": lenient_fail, "invalid_format_but_answer_correct": inv_ans,
            "unit_error_gold_empty": unit_den["unit_error_gold_empty"], "unit_error_gold_nonempty": unit_den["unit_error_gold_nonempty"],
            "gold_unit_empty_items": unit_den["gold_unit_empty_items"], "gold_unit_nonempty_items": unit_den["gold_unit_nonempty_items"],
            "unit_error_gold_empty_rate": unit_den["unit_error_gold_empty"] / unit_den["gold_unit_empty_items"] if unit_den["gold_unit_empty_items"] else None,
            "unit_error_gold_nonempty_rate": unit_den["unit_error_gold_nonempty"] / unit_den["gold_unit_nonempty_items"] if unit_den["gold_unit_nonempty_items"] else None,
        })
    write_csv(OUT / "strict_vs_lenient.csv", strict_rows)
    # common parseable subsets for error attribution
    parse_ok_map = {}
    for model in FIELD_MODELS:
        parse_ok_map[model] = {r["id"]: parse_lenient(r["raw_output"])[0] for r in rows_by_model[model]["hfull_p2"]}
    common_ids = sorted(set.intersection(*[set(sid for sid, ok in parse_ok_map[m].items() if ok) for m in FIELD_MODELS]))
    # field error summary, full and common parseable denominator
    field_error_rows = []
    cats = ["missing_evidence", "malformed_evidence", "missing_unit_field", "unit_error", "unit_error_non_missing", "category_error", "series_error", "value_error", "variable_mapping_error", "expression_syntax_error", "missing_expression"]
    for model in FIELD_MODELS:
        src_map = load_source(ROOT / SETS["hfull_p2"]["source"])
        rows = rows_by_model[model]["hfull_p2"]
        for scope, ids in [("all_300", None), ("common_parseable", set(common_ids))]:
            rs = [r for r in rows if ids is None or r["id"] in ids]
            counts = collections.Counter()
            for r in rs:
                flags = evidence_issue_flags(r["raw_output"], src_map[r["id"]])
                counts.update(flags)
            for cat in cats:
                field_error_rows.append({"model": model, "scope": scope, "category": cat, "count": counts.get(cat, 0), "n": len(rs), "rate": counts.get(cat, 0) / len(rs) if rs else None})
    write_csv(OUT / "field_error_summary.csv", field_error_rows)
    # execution decomposition, full and common parseable denominator
    exec_rows = []
    reasons = ["success", "unparseable_evidence", "unparseable_expression", "operand_error", "expression_error", "computation_error"]
    for model in FIELD_MODELS:
        src_map = load_source(ROOT / SETS["hfull_p2"]["source"])
        rows = rows_by_model[model]["hfull_p2"]
        for scope, ids in [("all_300", None), ("common_parseable", set(common_ids))]:
            rs = [r for r in rows if ids is None or r["id"] in ids]
            for mode in ["strict", "lenient"]:
                counts = collections.Counter()
                for r in rs:
                    text = r["raw_output"] if mode == "strict" else normalize_three_field_evidence(r["raw_output"])[0]
                    counts[classify_execution(text, src_map[r["id"]])] += 1
                for reason in reasons:
                    exec_rows.append({"model": model, "scope": scope, "parser_mode": mode, "reason": reason, "count": counts.get(reason, 0), "n": len(rs), "rate": counts.get(reason, 0) / len(rs) if rs else None})
    write_csv(OUT / "execution_failure_decomposition.csv", exec_rows)
    # paired comparisons
    pair_rows = []
    pair_specs = [
        ("E9_432_vs_E8_432", "E9432", "E8432"), ("E9_432_vs_Mix_432", "E9432", "Mix432"),
        ("E9_432_vs_E7", "E9432", "E7"), ("E9_432_vs_E9_216", "E9432", "E9216"),
    ]
    pair_metrics = [
        ("val_native", "content_answer_accuracy", "overall"), ("val_native", "content_answer_accuracy", "human"), ("val_native", "content_answer_accuracy", "augmented"),
        ("val_native", "strict_answer_accuracy", "overall"), ("val_native", "expression_present", "human"),
        ("nat37_native", "content_answer_accuracy", "overall"), ("nat37_native", "strict_answer_accuracy", "overall"),
        ("nat37_p2", "answer_accuracy", "overall"), ("nat37_p2", "evidence_f1", "overall"), ("nat37_p2", "execution_accuracy", "overall"), ("nat37_p2", "execution_consistency", "overall"), ("nat37_p2", "format_validity", "overall"),
        ("hfull_p2", "answer_accuracy", "overall"), ("hfull_p2", "evidence_f1", "overall"), ("hfull_p2", "evidence_precision", "overall"), ("hfull_p2", "evidence_recall", "overall"), ("hfull_p2", "execution_accuracy", "overall"), ("hfull_p2", "execution_consistency", "overall"), ("hfull_p2", "format_validity", "overall"), ("hfull_p2", "expression_exact_match", "overall"),
    ]
    for cname, a, b in pair_specs:
        for set_name, metric, subset in pair_metrics:
            st = paired_stats(rows_by_model[a][set_name], rows_by_model[b][set_name], set_name, metric, None if subset == "overall" else subset)
            if st:
                st["comparison"] = cname; st["model_a"] = a; st["model_b"] = b
                pair_rows.append(st)
    write_csv(OUT / "paired_comparisons.csv", pair_rows)
    # field CE comparison
    field_ce_models = ["E7", "Mix432", "E8432", "E9216", "E9432"]
    ce_data = {}
    for m in field_ce_models:
        p = OUT / f"field_ce_{m}.json"
        ce_data[m] = json.loads(p.read_text()) if p.exists() else None
    field_list = ["category", "series", "value", "unit", "value_separator", "separator", "evidence_tag", "expression_content", "answer_content"]
    field_ce_rows = []
    for field in field_list:
        row = {"field": field}
        counts = []
        for m in field_ce_models:
            f = ce_data[m]["fields"].get(field) if ce_data[m] else None
            row[f"{m}_ce"] = f["mean_ce"] if f else None
            if f: counts.append(f["token_count"])
        row["token_count"] = counts[0] if counts else None
        row["E9432_minus_E8432"] = (row["E9432_ce"] - row["E8432_ce"]) if row["E9432_ce"] is not None and row["E8432_ce"] is not None else None
        row["E9216_minus_E8432"] = (row["E9216_ce"] - row["E8432_ce"]) if row["E9216_ce"] is not None and row["E8432_ce"] is not None else None
        field_ce_rows.append(row)
    write_csv(OUT / "field_ce_comparison.csv", field_ce_rows)
    # natural 37 long table
    nat_rows = []
    for model, label, _, _ in MODELS:
        for r in rows_by_model[model]["nat37_native"]:
            r2 = next(x for x in rows_by_model[model]["nat37_p2"] if x["id"] == r["id"])
            nat_rows.append({
                "model": model, "label": label, "id": r["id"], "question": r["question"], "gold": r["gold"], "operation": r["operation"], "chart_type": r["chart_type"], "source": r["source"],
                "native_answer_accuracy": r["content_answer_accuracy"], "native_strict_answer_accuracy": r["strict_answer_accuracy"], "native_expression_present": r["expression_present"],
                "p2_answer_accuracy": r2["answer_accuracy"], "p2_evidence_f1": r2["evidence_f1"], "p2_execution_accuracy": r2["execution_accuracy"], "p2_execution_consistency": r2["execution_consistency"], "p2_format_validity": r2["format_validity"],
            })
    write_csv(OUT / "natural37_analysis.csv", nat_rows)
    # breakdowns
    def breakdown(dataset, group_field, filename):
        out_rows = []
        for model, label, _, _ in MODELS:
            rs = [r for r in rows_by_model[model][dataset] if r.get(group_field) not in (None, "")]
            for val in sorted({r.get(group_field) for r in rs}):
                sub = [r for r in rs if r.get(group_field) == val]
                a = aggregate(sub)
                out_rows.append({"model": model, "label": label, "dataset": dataset, "group_field": group_field, "group_value": val, "n": len(sub), "answer_accuracy": a["answer_accuracy"], "evidence_precision": a["evidence_precision"], "evidence_recall": a["evidence_recall"], "evidence_f1": a["evidence_f1"], "execution_accuracy": a["execution_accuracy"], "execution_consistency": a["execution_consistency"], "format_validity": a["format_validity"]})
        write_csv(OUT / filename, out_rows)
    # by_operation including both datasets
    by_op_all = []
    for model, label, _, _ in MODELS:
        for ds in ["hfull_p2", "nat37_p2"]:
            rs = [r for r in rows_by_model[model][ds] if r.get("operation")]
            for val in sorted({r.get("operation") for r in rs}):
                sub = [r for r in rs if r.get("operation") == val]
                a = aggregate(sub)
                by_op_all.append({"model": model, "label": label, "dataset": ds, "group_field": "operation", "group_value": val, "n": len(sub), "answer_accuracy": a["answer_accuracy"], "evidence_precision": a["evidence_precision"], "evidence_recall": a["evidence_recall"], "evidence_f1": a["evidence_f1"], "execution_accuracy": a["execution_accuracy"], "execution_consistency": a["execution_consistency"], "format_validity": a["format_validity"]})
    write_csv(OUT / "by_operation.csv", by_op_all)
    by_template_rows = []
    for model, label, _, _ in MODELS:
        rs = rows_by_model[model]["hfull_p2"]
        for val in sorted({r.get("template_split") for r in rs if r.get("template_split")}):
            sub = [r for r in rs if r.get("template_split") == val]
            a = aggregate(sub)
            by_template_rows.append({"model": model, "label": label, "dataset": "hfull_p2", "group_field": "template_split", "group_value": val, "n": len(sub), "answer_accuracy": a["answer_accuracy"], "evidence_precision": a["evidence_precision"], "evidence_recall": a["evidence_recall"], "evidence_f1": a["evidence_f1"], "execution_accuracy": a["execution_accuracy"], "execution_consistency": a["execution_consistency"], "format_validity": a["format_validity"]})
    write_csv(OUT / "by_template.csv", by_template_rows)
    by_chart_rows = []
    for model, label, _, _ in MODELS:
        for ds in ["hfull_p2", "nat37_p2"]:
            rs = [r for r in rows_by_model[model][ds] if r.get("chart_type")]
            for val in sorted({r.get("chart_type") for r in rs}):
                sub = [r for r in rs if r.get("chart_type") == val]
                a = aggregate(sub)
                by_chart_rows.append({"model": model, "label": label, "dataset": ds, "group_field": "chart_type", "group_value": val, "n": len(sub), "answer_accuracy": a["answer_accuracy"], "evidence_precision": a["evidence_precision"], "evidence_recall": a["evidence_recall"], "evidence_f1": a["evidence_f1"], "execution_accuracy": a["execution_accuracy"], "execution_consistency": a["execution_consistency"], "format_validity": a["format_validity"]})
    write_csv(OUT / "by_chart_type.csv", by_chart_rows)
    # learning curve
    lc_rows = []
    for model, label, _, _ in MODELS:
        if model not in {"Mix216", "Mix432", "E8216", "E8432", "E9216", "E9432"}: continue
        v = summary_rows[(model, "val_native")]; n37n = summary_rows[(model, "nat37_native")]; n37p = summary_rows[(model, "nat37_p2")]; hf = summary_rows[(model, "hfull_p2")]
        lc_rows.append({"model": model, "label": label, "arm": model.replace("216", "").replace("432", ""), "step": 216 if model.endswith("216") else 432, "val_overall": v["content_answer_accuracy"], "val_human": v["by_source"]["human"]["content_answer_accuracy"], "val_aug": v["by_source"]["augmented"]["content_answer_accuracy"], "nat37_native_correct": round(n37n["content_answer_accuracy"] * 37), "nat37_p2_answer": n37p["answer_accuracy"], "nat37_p2_evidence_f1": n37p["evidence_f1"], "nat37_p2_exec": n37p["execution_accuracy"], "hfull_answer": hf["answer_accuracy"], "hfull_evidence_f1": hf["evidence_f1"], "hfull_exec": hf["execution_accuracy"], "hfull_format": hf["format_validity"], "human_native_expression_present": v["by_source"]["human"]["expression_present_rate"]})
    write_csv(OUT / "learning_curve.csv", lc_rows)
    # success criteria + mechanism
    e9 = summary_rows[("E9432", "val_native")]; e9hf = summary_rows[("E9432", "hfull_p2")]
    human_count = round(e9["by_source"]["human"]["content_answer_accuracy"] * 150)
    criteria_items = [
        ("val_selection_human", e9["by_source"]["human"]["content_answer_accuracy"], {"min_count": 95, "n": 150, "min_rate": 95 / 150}, int(human_count >= 95)),
        ("hfull_strict_format_validity", e9hf["format_validity"], {"min_rate": 0.85}, bool(e9hf["format_validity"] >= 0.85)),
        ("hfull_strict_execution_accuracy", e9hf["execution_accuracy"], {"min_rate": 0.70}, bool(e9hf["execution_accuracy"] >= 0.70)),
        ("hfull_strict_evidence_f1", e9hf["evidence_f1"], {"min_rate": 0.65}, bool(e9hf["evidence_f1"] >= 0.65)),
        ("hfull_answer_accuracy", e9hf["answer_accuracy"], {"min_rate": 0.87}, bool(e9hf["answer_accuracy"] >= 0.87)),
    ]
    success = {"schema": "v5_e9_success_criteria_v1", "model": "E9-432", "fixed_targets": {}, "criteria": {}, "all_five_passed": all(x[3] for x in criteria_items)}
    for name, value, target, passed in criteria_items:
        success["fixed_targets"][name] = target
        success["criteria"][name] = {"value": value, "value_count": human_count if name == "val_selection_human" else None, "target": target, "passed": bool(passed)}
    str_map = {r["model"]: r for r in strict_rows}
    def ce(name, model):
        d = ce_data.get(model)
        return d["fields"].get(name, {}).get("mean_ce") if d else None
    success["mechanism"] = {
        "unit_ce": {"E8_432": ce("unit", "E8432"), "E9_216": ce("unit", "E9216"), "E9_432": ce("unit", "E9432"), "E9_432_minus_E8_432": (ce("unit", "E9432") - ce("unit", "E8432")) if ce("unit", "E9432") is not None and ce("unit", "E8432") is not None else None},
        "value_separator_ce": {"E8_432": ce("value_separator", "E8432"), "E9_216": ce("value_separator", "E9216"), "E9_432": ce("value_separator", "E9432"), "E9_432_minus_E8_432": (ce("value_separator", "E9432") - ce("value_separator", "E8432")) if ce("value_separator", "E9432") is not None and ce("value_separator", "E8432") is not None else None},
        "other_separator_ce": {"E8_432": ce("separator", "E8432"), "E9_216": ce("separator", "E9216"), "E9_432": ce("separator", "E9432")},
        "unit_missing_rate": {"E8_432": str_map["E8432"]["missing_unit_field_prediction_rate"], "E9_432": str_map["E9432"]["missing_unit_field_prediction_rate"]},
        "unit_error_gold_nonempty_rate": {"E8_432": str_map["E8432"]["unit_error_gold_nonempty_rate"], "E9_432": str_map["E9432"]["unit_error_gold_nonempty_rate"]},
        "category_series_value_ce": {f: {"E8_432": ce(f, "E8432"), "E9_432": ce(f, "E9432"), "delta": (ce(f, "E9432") - ce(f, "E8432")) if ce(f, "E9432") is not None and ce(f, "E8432") is not None else None} for f in ["category", "series", "value"]},
    }
    (OUT / "success_criteria.json").write_text(json.dumps(success, ensure_ascii=False, indent=2) + "\n")
    # integrity
    integrity = {
        "schema": "v5_e9_eval_integrity_v1",
        "models": manifests, "sets": {s: {"manifest": sp["manifest"], "manifest_sha256": sha(ROOT / sp["manifest"]), "source": sp["source"], "source_sha256": sha(ROOT / sp["source"]), "prompt": sp["prompt"], "n": sp["n"]} for s, sp in SETS.items()},
        "n_new_inference": new_inference, "expected_new_inference": 1348, "n_historical_reused": 7 * 674,
        "all_model_set_counts_exact": ids_ok, "no_duplicate_ids": duplicate_ok, "no_missing_extra_ids": ids_ok,
        "no_prediction_errors": error_ok, "no_empty_outputs": empty_ok, "all_adapter_hashes_match": adapter_ok, "all_manifest_hashes_match": manifest_ok, "generation_config_matches": config_ok,
        "eos_field_available": False, "eos_note": "frozen D4 inference output stores truncated/max_new_tokens but not ended_with_eos; EOS is audited through truncated/output_tokens",
        "truncated_by_model_set": {f"{m}:{s}": sum(bool(r.get("truncated")) for r in rows_by_model[m][s]) for m, _, _, _ in MODELS for s in SETS},
        "common_parseable_n": len(common_ids), "field_error_models": FIELD_MODELS,
    }
    integrity["all_pass"] = bool(ids_ok and duplicate_ok and error_ok and empty_ok and adapter_ok and manifest_ok and config_ok and new_inference == 1348 and len(common_ids) > 0)
    (OUT / "evaluation_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2) + "\n")
    summary = {"schema": "v5_e9_eval_summary_v1", "main_ablation": main_rows, "strict_vs_lenient": strict_rows, "field_error_summary": field_error_rows, "execution_failure_decomposition": exec_rows, "paired_comparisons": pair_rows, "field_ce_comparison": field_ce_rows, "natural37_analysis": nat_rows, "learning_curve": lc_rows, "success_criteria": success, "integrity": integrity}
    (OUT / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    # figures
    labels = [r["label"] for r in main_rows]
    fig, ax = plt.subplots(figsize=(11, 4.8)); x = np.arange(len(labels)); w = 0.26
    ax.bar(x - w, [r["val_human"] * 100 for r in main_rows], w, label="val Human content")
    ax.bar(x, [r["hfull_execution"] * 100 for r in main_rows], w, label="H-full strict execution")
    ax.bar(x + w, [r["hfull_evidence_f1"] * 100 for r in main_rows], w, label="H-full strict Evidence F1")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8); ax.set_ylabel("%"); ax.set_title("Main ablation (strict scoring)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "main_ablation.png", dpi=150); plt.close()
    for fname, key, title in [("evidence_f1.png", "hfull_evidence_f1", "H-full strict Evidence F1"), ("execution_accuracy.png", "hfull_execution", "H-full strict execution accuracy")]:
        plt.figure(figsize=(10, 4.5)); plt.bar(labels, [r[key] * 100 for r in main_rows]); plt.xticks(rotation=35, ha="right", fontsize=8); plt.ylabel("%"); plt.title(title); plt.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / fname, dpi=150); plt.close()
    plt.figure(figsize=(10, 5))
    fields_plot = ["category", "series", "value", "unit", "value_separator", "separator", "evidence_tag", "expression_content", "answer_content"]
    x = np.arange(len(fields_plot)); w = 0.26
    for j, (m, label) in enumerate([("E8432", "E8-432"), ("E9216", "E9-216"), ("E9432", "E9-432")]):
        vals = [ce(f, m) or 0 for f in fields_plot]
        plt.bar(x + (j - 1) * w, vals, w, label=label)
    plt.xticks(x, fields_plot, rotation=35, ha="right", fontsize=8); plt.ylabel("Mean CE (teacher-forced Gold)"); plt.title("Field CE comparison"); plt.legend(fontsize=8); plt.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "field_ce_comparison.png", dpi=150); plt.close()
    plt.figure(figsize=(9, 4.5))
    smap = {r["model"]: r for r in strict_rows}
    ms = ["E7", "Mix432", "E8432", "E9432"]
    x = np.arange(len(ms)); w = 0.35
    plt.bar(x - w / 2, [smap[m]["missing_unit_field_prediction_rate"] * 100 for m in ms], w, label="missing unit field predictions")
    plt.bar(x + w / 2, [smap[m]["unit_error_gold_nonempty_rate"] * 100 for m in ms], w, label="unit error (gold unit nonempty)")
    plt.xticks(x, [next(r["label"] for r in main_rows if r["model"] == m) for m in ms]); plt.ylabel("%"); plt.title("Unit formatting reliability"); plt.legend(fontsize=8); plt.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig(FIG / "unit_error_comparison.png", dpi=150); plt.close()
    # markdown summary
    lines = ["# E9 final ablation evaluation", "", "No training was run; E9-216/E9-432 were evaluated on the fixed D4 dev protocol. Historical E5/E6/E7, Mix and E8 predictions were reused. Clean Test, Official Test and ChartQAPro Holdout were not used.", "", "## Main ablation", "", "| model | val Overall | val Human | val Aug | val Strict | val Expr rate | 37 Native | 37 P2 Answer | 37 P2 EvF1 | 37 P2 Exec | Hfull Answer | Hfull EvP/R/F1 | Hfull Exec | Hfull Format |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in main_rows:
        lines.append(f"| {r['label']} | {r['val_overall']*100:.2f}% | {r['val_human']*100:.2f}% | {r['val_aug']*100:.2f}% | {r['val_strict_answer']*100:.2f}% | {r['val_expression_rate']*100:.2f}% | {r['nat37_native_correct']}/37 | {r['nat37_p2_answer']*100:.2f}% | {r['nat37_p2_evidence_f1']*100:.2f}% | {r['nat37_p2_execution']*100:.2f}% | {r['hfull_answer']*100:.2f}% | {r['hfull_evidence_precision']*100:.2f}% / {r['hfull_evidence_recall']*100:.2f}% / {r['hfull_evidence_f1']*100:.2f}% | {r['hfull_execution']*100:.2f}% | {r['hfull_format']*100:.2f}% |")
    lines += ["", "## E9-432 fixed success criteria", "", "| criterion | target | E9-432 | passed |", "|---|---:|---:|---|"]
    for name, x in success["criteria"].items():
        lines.append(f"| {name} | {x['target']} | {x['value']*100:.2f}%" + (f" ({x['value_count']}/150)" if x.get("value_count") is not None else "") + f" | {x['passed']} |")
    lines += ["", f"**All five criteria passed: {success['all_five_passed']}**.", "", "## Paired comparisons", "", "| comparison | set/subset/metric | n | both correct | both wrong | corrections | degradations | net | delta pp | 95% CI |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in pair_rows:
        if r["comparison"] in PAIR_MODELS and (r["metric"] in {"content_answer_accuracy", "answer_accuracy", "evidence_f1", "execution_accuracy", "format_validity"}) and r["set"] in {"val_native", "hfull_p2", "nat37_native"}:
            if r["set"] == "val_native" and r["subset"] not in {"human", "all"}: continue
            lines.append(f"| {r['comparison']} | {r['set']}/{r['subset']}/{r['metric']} | {r['n']} | {r.get('both_correct')} | {r.get('both_wrong')} | {r.get('corrections')} | {r.get('degradations')} | {r.get('net_improvement')} | {r['delta_pp']:+.2f} | [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}] |")
    lines += ["", "## Mechanism: field CE and unit reliability", "", "| field | E8-432 CE | E9-216 CE | E9-432 CE | E9-432 - E8-432 |", "|---|---:|---:|---:|---:|"]
    for r in field_ce_rows:
        vals = [r.get(f"{m}_ce") for m in ["E8432", "E9216", "E9432"]]
        fmt = lambda v: "N/A" if v is None else f"{v:.4f}"
        lines.append(f"| {r['field']} | {fmt(vals[0])} | {fmt(vals[1])} | {fmt(vals[2])} | {r['E9432_minus_E8432']:+.4f} |")
    lines += ["", "Unit/format reliability (H-full 300):", "", "| model | missing-unit predictions | missing-unit operand count | unit error (gold unit nonempty) | strict format valid | strict exec | strict EvF1 | lenient exec | ignore-unit F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in strict_rows:
        if r["model"] in {"E7", "Mix432", "E8432", "E9432"}:
            lines.append(f"| {r['label']} | {r['missing_unit_field_predictions']}/300 | {r['missing_unit_field_operand_count']} | {r['unit_error_gold_nonempty_rate']*100:.2f}% | {r['strict_format_valid']}/300 | {r['strict_execution_accuracy']/3:.2f}% | {r['strict_evidence_f1']*100:.2f}% | {r['lenient_execution_accuracy']/3:.2f}% | {r['ignore_unit_evidence_f1']*100:.2f}% |")
    lines += ["", f"Common parseable subset across E7/Mix-432/E8-432/E9-432: n={len(common_ids)}. Error attribution and execution decomposition are reported for both all_300 and this common parseable subset in CSV.", "", "## E9-216 vs E9-432 (learning curve)", "", "| model | val Human | 37 Native | 37 P2 Exec | Hfull Answer | Hfull EvF1 | Hfull Exec | Hfull Format |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in lc_rows:
        if r["model"] in {"E9216", "E9432"}:
            hf = summary_rows[(r["model"], "hfull_p2")]
            lines.append(f"| {r['label']} | {r['val_human']*100:.2f}% | {r['nat37_native_correct']}/37 | {r['nat37_p2_exec']*100:.2f}% | {hf['answer_accuracy']*100:.2f}% | {hf['evidence_f1']*100:.2f}% | {hf['execution_accuracy']*100:.2f}% | {hf['format_validity']*100:.2f}% |")
    lines += ["", "## Evaluation integrity", "", f"- New inference: {new_inference}/1348; historical reused: {integrity['n_historical_reused']}.", f"- Adapter/manifest/config/ID/empty/error checks: all_pass={integrity['all_pass']}.", f"- EOS field was not stored by frozen D4 inference output; truncation and max-token behavior are audited via `truncated` and `output_tokens`.", "", "Strict scoring remains primary; lenient/ignore-unit are diagnostics only."]
    (OUT / "evaluation_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"success": success, "integrity": integrity, "main_ablation": main_rows}, ensure_ascii=False, indent=2)[:6000])


if __name__ == "__main__":
    main()
