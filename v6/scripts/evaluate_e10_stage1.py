#!/usr/bin/env python3
"""E10 stage-1 formal evaluation: E9/E10-A/E10-B x 3 datasets x Direct/P2/P3.

Writes evaluation_manifest.json, metrics.csv, task_breakdown.csv,
paired_comparison.csv, error_analysis.csv, predictions/, evaluation_report.md.
No inference is run here; predictions must already exist.
"""
import ast
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
OUT = V6 / "reports/e10_stage1_eval"
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(V6 / "scripts")); sys.path.insert(0, str(ROOT / "v5/d6"))
from chart_eval import (  # noqa: E402
    evaluate, get_tag, parse_evidence, parse_value, evidence_f1, parse_bare_answer,
    norm_unit, norm_text, norm_expr, parse_expression,
)
from execution_policy import resolve_final_answer  # noqa: E402
import evaluate_e10 as ev  # noqa: E402

MODELS = {
    "E9": {"model_name": "E9-432", "model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), "adapter": "v5/runs/full_e9_s42/checkpoint-432"},
    "E10_A": {"model_name": "E10-A-432", "model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), "adapter": "v6/runs/full_e10_a_s42/checkpoint-432"},
    "E10_B": {"model_name": "E10-B-432", "model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), "adapter": "v6/runs/full_e10_b_s42/checkpoint-432"},
}
DATASETS = ["dev300", "h_full", "h_lookup"]
PROTOCOLS = ["direct", "p2", "p3"]
COMPARISONS = [("E9", "E10_A", "E9->E10-A"), ("E10_A", "E10_B", "E10-A->E10-B")]
BOOT_N = 2000
BOOT_SEED = 20261209
AI_SLICE = None


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def ratio(num, den):
    return {"numerator": int(num), "denominator": int(den), "rate": (num / den if den else None)}


def mean(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return (sum(vals) / len(vals)) if vals else None


def truth_records(dataset):
    """Return list of dicts with rule labels used for stage1 primary metrics."""
    if dataset == "h_lookup":
        rows = load_jsonl(V6 / "manifests/h_lookup.jsonl")
        for r in rows:
            r["_task_label"] = "lookup"; r["_task_prelabel"] = "lookup"; r["_confirmed"] = True
        return rows
    if dataset == "h_full":
        rows = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
        for r in rows:
            r["_task_label"] = "calculate"; r["_task_prelabel"] = "calculate"; r["_confirmed"] = True
        return rows
    if dataset == "dev300":
        rows = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
        lab = {r["id"]: r for r in load_jsonl(V6 / "manifests/dev300_task_types.jsonl")}
        for r in rows:
            l = lab[r["id"]]
            r["_task_prelabel"] = l["task_type_prelabel"]
            r["_task_label"] = {"lookup": "lookup", "arithmetic": "calculate"}.get(l["task_type_prelabel"])
            r["_confirmed"] = False
        return rows
    raise ValueError(dataset)


def model_adapter_info(model_key):
    m = MODELS[model_key]
    ap = ROOT / m["adapter"]
    cfg = json.loads((ap / "adapter_config.json").read_text())
    return {"model_key": model_key, "model_name": m["model_name"], "base_model": m["model"],
            "adapter_path": m["adapter"], "adapter_sha256": sha(ap / "adapter_model.safetensors"),
            "adapter_config_sha256": sha(ap / "adapter_config.json"),
            "adapter_r": cfg.get("r"), "adapter_alpha": cfg.get("lora_alpha")}


def load_raw_predictions(model_key, dataset, protocol, prep, recs):
    """Return (raw_preds, source_info) for one combo, reusing E9 only if validated."""
    key = f"{dataset}_{protocol}"
    if model_key == "E9" and prep["e9_reuse_validation"].get(key, {}).get("reusable"):
        info = prep["e9_reuse_validation"][key]
        src = ROOT / info["dir"] / "predictions.jsonl"
        return load_jsonl(src), {"source": str(src.relative_to(ROOT)), "source_sha256": sha(src), "reused_existing_e9": True, "reuse_validation": info["checks"]}
    if model_key == "E9":
        if protocol == "p3":
            job = "e9_p3"; combined = True
        elif dataset == "h_full":
            job = f"e9_hfull_{protocol}"; combined = False
        else:
            raise ValueError(f"missing E9 non-reuse job {key}")
    else:
        job = f"e10{model_key.split('_')[1].lower()}_{protocol}"; combined = True
    d = V6 / "runs/e10_stage1_eval" / job
    src = d / "predictions.jsonl"
    if not src.exists():
        raise FileNotFoundError(f"prediction job not complete: {src}")
    preds = load_jsonl(src)
    if combined:
        ids = {r["id"] for r in recs}
        preds = [p for p in preds if p.get("id") in ids]
    return preds, {"source": str(src.relative_to(ROOT)), "source_sha256": sha(src), "reused_existing_e9": False,
                   "job": job, "dataset_filtered": combined, "run_config": str((d / "run_config.json").relative_to(ROOT)) if (d / "run_config.json").exists() else None}


def score_item(rec, pred, protocol):
    raw = pred.get("raw_output") or ""
    err = pred.get("error")
    out = {
        "error": err, "raw_output": raw,
    }
    m = evaluate(raw, rec, prompt=("P0" if protocol == "direct" else "P2"))
    answer_ok = bool(m.get("content_answer_accuracy"))
    unit_ok = bool(m.get("unit_aware_accuracy"))
    out.update({
        "answer_accuracy": answer_ok, "unit_accuracy": unit_ok,
        "eval_answer_accuracy_field": m.get("answer_accuracy"),
        "strict_format_valid": None, "parse_failure": None,
        "expression_state": None, "expression_valid": None, "expression_decision": None,
        "execution_mode": None, "execution_only_correct": None, "execution_plus_fallback_correct": None,
        "evidence_f1": None, "evidence_correct": None, "expression_exact_correct": None,
        "unnecessary_arithmetic": None, "empty_expression": None,
        "plan_present": None, "plan_valid": None, "plan_label": None,
        "plan_expression_consistent": None,
        "truncated": bool(pred.get("truncated")) if pred.get("truncated") is not None else None,
        "policy_answer": None, "execution_error": None,
    })
    if protocol == "direct":
        if err or not str(raw).strip():
            out["parse_failure"] = True
        else:
            atag = get_tag(raw, "answer")
            out["parse_failure"] = not bool((atag and str(atag).strip()) or (parse_bare_answer(raw) is not None))
        return out
    # Structured protocols P2 / P3
    plan = ev.parse_plan_state(raw)
    expr = ev.parse_expression_state(raw)
    strict_ok, _ = ev.strict_format_check(raw, protocol=protocol)
    answer_tag = get_tag(raw, "answer")
    parse_failure = bool(err) or not str(raw).strip() or answer_tag is None or not str(answer_tag).strip()
    expr_valid = expr["state"] not in ("missing", "invalid")
    expr_decision = expr["decision"] if expr["decision"] in ("lookup", "calculate") else None
    pol = resolve_final_answer(raw)
    ex_text = pol.get("answer", "") if pol.get("mode") != "no_answer" else ""
    ex_ok = bool(ex_text and evaluate(f"<answer>{ex_text}</answer>", rec, prompt="P0")["content_answer_accuracy"])
    exec_only_ok = bool(pol.get("mode") == "structured_execution" and ex_ok)
    gold_ev = rec.get("evidence") or []
    f1 = None; ev_correct = None
    if gold_ev:
        ev_tag = get_tag(raw, "evidence")
        try:
            pe = parse_evidence(ev_tag, allow_empty=True) if ev_tag is not None else []
            f1 = float(evidence_f1(pe, gold_ev)["f1"])
        except Exception:
            f1 = 0.0
        ev_correct = bool(f1 is not None and f1 >= 1.0 - 1e-9)
    gold_expr_present = "expression" in rec
    expr_exact = None
    if gold_expr_present:
        gold_expr = rec.get("expression")
        expr_exact = bool(expr["tag_present"] and expr_valid and norm_expr(expr["expr_text"]) == norm_expr(gold_expr))
    plan_valid = plan["state"] == "valid"
    plan_label = plan["label"] if plan_valid else None
    plan_present = bool(plan["tag_present"])
    plan_consistent = None
    if plan_valid:
        plan_consistent = bool(expr_valid and expr_decision is not None and plan_label == expr_decision)
    out.update({
        "strict_format_valid": bool(strict_ok), "parse_failure": bool(parse_failure),
        "expression_state": expr["state"], "expression_valid": bool(expr_valid), "expression_decision": expr_decision,
        "execution_mode": pol.get("mode"), "execution_only_correct": exec_only_ok,
        "execution_plus_fallback_correct": ex_ok,
        "evidence_f1": f1, "evidence_correct": ev_correct, "expression_exact_correct": expr_exact,
        "unnecessary_arithmetic": bool(expr["state"] == "valid_arithmetic"),
        "empty_expression": bool(expr["state"] == "valid_empty"),
        "plan_present": plan_present, "plan_valid": plan_valid, "plan_label": plan_label,
        "plan_expression_consistent": plan_consistent,
        "truncated": bool(pred.get("truncated")) if pred.get("truncated") is not None else None,
        "policy_answer": ex_text, "execution_error": pol.get("execution_error") or pol.get("fallback_reason"),
    })
    return out


def aggregate_metrics(items, dataset, protocol, truth_by_id=None):
    """items have stage1 fields + id; truth_by_id optional override (AI slice)."""
    n = len(items)
    truth = {}
    for it in items:
        if truth_by_id is not None and it["id"] in truth_by_id:
            truth[it["id"]] = truth_by_id[it["id"]]
        else:
            truth[it["id"]] = it.get("task_label")
    def r(field):
        return ratio(sum(1 for x in items if x.get(field) is True), n)
    def opt_ratio(num, den):
        return ratio(num, den) if den else {"numerator": int(num), "denominator": int(den), "rate": None}
    answer = r("answer_accuracy")
    unit = r("unit_accuracy")
    out = {"n": n, "answer_accuracy": answer, "unit_accuracy": unit}
    if protocol == "direct":
        out.update({
            "strict_format_rate": None, "parse_failure_rate": r("parse_failure"),
            "expression_valid_rate": None, "execution_accuracy": None, "execution_plus_fallback_accuracy": None,
            "evidence_f1": None, "expression_accuracy": None,
            "unnecessary_arithmetic_rate": None, "empty_expression_rate": None,
            "explicit_plan_coverage": None, "explicit_plan_accuracy": None,
            "inferred_task_accuracy": None, "plan_expression_consistency": None,
            "evidence_correct_answer_wrong_rate": None, "plan_correct_evidence_wrong_rate": None,
        })
    else:
        strict = r("strict_format_valid")
        parse_fail = r("parse_failure")
        expr_valid = r("expression_valid")
        exec_only = r("execution_only_correct")
        exec_fb = r("execution_plus_fallback_correct")
        ev_rows = [x for x in items if x.get("evidence_f1") is not None]
        ev_f1 = mean([x["evidence_f1"] for x in ev_rows])
        expr_rows = [x for x in items if x.get("expression_exact_correct") is not None]
        expr_acc = ratio(sum(1 for x in expr_rows if x["expression_exact_correct"]), len(expr_rows)) if expr_rows else None
        lookup_rows = [x for x in items if truth.get(x["id"]) == "lookup"]
        unnec = ratio(sum(1 for x in lookup_rows if x.get("unnecessary_arithmetic") is True), len(lookup_rows)) if lookup_rows else None
        empty = ratio(sum(1 for x in lookup_rows if x.get("empty_expression") is True), len(lookup_rows)) if lookup_rows else None
        valid_plans = [x for x in items if x.get("plan_valid") is True]
        plan_cov = ratio(len(valid_plans), n)
        plan_correct = sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"]))
        plan_acc_all = ratio(plan_correct, n)
        inferred_correct = sum(1 for x in items if x.get("expression_decision") in ("lookup", "calculate") and truth.get(x["id"]) in ("lookup", "calculate") and x.get("expression_decision") == truth.get(x["id"]))
        inferred_acc_all = ratio(inferred_correct, n)
        consistent = sum(1 for x in valid_plans if x.get("plan_expression_consistent") is True)
        plan_cons = ratio(consistent, len(valid_plans)) if valid_plans else None
        # Focus analyses
        ev_correct_rows = [x for x in items if x.get("evidence_correct") is True]
        ev_correct_ans_wrong = ratio(sum(1 for x in ev_correct_rows if x.get("answer_accuracy") is False), len(ev_correct_rows))
        pc_rows = [x for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"]) and x.get("evidence_correct") is not None]
        pc_ev_wrong = ratio(sum(1 for x in pc_rows if x.get("evidence_correct") is False), len(pc_rows))
        out.update({
            "strict_format_rate": strict, "parse_failure_rate": parse_fail,
            "expression_valid_rate": expr_valid, "execution_accuracy": exec_only,
            "execution_plus_fallback_accuracy": exec_fb,
            "evidence_f1": {"mean": ev_f1, "n": len(ev_rows)},
            "expression_accuracy": expr_acc,
            "unnecessary_arithmetic_rate": unnec, "empty_expression_rate": empty,
            "explicit_plan_coverage": plan_cov, "explicit_plan_accuracy": plan_acc_all,
            "inferred_task_accuracy": inferred_acc_all, "plan_expression_consistency": plan_cons,
            "evidence_correct_answer_wrong_rate": ev_correct_ans_wrong,
            "plan_correct_evidence_wrong_rate": pc_ev_wrong,
        })
    out["avg_output_tokens"] = mean([x.get("output_tokens") for x in items])
    out["avg_latency_ms"] = mean([x.get("latency_ms") for x in items])
    out["_extra"] = {
        "evidence_correct_count": sum(1 for x in items if x.get("evidence_correct") is True),
        "evidence_correct_answer_wrong_count": sum(1 for x in items if x.get("evidence_correct") is True and x.get("answer_accuracy") is False),
        "plan_valid_count": sum(1 for x in items if x.get("plan_valid") is True),
        "plan_correct_count": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"])),
        "plan_correct_gold_evidence_count": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"]) and x.get("evidence_correct") is not None),
        "plan_correct_evidence_wrong_count": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"]) and x.get("evidence_correct") is False),
    }
    return out


def flatten_metrics(model, dataset, protocol, m):
    def val(x):
        if x is None: return None
        if isinstance(x, dict) and "rate" in x: return x["rate"]
        if isinstance(x, dict) and "mean" in x: return x["mean"]
        return x
    return {
        "model": model, "dataset": dataset, "protocol": protocol, "n": m["n"],
        "answer_accuracy": val(m["answer_accuracy"]),
        "strict_format_rate": val(m["strict_format_rate"]),
        "parse_failure_rate": val(m["parse_failure_rate"]),
        "expression_valid_rate": val(m["expression_valid_rate"]),
        "execution_accuracy": val(m["execution_accuracy"]),
        "execution_plus_fallback_accuracy": val(m["execution_plus_fallback_accuracy"]),
        "avg_output_tokens": m["avg_output_tokens"], "avg_latency_ms": m["avg_latency_ms"],
        "evidence_f1": val(m["evidence_f1"]), "unit_accuracy": val(m["unit_accuracy"]),
        "expression_accuracy": val(m["expression_accuracy"]),
        "unnecessary_arithmetic_rate": val(m["unnecessary_arithmetic_rate"]),
        "empty_expression_rate": val(m["empty_expression_rate"]),
        "explicit_plan_coverage": val(m["explicit_plan_coverage"]),
        "explicit_plan_accuracy": val(m["explicit_plan_accuracy"]),
        "inferred_task_accuracy": val(m["inferred_task_accuracy"]),
        "plan_expression_consistency": val(m["plan_expression_consistency"]),
        "evidence_correct_answer_wrong_rate": val(m["evidence_correct_answer_wrong_rate"]),
        "plan_correct_evidence_wrong_rate": val(m["plan_correct_evidence_wrong_rate"]),
    }


def paired_stats(old, new, items_old, items_new, cluster_by_id, ids=None, cluster_unit="chart_id_or_parent"):
    by_old = {x["id"]: x for x in items_old}; by_new = {x["id"]: x for x in items_new}
    if ids is None: ids = sorted(set(by_old) & set(by_new))
    ids = [i for i in ids if i in by_old and i in by_new]
    a = np.array([1.0 if by_old[i]["answer_accuracy"] else 0.0 for i in ids], dtype=float)
    b = np.array([1.0 if by_new[i]["answer_accuracy"] else 0.0 for i in ids], dtype=float)
    both_correct = int(np.sum((a == 1) & (b == 1)))
    both_wrong = int(np.sum((a == 0) & (b == 0)))
    corrected = int(np.sum((a == 0) & (b == 1)))
    degraded = int(np.sum((a == 1) & (b == 0)))
    acc_a = float(a.mean()) if len(a) else None; acc_b = float(b.mean()) if len(b) else None
    diff = (acc_b - acc_a) if len(a) else None
    # McNemar exact binomial on discordant pairs
    disc = corrected + degraded
    if disc:
        p = float(binomtest(corrected, disc, 0.5, alternative="two-sided").pvalue)
        stat = float((abs(corrected - degraded) - 1) ** 2 / disc) if disc else 0.0
    else:
        p = 1.0; stat = 0.0
    # cluster bootstrap by parent_chart_id for H-full (and uniform cluster key otherwise)
    cl = {}
    for k, i in enumerate(ids):
        c = cluster_by_id.get(i, i)
        cl.setdefault(c, []).append(k)
    clusters = list(cl.values()); kc = len(clusters)
    rng = np.random.default_rng(BOOT_SEED)
    boot = []
    if kc:
        sums_diff = np.array([float(np.sum(b[idx] - a[idx])) for idx in clusters])
        sums_n = np.array([float(len(idx)) for idx in clusters])
        draws = rng.integers(0, kc, size=(BOOT_N, kc))
        vals = sums_diff[draws].sum(axis=1) / sums_n[draws].sum(axis=1)
        ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    else:
        ci = [None, None]
    return {"n": len(ids), "corrected": corrected, "degraded": degraded,
            "both_correct": both_correct, "both_wrong": both_wrong,
            "accuracy_old": acc_a, "accuracy_new": acc_b, "accuracy_diff": diff,
            "ci95_low": ci[0], "ci95_high": ci[1], "ci_method": f"cluster_bootstrap_B{BOOT_N}_seed{BOOT_SEED}",
            "cluster_unit": cluster_unit,
            "n_clusters": kc, "mcnemar_corrected": corrected, "mcnemar_degraded": degraded,
            "mcnemar_statistic": stat, "mcnemar_p_value": p, "mcnemar_method": "exact_binomial_two_sided"}


def main():
    prep = json.loads((OUT / "manifest_prep.json").read_text())
    AI_SLICE = load_jsonl(V6 / "manifests/dev300_ai_binary_slice.jsonl")
    ai_truth = {r["id"]: {"lookup": "lookup", "calculate": "calculate"}[r["ai_binary_candidate"]] for r in AI_SLICE}
    ai_ids = set(ai_truth)
    recs_by_ds = {ds: truth_records(ds) for ds in DATASETS}
    rec_by_id = {ds: {r["id"]: r for r in recs_by_ds[ds]} for ds in DATASETS}
    cluster_by_ds = {ds: {r["id"]: (r.get("parent_chart_id") or r.get("chart_id") or r["id"]) for r in recs_by_ds[ds]} for ds in DATASETS}
    all_items = {}; raw_manifest = {}
    for model in MODELS:
        for dataset in DATASETS:
            for protocol in PROTOCOLS:
                raw_preds, src_info = load_raw_predictions(model, dataset, protocol, prep, recs_by_ds[dataset])
                rec_by = rec_by_id[dataset]
                ids = [p.get("id") for p in raw_preds]
                if len(ids) != len(set(ids)):
                    raise ValueError(f"duplicate prediction IDs {model} {dataset} {protocol}")
                if set(ids) != set(rec_by):
                    raise ValueError(f"prediction ID mismatch {model} {dataset} {protocol}: missing={sorted(set(rec_by)-set(ids))[:5]} extra={sorted(set(ids)-set(rec_by))[:5]}")
                # prompt hash per manifest row
                man_rows = load_jsonl(OUT / "manifests" / f"{dataset}_{protocol}.jsonl")
                prompt_hash = {r["id"]: hashlib.sha256(r["prompt"].encode()).hexdigest() for r in man_rows}
                items = []
                pred_by = {p["id"]: p for p in raw_preds}
                adapter_info = model_adapter_info(model)
                # locate run_config for this raw prediction source
                if src_info.get("reused_existing_e9"):
                    rc_path = (ROOT / src_info["source"]).parent / "run_config.json"
                else:
                    rc_path = (ROOT / src_info["source"]).parent / "run_config.json"
                rc_hash = sha(rc_path) if rc_path.exists() else None
                for rid in [r["id"] for r in recs_by_ds[dataset]]:
                    rec = rec_by[rid]; pred = pred_by[rid]
                    scored = score_item(rec, pred, protocol)
                    item = {"id": rid, "model": model, "model_name": MODELS[model]["model_name"], "dataset": dataset, "protocol": protocol,
                            "question": rec["question"], "gold": rec["answer"], "task_label": rec.get("_task_label"),
                            "task_prelabel": rec.get("_task_prelabel"), "chart_id": rec.get("chart_id"),
                            "parent_chart_id": rec.get("parent_chart_id"), "source": rec.get("source"),
                            "chart_type": rec.get("chart_type"), "prompt_sha256": prompt_hash.get(rid),
                            "model_base": adapter_info["base_model"], "adapter_path": adapter_info["adapter_path"],
                            "adapter_sha256": adapter_info["adapter_sha256"], "adapter_config_sha256": adapter_info["adapter_config_sha256"],
                            "run_config_sha256": rc_hash,
                            "output_tokens": pred.get("output_tokens"), "latency_ms": pred.get("latency_ms"),
                            "preprocess_ms": pred.get("preprocess_ms"), "input_tokens": pred.get("input_tokens"),
                            **scored}
                    # keep original inference fields where present, including raw_output/parsed fields
                    for k, v in pred.items():
                        if k not in item: item[k] = v
                    items.append(item)
                # write enriched predictions csv? jsonl
                ppath = OUT / "predictions" / model / f"{dataset}_{protocol}.jsonl"
                write_jsonl(ppath, items)
                all_items[(model, dataset, protocol)] = items
                rc_path = ((ROOT / src_info["source"]).parent / "run_config.json")
                rc_checks = {"run_config_exists": rc_path.exists()}
                if rc_path.exists():
                    rc = json.loads(rc_path.read_text())
                    rc_checks.update({
                        "adapter_sha256_matches": rc.get("adapter_sha256") == adapter_info["adapter_sha256"],
                        "model_base_matches": Path(rc.get("model", "")).resolve() == Path(adapter_info["base_model"]).resolve(),
                        "max_new_tokens_512": int(rc.get("max_new_tokens", -1)) == 512,
                        "do_sample_false": rc.get("do_sample") is False,
                        "attn_sdpa": rc.get("attn_implementation") == "sdpa",
                        "image_pixels_match": int(rc.get("image_max_pixels", 0)) == 16777216 and int(rc.get("image_min_pixels", 0)) == 65536,
                        "record_prompt_true": rc.get("record_prompt") is True,
                        "evidence_none": rc.get("evidence") == "none" and rc.get("no_image") is False,
                    })
                raw_manifest[f"{model}|{dataset}|{protocol}"] = {
                    **src_info, "n": len(items), "predictions": str(ppath.relative_to(ROOT)), "predictions_sha256": sha(ppath),
                    "prompt_hashes_unique": len(set(prompt_hash.values())), "prompt_sha256_set": sorted(set(prompt_hash.values())),
                    "errors": sum(1 for x in items if x.get("error")), "avg_output_tokens": mean([x.get("output_tokens") for x in items]),
                    "avg_latency_ms": mean([x.get("latency_ms") for x in items]),
                    "run_config_path": str(rc_path.relative_to(ROOT)) if rc_path.exists() else None,
                    "run_config_sha256": sha(rc_path) if rc_path.exists() else None,
                    "run_config_checks": rc_checks,
                }
                assert all(rc_checks.values()), (model, dataset, protocol, rc_checks)
                print("scored", model, dataset, protocol, len(items), "errors", raw_manifest[f"{model}|{dataset}|{protocol}"]["errors"], flush=True)
    # metrics + task breakdown
    metrics_rows = []; detail_metrics = {}; task_rows = []
    ruledefs = [
        ("overall", None),
        ("rule:lookup", lambda r: r.get("_task_prelabel") == "lookup"),
        ("rule:arithmetic", lambda r: r.get("_task_prelabel") == "arithmetic"),
        ("rule:comparison", lambda r: r.get("_task_prelabel") == "comparison"),
        ("rule:counting", lambda r: r.get("_task_prelabel") == "counting"),
        ("rule:extremum", lambda r: r.get("_task_prelabel") == "extremum"),
        ("rule:other_or_uncertain", lambda r: r.get("_task_prelabel") == "other_or_uncertain"),
        ("rule:other_tasks_and_uncertain", lambda r: r.get("_task_prelabel") in ("comparison", "counting", "extremum", "other_or_uncertain")),
    ]
    for model in MODELS:
        for dataset in DATASETS:
            for protocol in PROTOCOLS:
                items = all_items[(model, dataset, protocol)]
                m = aggregate_metrics(items, dataset, protocol)
                detail_metrics[f"{model}|{dataset}|{protocol}"] = m
                metrics_rows.append(flatten_metrics(model, dataset, protocol, m))
                # task slices
                if dataset == "h_lookup":
                    task_rows.append({**flatten_metrics(model, dataset, protocol, m), "slice": "overall", "slice_type": "dataset", "confirmed": True})
                    task_rows.append({**flatten_metrics(model, dataset, protocol, m), "slice": "task:lookup", "slice_type": "gold_task", "confirmed": True})
                elif dataset == "h_full":
                    task_rows.append({**flatten_metrics(model, dataset, protocol, m), "slice": "overall", "slice_type": "dataset", "confirmed": True})
                    task_rows.append({**flatten_metrics(model, dataset, protocol, m), "slice": "task:calculate", "slice_type": "gold_task", "confirmed": True})
                else:
                    for sname, fn in ruledefs:
                        if fn is None:
                            sub = items
                        else:
                            sub = [x for x in items if fn(rec_by_id["dev300"][x["id"]])]
                        if not sub:
                            continue
                        mm = aggregate_metrics(sub, dataset, protocol)
                        task_rows.append({**flatten_metrics(model, dataset, protocol, mm), "slice": sname, "slice_type": "dev300_rule_prelabel_unconfirmed" if sname != "overall" else "dataset", "confirmed": False})
                    # AI exploratory subsets (truth = ai_binary_candidate)
                    for sname, sids in [("ai_binary:lookup", {i for i, t in ai_truth.items() if t == "lookup"}),
                                        ("ai_binary:calculate", {i for i, t in ai_truth.items() if t == "calculate"}),
                                        ("ai_binary:all_198", ai_ids)]:
                        sub = [x for x in items if x["id"] in sids]
                        mm = aggregate_metrics(sub, dataset, protocol, truth_by_id=ai_truth)
                        task_rows.append({**flatten_metrics(model, dataset, protocol, mm), "slice": sname, "slice_type": "dev300_ai_review_exploratory_unconfirmed", "confirmed": False})
    write_csv(OUT / "metrics.csv", metrics_rows)
    write_csv(OUT / "task_breakdown.csv", task_rows)
    # paired comparisons
    pair_rows = []
    # scopes: all dataset overall + dev300 rule/AI subsets for answer accuracy
    for old, new, comp in COMPARISONS:
        for dataset in DATASETS:
            for protocol in PROTOCOLS:
                ids = [r["id"] for r in recs_by_ds[dataset]]
                pr = paired_stats(old, new, all_items[(old, dataset, protocol)], all_items[(new, dataset, protocol)], cluster_by_ds[dataset], ids, cluster_unit=("parent_chart_id" if dataset == "h_full" else "chart_id_or_parent"))
                pair_rows.append({"comparison": comp, "model_old": old, "model_new": new, "dataset": dataset, "protocol": protocol, "scope": "overall", "metric": "answer_accuracy", **pr})
                if protocol in ("p2", "p3"):
                    # execution+fallback paired using alternate correctness
                    by_old = {x["id"]: x for x in all_items[(old, dataset, protocol)]}
                    by_new = {x["id"]: x for x in all_items[(new, dataset, protocol)]}
                    # temporarily map fields by generic helper below
                    a = np.array([1.0 if by_old[i].get("execution_plus_fallback_correct") else 0.0 for i in ids])
                    b = np.array([1.0 if by_new[i].get("execution_plus_fallback_correct") else 0.0 for i in ids])
                    corr = int(np.sum((a == 0) & (b == 1))); deg = int(np.sum((a == 1) & (b == 0)))
                    disc = corr + deg
                    pval = float(binomtest(corr, disc, 0.5, alternative="two-sided").pvalue) if disc else 1.0
                    stat = float((abs(corr - deg) - 1) ** 2 / disc) if disc else 0.0
                    cl = defaultdict(list)
                    for k, i in enumerate(ids): cl[cluster_by_ds[dataset][i]].append(k)
                    cl = list(cl.values()); kc = len(cl); rng = np.random.default_rng(BOOT_SEED)
                    vals = None
                    if kc:
                        sd = np.array([float(np.sum(b[idx] - a[idx])) for idx in cl]); sn = np.array([float(len(idx)) for idx in cl])
                        draws = rng.integers(0, kc, size=(BOOT_N, kc)); vals = sd[draws].sum(axis=1) / sn[draws].sum(axis=1)
                    pair_rows.append({"comparison": comp, "model_old": old, "model_new": new, "dataset": dataset, "protocol": protocol, "scope": "overall", "metric": "execution_plus_fallback_accuracy",
                                      "n": len(ids), "corrected": corr, "degraded": deg,
                                      "both_correct": int(np.sum((a == 1) & (b == 1))), "both_wrong": int(np.sum((a == 0) & (b == 0))),
                                      "accuracy_old": float(a.mean()) if len(a) else None, "accuracy_new": float(b.mean()) if len(b) else None,
                                      "accuracy_diff": float(b.mean() - a.mean()) if len(a) else None,
                                      "ci95_low": float(np.percentile(vals, 2.5)) if vals is not None else None,
                                      "ci95_high": float(np.percentile(vals, 97.5)) if vals is not None else None,
                                      "ci_method": f"cluster_bootstrap_B{BOOT_N}_seed{BOOT_SEED}", "cluster_unit": "parent_chart_id" if dataset == "h_full" else "chart_or_parent",
                                      "n_clusters": kc, "mcnemar_corrected": corr, "mcnemar_degraded": deg, "mcnemar_statistic": stat, "mcnemar_p_value": pval, "mcnemar_method": "exact_binomial_two_sided"})
                # dev300 extra scopes answer accuracy
                if dataset == "dev300":
                    for scope, pred in [
                        ("rule:lookup", lambda rec: rec.get("_task_prelabel") == "lookup"),
                        ("rule:arithmetic", lambda rec: rec.get("_task_prelabel") == "arithmetic"),
                        ("rule:other_tasks_and_uncertain", lambda rec: rec.get("_task_prelabel") in ("comparison", "counting", "extremum", "other_or_uncertain")),
                        ("ai_binary:lookup", lambda rec: rec["id"] in ai_ids and ai_truth[rec["id"]] == "lookup"),
                        ("ai_binary:calculate", lambda rec: rec["id"] in ai_ids and ai_truth[rec["id"]] == "calculate"),
                        ("ai_binary:all_198", lambda rec: rec["id"] in ai_ids),
                    ]:
                        ids = [r["id"] for r in recs_by_ds["dev300"] if pred(r)]
                        pr = paired_stats(old, new, all_items[(old, dataset, protocol)], all_items[(new, dataset, protocol)], cluster_by_ds[dataset], ids, cluster_unit=("parent_chart_id" if dataset == "h_full" else "chart_id_or_parent"))
                        pair_rows.append({"comparison": comp, "model_old": old, "model_new": new, "dataset": dataset, "protocol": protocol, "scope": scope, "metric": "answer_accuracy", **pr})
    write_csv(OUT / "paired_comparison.csv", pair_rows)
    # error analysis summary
    err_rows = []
    for model in MODELS:
        for dataset in DATASETS:
            for protocol in PROTOCOLS:
                items = all_items[(model, dataset, protocol)]
                truth = {r["id"]: r.get("_task_label") for r in recs_by_ds[dataset]}
                def cnt(pred): return sum(1 for x in items if pred(x))
                err_rows.append({
                    "model": model, "dataset": dataset, "protocol": protocol, "n": len(items),
                    "error_count": cnt(lambda x: bool(x.get("error"))),
                    "parse_failure_count": cnt(lambda x: x.get("parse_failure") is True),
                    "strict_format_fail_count": cnt(lambda x: x.get("strict_format_valid") is False),
                    "expression_missing_count": cnt(lambda x: x.get("expression_state") == "missing"),
                    "expression_invalid_count": cnt(lambda x: x.get("expression_state") == "invalid"),
                    "expression_valid_empty_count": cnt(lambda x: x.get("expression_state") == "valid_empty"),
                    "expression_valid_arithmetic_count": cnt(lambda x: x.get("expression_state") == "valid_arithmetic"),
                    "expression_valid_single_variable_count": cnt(lambda x: x.get("expression_state") == "valid_single_variable"),
                    "plan_present_count": cnt(lambda x: x.get("plan_present") is True),
                    "plan_valid_count": cnt(lambda x: x.get("plan_valid") is True),
                    "plan_invalid_count": cnt(lambda x: x.get("plan_present") is True and x.get("plan_valid") is False),
                    "plan_missing_count": cnt(lambda x: x.get("plan_present") is False),
                    "plan_expression_conflict_count": cnt(lambda x: x.get("plan_valid") is True and x.get("plan_expression_consistent") is False),
                    "plan_correct_count": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"])),
                    "execution_structured_count": cnt(lambda x: x.get("execution_mode") == "structured_execution"),
                    "direct_fallback_count": cnt(lambda x: x.get("execution_mode") == "direct_fallback"),
                    "no_answer_count": cnt(lambda x: x.get("execution_mode") == "no_answer"),
                    "execution_only_correct_count": cnt(lambda x: x.get("execution_only_correct") is True),
                    "execution_plus_fallback_correct_count": cnt(lambda x: x.get("execution_plus_fallback_correct") is True),
                    "answer_wrong_count": cnt(lambda x: x.get("answer_accuracy") is False),
                    "evidence_correct_count": cnt(lambda x: x.get("evidence_correct") is True),
                    "evidence_correct_answer_wrong_count": cnt(lambda x: x.get("evidence_correct") is True and x.get("answer_accuracy") is False),
                    "plan_correct_gold_evidence_count": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"]) and x.get("evidence_correct") is not None),
                    "plan_correct_evidence_wrong_count": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"]) and x.get("evidence_correct") is False),
                    "unnecessary_arithmetic_count": sum(1 for x in items if truth.get(x["id"]) == "lookup" and x.get("unnecessary_arithmetic") is True),
                    "truncated_count": cnt(lambda x: x.get("truncated") is True),
                })
    write_csv(OUT / "error_analysis.csv", err_rows)
    # evaluation manifest
    eval_files = {"evaluate_e10.py": sha(V6 / "scripts/evaluate_e10.py"), "evaluate_e10_stage1.py": sha(V6 / "scripts/evaluate_e10_stage1.py"),
                  "chart_eval.py": sha(ROOT / "scripts/chart_eval.py"), "execution_policy.py": sha(ROOT / "v5/d6/execution_policy.py"),
                  "run_inference.py": sha(ROOT / "scripts/run_inference.py"), "build_e10_stage1_manifests.py": sha(V6 / "scripts/build_e10_stage1_manifests.py"),
                  "run_e10_stage1_inference.sh": sha(V6 / "scripts/run_e10_stage1_inference.sh")}
    manifest = {
        "schema": "v6_e10_stage1_eval_manifest_v1", "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "stage1_evaluation_complete",
        "boundary": {"step": 432, "models": list(MODELS), "datasets": DATASETS, "protocols": PROTOCOLS,
                     "primary_protocols": ["direct", "p2"], "supplementary_protocol": "p3",
                     "no_new_training": True, "no_extra_seeds": True, "no_e10_c": True,
                     "forbidden_test_or_holdout_accessed": False, "no_data_config_history_modified": True},
        "models": {mk: model_adapter_info(mk) for mk in MODELS},
        "datasets": {ds: {"n": len(recs_by_ds[ds]), "source": {"dev300": "data/processed/dev_300/dev_300.jsonl", "h_full": "v4/data/h_full_300.jsonl", "h_lookup": "v6/manifests/h_lookup.jsonl"}[ds],
                          "manifest_paths": {p: prep["manifests"][p]["datasets"][ds] for p in PROTOCOLS}}
                     for ds in DATASETS},
        "protocols": {"direct": {"prompt": prep["prompte_metadata"]["direct"], "description": "native direct QA prompt; no process tags expected"},
                      "p2": {"prompt": prep["prompte_metadata"]["p2"], "description": "frozen P2 structured answer prompt; optional Plan allowed; no plan requirement"},
                      "p3": {"prompt": prep["prompte_metadata"]["p3"], "description": "frozen P3 planning diagnostic prompt; explicit valid Plan required; same prompt for E9/E10-A/E10-B"}},
        "inference_config": {"base_model": "/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct", "dtype": "bfloat16", "attn_implementation": "sdpa",
                             "max_new_tokens": 512, "do_sample": False, "image_max_pixels": 16777216, "image_min_pixels": 65536,
                             "record_prompt": True, "evidence": "none", "no_image": False, "decoding": "greedy deterministic",
                             "all_models_same_config": True},
        "e9_reuse_validation": prep["e9_reuse_validation"],
        "raw_prediction_sources": raw_manifest,
        "scoring_definition": {
            "answer_accuracy": "content_answer_accuracy from frozen chart_eval.evaluate(prompt='P0' Direct; 'P2' P2/P3); P3 uses same structured tag parser because plan tag ignored by evaluator",
            "strict_format_rate": "strict_format_check protocol-specific (P2 unique ordered evidence/expression/answer; P3 plus valid explicit plan; expression legal; arithmetic references evidence variables); null Direct",
            "parse_failure_rate": "Direct: error/empty/no extractable answer tag or bare answer; structured: error/empty/missing-or-empty <answer> tag; denominator all n",
            "expression_valid_rate": "expression state not missing/invalid; legal empty/arithmetic/single-variable/other all valid; null Direct",
            "execution_accuracy": "frozen D6.3 policy mode==structured_execution AND policy final answer correct; denominator all n; null Direct",
            "execution_plus_fallback_accuracy": "frozen D6.3 policy final answer correct regardless execution or direct fallback; denominator all n; null Direct",
            "evidence_f1": "frozen chart_eval.evidence_f1 mean on items with gold evidence; null Direct/dev300",
            "unit_accuracy": "frozen chart_cal unit_aware_correct mean; all datasets/protocols",
            "expression_accuracy": "normalized predicted expression == gold expression with valid expression tag; gold-expression datasets h_full/h_lookup; null Direct/dev300",
            "unnecessary_arithmetic_rate": "valid_arithmetic Expression / lookup-truth items; null if no lookup truth; null Direct",
            "empty_expression_rate": "valid_empty Expression / lookup-truth items; null if no lookup truth; null Direct",
            "explicit_plan_coverage": "valid explicit Plan tag / all n; null Direct",
            "explicit_plan_accuracy": "valid explicit Plan correct vs binary truth / all n (ALL SAMPLE DENOMINATOR; unknown/nonbinary truth counted incorrect); null Direct",
            "inferred_task_accuracy": "expression-derived valid decision (empty=lookup, valid arithmetic=calculate; invalid/missing/single-variable=invalid) correct vs binary truth / all n; null Direct",
            "plan_expression_consistency": "valid Plan + valid expression decision + matching labels / valid explicit Plan rows; null if no valid Plan or Direct",
            "evidence_correct_answer_wrong_rate": "conditional P(answer wrong | Evidence F1==1) on gold-evidence items; structured only",
            "plan_correct_evidence_wrong_rate": "conditional P(Evidence F1<1 | valid explicit Plan correct and gold evidence available); structured only",
            "dev300_labels": "original rule prelabels unconfirmed; plan/inferred binary truth uses lookup+arithmetic only; comparison/counting/extremum/other_or_uncertain reported separately and excluded from binary Plan truth",
            "dev300_ai_slice": "AI-reviewed exploratory subset 157 lookup + 41 calculate from dev300_ai.csv; truth = ai_binary_candidate; unconfirmed; full dev300 always retained",
        },
        "metric_aggregation": detail_metrics,
        "eval_files_sha256": eval_files,
        "predictions": raw_manifest,
        "outputs": {"metrics_csv": "v6/reports/e10_stage1_eval/metrics.csv", "task_breakdown_csv": "v6/reports/e10_stage1_eval/task_breakdown.csv",
                    "paired_comparison_csv": "v6/reports/e10_stage1_eval/paired_comparison.csv", "error_analysis_csv": "v6/reports/e10_stage1_eval/error_analysis.csv",
                    "predictions_dir": "v6/reports/e10_stage1_eval/predictions", "report": "v6/reports/e10_stage1_eval/evaluation_report.md"},
        "statistics": {"bootstrap_B": BOOT_N, "bootstrap_seed": BOOT_SEED, "cluster_bootstrap_H_full": "parent_chart_id", "mcnemar": "exact binomial two-sided on discordant pairs; continuity-corrected chi-square statistic reported"},
        "smoke_checks": {
            "unit_tests_log": "v6/reports/e10_stage1_eval/unit_tests.txt",
            "unit_tests_passed": Path(OUT / "unit_tests.txt").exists() and "OK" in (OUT / "unit_tests.txt").read_text(),
            "smoke_dirs": {d.name: {"n": len(load_jsonl(d / "predictions.jsonl")), "errors": sum(1 for x in load_jsonl(d / "predictions.jsonl") if x.get("error"))} for d in sorted((OUT / "smoke").iterdir()) if d.is_dir() and (d / "predictions.jsonl").exists()},
        },
        "inference_config_validation_all_pass": all(all(v.get("run_config_checks", {}).values()) for v in raw_manifest.values()),
    }
    (OUT / "evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    # report markdown
    def vfmt(v, pct=False):
        if v is None: return "—"
        if isinstance(v, (int, np.integer)): return str(int(v))
        if pct: return f"{100*v:.2f}%"
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    md = ["# E10 stage-1 evaluation report", "", f"Generated: {manifest['generated_at']}", "",
          "Status: **stage1 evaluation complete**. E9-432 historical control, E10-A-432 and E10-B-432 (`step 432`) evaluated on H-lookup (150), H-full (300), dev_300 (300) with Direct, frozen P2, and frozen P3. Direct/P2 primary; P3 supplementary diagnostic. No new training/seeds/E10-C; no Clean Test, Official Test, or ChartQAPro Holdout access.", "",
          "## Models and inference", "",
          "- Base: Qwen3-VL-2B-Instruct, bfloat16, SDPA, greedy, max_new_tokens=512, image pixels 16777216/65536, record prompt; same inference config for all models and protocols.",
          "- E9-432 adapter `v5/runs/full_e9_s42/checkpoint-432`; E10-A `v6/runs/full_e10_a_s42/checkpoint-432`; E10-B `v6/runs/full_e10_b_s42/checkpoint-432`.",
          "- Existing E9 predictions reused only after exact data/prompt/decode/config checks for dev300 Direct/P2 and H-lookup Direct/P2; E9 H-full P2 old manifest prompt mismatch -> re-inferred; E9 H-full Direct and all P3 re-inferred. All E10-A/B predictions freshly inferred.", "",
          "## Overall metrics (primary P2)", "",
          "| dataset | model | n | Answer Acc | Strict Format | Parse Fail | Expr Valid | Exec Acc | Exec+Fallback | Ev F1 | Unit Acc | Expr Acc | Unnec Arith | Empty Expr | Plan Cov | Plan Acc (all n) | Inferred Acc | Plan-Expr Cons | tokens | latency ms |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for model in MODELS:
            r = next(x for x in metrics_rows if x["model"] == model and x["dataset"] == ds and x["protocol"] == "p2")
            md.append(f"| {ds} | {model} | {r['n']} | {vfmt(r['answer_accuracy'],True)} | {vfmt(r['strict_format_rate'],True)} | {vfmt(r['parse_failure_rate'],True)} | {vfmt(r['expression_valid_rate'],True)} | {vfmt(r['execution_accuracy'],True)} | {vfmt(r['execution_plus_fallback_accuracy'],True)} | {vfmt(r['evidence_f1'])} | {vfmt(r['unit_accuracy'],True)} | {vfmt(r['expression_accuracy'],True)} | {vfmt(r['unnecessary_arithmetic_rate'],True)} | {vfmt(r['empty_expression_rate'],True)} | {vfmt(r['explicit_plan_coverage'],True)} | {vfmt(r['explicit_plan_accuracy'],True)} | {vfmt(r['inferred_task_accuracy'],True)} | {vfmt(r['plan_expression_consistency'],True)} | {vfmt(r['avg_output_tokens'],False)} | {vfmt(r['avg_latency_ms'],False)} |")
    md += ["", "## All-protocol Answer Accuracy / Execution+Fallback", "", "| dataset | model | Direct Answer | P2 Answer | P3 Answer | P2 Exec+FB | P3 Exec+FB |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for model in MODELS:
            get = lambda proto: next(x for x in metrics_rows if x["model"] == model and x["dataset"] == ds and x["protocol"] == proto)
            md.append(f"| {ds} | {model} | {vfmt(get('direct')['answer_accuracy'],True)} | {vfmt(get('p2')['answer_accuracy'],True)} | {vfmt(get('p3')['answer_accuracy'],True)} | {vfmt(get('p2')['execution_plus_fallback_accuracy'],True)} | {vfmt(get('p3')['execution_plus_fallback_accuracy'],True)} |")
    # paired table primary P2
    md += ["", "## Paired comparisons (Answer Accuracy, P2; H-full CI clustered by parent_chart_id)", "", "| comparison | dataset | corrected | degraded | both correct | both wrong | acc old | acc new | diff | 95% CI | McNemar p |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for pr in pair_rows:
        if pr["metric"] == "answer_accuracy" and pr["protocol"] == "p2" and pr["scope"] == "overall":
            md.append(f"| {pr['comparison']} | {pr['dataset']} | {pr['corrected']} | {pr['degraded']} | {pr['both_correct']} | {pr['both_wrong']} | {vfmt(pr['accuracy_old'],True)} | {vfmt(pr['accuracy_new'],True)} | {vfmt(pr['accuracy_diff'],True)} | [{vfmt(pr['ci95_low'],True)}, {vfmt(pr['ci95_high'],True)}] | {pr['mcnemar_p_value']:.4g} |")
    # task breakdown dev300 P2
    md += ["", "## dev_300 task breakdown (P2 Answer Acc / Strict Format / Parse Fail / Unnec Arith / Empty Expr / Plan Acc all n)", "", "| slice | model | n | Answer Acc | Strict Fmt | Parse Fail | Unnec Arith | Empty Expr | Plan Acc | Inferred Acc |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sname in ["overall", "rule:lookup", "rule:arithmetic", "rule:comparison", "rule:counting", "rule:extremum", "rule:other_or_uncertain", "ai_binary:lookup", "ai_binary:calculate", "ai_binary:all_198"]:
        for model in MODELS:
            r = next(x for x in task_rows if x["model"] == model and x["dataset"] == "dev300" and x["protocol"] == "p2" and x["slice"] == sname)
            md.append(f"| {sname} | {model} | {r['n']} | {vfmt(r['answer_accuracy'],True)} | {vfmt(r['strict_format_rate'],True)} | {vfmt(r['parse_failure_rate'],True)} | {vfmt(r['unnecessary_arithmetic_rate'],True)} | {vfmt(r['empty_expression_rate'],True)} | {vfmt(r['explicit_plan_accuracy'],True)} | {vfmt(r['inferred_task_accuracy'],True)} |")
    md += ["", "## Focus analyses", "",
           "- Over-computation: H-lookup/dev300 lookup `unnecessary_arithmetic_rate` and `empty_expression_rate` are reported above and in `metrics.csv`/`task_breakdown.csv`; compare E9, E10-A, E10-B across Direct/P2/P3. Direct has no expression, so N/A.",
           "- Arithmetic retention: H-full Answer Accuracy and Exec+Fallback are above; paired E9→E10-A and E10-A→E10-B corrected/degraded counts and clustered CIs in `paired_comparison.csv`.",
           "- Explicit Plan benefit: E10-A→E10-B paired comparison; explicit Plan coverage/accuracy (all-sample denominator) and consistency; Plan is optional in P2 and required in P3.",
           "- Transfer from synthetic to natural: compare H-full/H-lookup vs dev_300 whole, lookup/arithmetic slices, and other_tasks_and_uncertain; AI-reviewed 157/41 subset reported separately and unconfirmed.",
           f"- Evidence correct but answer wrong: see `evidence_correct_answer_wrong_rate` in metrics and counts in `error_analysis.csv` (conditional on Evidence F1==1, gold-evidence datasets, structured protocols).",
           f"- Plan correct but Evidence wrong: see `plan_correct_evidence_wrong_rate` and error counts (conditional on valid explicit Plan correct with gold evidence).", "",
           "## Artifacts and verification", "",
           "- `evaluation_manifest.json` — model/dataset/protocol/config/prompt hashes, reuse checks, metric definitions, aggregation counts.",
           "- `metrics.csv`, `task_breakdown.csv`, `paired_comparison.csv`, `error_analysis.csv`, `predictions/` (27 per-model/dataset/protocol JSONL files with raw output, parsed tags, per-item stage1 scores).",
           "- Independent recomputation is run separately by `v6/scripts/verify_e10_stage1_eval.py` and saved in `independent_recheck.json`.", "",
           "Boundary: this stage stops after evaluation report; no follow-up training, checkpoint selection, or final-test evaluation is started.", ""]
    (OUT / "evaluation_report.md").write_text("\n".join(md))
    print(json.dumps({"status": "complete", "combos": len(raw_manifest), "metrics_rows": len(metrics_rows), "task_rows": len(task_rows), "paired_rows": len(pair_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
