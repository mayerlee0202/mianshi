#!/usr/bin/env python3
"""Independent recomputation of E10 stage-1 evaluation summaries from raw predictions."""
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
OUT = V6 / "reports/e10_stage1_eval"
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(V6 / "scripts")); sys.path.insert(0, str(ROOT / "v5/d6"))
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, parse_bare_answer, norm_expr  # noqa: E402
from execution_policy import resolve_final_answer  # noqa: E402
import evaluate_e10 as ev  # noqa: E402

MODELS = ["E9", "E10_A", "E10_B"]; DATASETS = ["dev300", "h_full", "h_lookup"]; PROTOCOLS = ["direct", "p2", "p3"]
REQ_COLS = ["answer_accuracy", "strict_format_rate", "parse_failure_rate", "expression_valid_rate",
            "execution_accuracy", "execution_plus_fallback_accuracy", "avg_output_tokens", "avg_latency_ms",
            "evidence_f1", "unit_accuracy", "expression_accuracy", "unnecessary_arithmetic_rate",
            "empty_expression_rate", "explicit_plan_coverage", "explicit_plan_accuracy",
            "inferred_task_accuracy", "plan_expression_consistency",
            "evidence_correct_answer_wrong_rate", "plan_correct_evidence_wrong_rate"]


def load_jsonl(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


def recs_for(ds):
    if ds == "h_lookup":
        rows = load_jsonl(V6 / "manifests/h_lookup.jsonl")
        for r in rows: r["_task_label"] = "lookup"; r["_task_prelabel"] = "lookup"
        return rows
    if ds == "h_full":
        rows = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
        for r in rows: r["_task_label"] = "calculate"; r["_task_prelabel"] = "calculate"
        return rows
    rows = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
    lab = {r["id"]: r for r in load_jsonl(V6 / "manifests/dev300_task_types.jsonl")}
    for r in rows:
        l = lab[r["id"]]; r["_task_prelabel"] = l["task_type_prelabel"]
        r["_task_label"] = {"lookup": "lookup", "arithmetic": "calculate"}.get(l["task_type_prelabel"])
    return rows


def recompute_item(rec, pred, protocol):
    raw = pred.get("raw_output") or ""; err = pred.get("error")
    m = evaluate(raw, rec, prompt="P0" if protocol == "direct" else "P2")
    ans_ok = bool(m["content_answer_accuracy"]); unit_ok = bool(m["unit_aware_accuracy"])
    d = {"id": rec["id"], "answer_accuracy": ans_ok, "unit_accuracy": unit_ok,
         "output_tokens": pred.get("output_tokens"), "latency_ms": pred.get("latency_ms"),
         "strict_format_valid": None, "parse_failure": None, "expression_valid": None,
         "expression_state": None, "expression_decision": None, "execution_only_correct": None,
         "execution_plus_fallback_correct": None, "evidence_f1": None, "evidence_correct": None,
         "expression_exact_correct": None, "unnecessary_arithmetic": None, "empty_expression": None,
         "plan_present": None, "plan_valid": None, "plan_label": None, "plan_expression_consistent": None}
    if protocol == "direct":
        if err or not str(raw).strip(): d["parse_failure"] = True
        else:
            at = get_tag(raw, "answer")
            d["parse_failure"] = not bool((at and str(at).strip()) or (parse_bare_answer(raw) is not None))
        return d
    p = ev.parse_plan_state(raw); x = ev.parse_expression_state(raw)
    d["strict_format_valid"] = ev.strict_format_check(raw, protocol)[0]
    ans_tag = get_tag(raw, "answer")
    d["parse_failure"] = bool(err) or not str(raw).strip() or ans_tag is None or not str(ans_tag).strip()
    d["expression_state"] = x["state"]
    d["expression_valid"] = x["state"] not in ("missing", "invalid")
    d["expression_decision"] = x["decision"] if x["decision"] in ("lookup", "calculate") else None
    pol = resolve_final_answer(raw); text = pol.get("answer", "") if pol.get("mode") != "no_answer" else ""
    ex_ok = bool(text and evaluate(f"<answer>{text}</answer>", rec, prompt="P0")["content_answer_accuracy"])
    d["execution_only_correct"] = bool(pol.get("mode") == "structured_execution" and ex_ok)
    d["execution_plus_fallback_correct"] = ex_ok
    gold_ev = rec.get("evidence") or []
    if gold_ev:
        ev_tag = get_tag(raw, "evidence")
        try:
            pe = parse_evidence(ev_tag, allow_empty=True) if ev_tag is not None else []
            f1 = float(evidence_f1(pe, gold_ev)["f1"])
        except Exception:
            f1 = 0.0
        d["evidence_f1"] = f1; d["evidence_correct"] = bool(f1 >= 1 - 1e-9)
    if "expression" in rec:
        ge = rec.get("expression")
        d["expression_exact_correct"] = bool(x["tag_present"] and d["expression_valid"] and norm_expr(x["expr_text"]) == norm_expr(ge))
    pv = p["state"] == "valid"
    d["plan_present"] = bool(p["tag_present"]); d["plan_valid"] = pv
    d["plan_label"] = p["label"] if pv else None
    d["plan_expression_consistent"] = bool(d["expression_valid"] and d["expression_decision"] is not None and p["label"] == d["expression_decision"]) if pv else None
    d["unnecessary_arithmetic"] = bool(x["state"] == "valid_arithmetic")
    d["empty_expression"] = bool(x["state"] == "valid_empty")
    return d


def mean(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else None


def aggregate(items, protocol, truth):
    n = len(items)
    ratio = lambda num, den: (num / den) if den else None
    out = {"n": n, "answer_accuracy": ratio(sum(x["answer_accuracy"] for x in items), n),
           "unit_accuracy": ratio(sum(x["unit_accuracy"] for x in items), n),
           "avg_output_tokens": mean([x["output_tokens"] for x in items]),
           "avg_latency_ms": mean([x["latency_ms"] for x in items])}
    for k in ["strict_format_rate", "parse_failure_rate", "expression_valid_rate", "execution_accuracy", "execution_plus_fallback_accuracy",
              "evidence_f1", "expression_accuracy", "unnecessary_arithmetic_rate", "empty_expression_rate",
              "explicit_plan_coverage", "explicit_plan_accuracy", "inferred_task_accuracy", "plan_expression_consistency",
              "evidence_correct_answer_wrong_rate", "plan_correct_evidence_wrong_rate"]:
        out[k] = None
    out["parse_failure_rate"] = ratio(sum(x["parse_failure"] for x in items), n)
    if protocol != "direct":
        out["strict_format_rate"] = ratio(sum(x["strict_format_valid"] for x in items), n)
        out["expression_valid_rate"] = ratio(sum(x["expression_valid"] for x in items), n)
        out["execution_accuracy"] = ratio(sum(x["execution_only_correct"] for x in items), n)
        out["execution_plus_fallback_accuracy"] = ratio(sum(x["execution_plus_fallback_correct"] for x in items), n)
        evr = [x["evidence_f1"] for x in items if x["evidence_f1"] is not None]
        out["evidence_f1"] = mean(evr)
        exr = [x["expression_exact_correct"] for x in items if x["expression_exact_correct"] is not None]
        out["expression_accuracy"] = ratio(sum(1 for x in exr if x), len(exr)) if exr else None
        look = [x for x in items if truth.get(x["id"]) == "lookup"]
        out["unnecessary_arithmetic_rate"] = ratio(sum(x["unnecessary_arithmetic"] for x in look), len(look)) if look else None
        out["empty_expression_rate"] = ratio(sum(x["empty_expression"] for x in look), len(look)) if look else None
        vp = [x for x in items if x["plan_valid"]]
        out["explicit_plan_coverage"] = ratio(len(vp), n)
        pc = sum(1 for x in items if x["plan_valid"] and truth.get(x["id"]) in ("lookup", "calculate") and x["plan_label"] == truth.get(x["id"]))
        out["explicit_plan_accuracy"] = ratio(pc, n)
        inf = sum(1 for x in items if x["expression_decision"] in ("lookup", "calculate") and truth.get(x["id"]) in ("lookup", "calculate") and x["expression_decision"] == truth.get(x["id"]))
        out["inferred_task_accuracy"] = ratio(inf, n)
        out["plan_expression_consistency"] = ratio(sum(1 for x in vp if x["plan_expression_consistent"]), len(vp)) if vp else None
        ec = [x for x in items if x["evidence_correct"] is True]
        out["evidence_correct_answer_wrong_rate"] = ratio(sum(1 for x in ec if not x["answer_accuracy"]), len(ec)) if ec else None
        pce = [x for x in items if x["plan_valid"] and truth.get(x["id"]) in ("lookup", "calculate") and x["plan_label"] == truth.get(x["id"]) and x["evidence_correct"] is not None]
        out["plan_correct_evidence_wrong_rate"] = ratio(sum(1 for x in pce if x["evidence_correct"] is False), len(pce)) if pce else None
    return out


def same(a, b):
    if a is None and b in (None, "", "None"): return True
    try:
        x = float(a); y = float(b)
        if not math.isfinite(x) and not math.isfinite(y): return True
        return abs(x - y) <= 1e-9
    except Exception:
        return False


def main():
    manifest = json.loads((OUT / "evaluation_manifest.json").read_text())
    metrics = list(csv.DictReader(open(OUT / "metrics.csv")))
    metric_by = {(r["model"], r["dataset"], r["protocol"]): r for r in metrics}
    recs_by = {ds: recs_for(ds) for ds in DATASETS}
    rec_map = {ds: {r["id"]: r for r in recs_by[ds]} for ds in DATASETS}
    errors = []; checks = {}; recomp = {}
    row_count = 0
    for model in MODELS:
        for ds in DATASETS:
            for proto in PROTOCOLS:
                pp = OUT / "predictions" / model / f"{ds}_{proto}.jsonl"
                preds = load_jsonl(pp)
                ids = [p["id"] for p in preds]
                expected = set(rec_map[ds])
                dup = len(ids) - len(set(ids)); missing = len(expected - set(ids)); extra = len(set(ids) - expected)
                checks[f"{model}|{ds}|{proto}|n"] = len(ids) == len(expected)
                checks[f"{model}|{ds}|{proto}|no_duplicate"] = dup == 0
                checks[f"{model}|{ds}|{proto}|no_missing_extra"] = missing == 0 and extra == 0
                if dup or missing or extra or len(ids) != len(expected):
                    errors.append(f"count/duplicate/missing {model} {ds} {proto} n={len(ids)} dup={dup} missing={missing} extra={extra}")
                items = []
                for p in preds:
                    rec = rec_map[ds][p["id"]]
                    item = recompute_item(rec, p, proto)
                    items.append(item)
                truth = {r["id"]: r.get("_task_label") for r in recs_by[ds]}
                agg = aggregate(items, proto, truth)
                recomp[(model, ds, proto)] = (items, agg)
                row = metric_by[(model, ds, proto)]
                for col in REQ_COLS:
                    if not same(agg.get(col), row.get(col)):
                        errors.append(f"metric mismatch {model} {ds} {proto} {col}: recomputed={agg.get(col)} csv={row.get(col)}")
                    checks[f"{model}|{ds}|{proto}|{col}"] = same(agg.get(col), row.get(col))
                row_count += len(items)
    # task breakdown answer accuracy independent check
    task_rows = list(csv.DictReader(open(OUT / "task_breakdown.csv")))
    preps = {r["id"]: r for r in load_jsonl(V6 / "manifests/dev300_task_types.jsonl")}
    ai_rows = {r["id"]: r for r in load_jsonl(V6 / "manifests/dev300_ai_binary_slice.jsonl")}
    for tr in task_rows:
        model, ds, proto, sl = tr["model"], tr["dataset"], tr["protocol"], tr["slice"]
        items, agg = recomp[(model, ds, proto)]
        if sl == "overall":
            ids = [x["id"] for x in items]
        elif sl.startswith("task:") and ds in ("h_lookup", "h_full"):
            ids = [x["id"] for x in items]
        elif sl.startswith("rule:"):
            key = sl.split(":", 1)[1]
            if key == "other_tasks_and_uncertain":
                allowed = {"comparison", "counting", "extremum", "other_or_uncertain"}
                ids = [x["id"] for x in items if preps[x["id"]]["task_type_prelabel"] in allowed]
            else:
                ids = [x["id"] for x in items if preps[x["id"]]["task_type_prelabel"] == key]
        elif sl.startswith("ai_binary:"):
            sub = sl.split(":", 1)[1]
            if sub == "all_198": ids = [x["id"] for x in items if x["id"] in ai_rows]
            else: ids = [x["id"] for x in items if x["id"] in ai_rows and ai_rows[x["id"]]["ai_binary_candidate"] == sub]
        else:
            errors.append(f"unknown task slice {sl}"); continue
        idset = set(ids)
        sub = [x for x in items if x["id"] in idset]
        ans_rate = sum(1 for x in sub if x["answer_accuracy"]) / len(sub) if sub else None
        checks[f"task|{model}|{ds}|{proto}|{sl}|n"] = len(sub) == int(tr["n"])
        checks[f"task|{model}|{ds}|{proto}|{sl}|answer"] = same(ans_rate, tr.get("answer_accuracy"))
        if len(sub) != int(tr["n"]) or not same(ans_rate, tr.get("answer_accuracy")):
            errors.append(f"task breakdown mismatch {model} {ds} {proto} {sl}: n {len(sub)} vs {tr['n']} acc {ans_rate} vs {tr.get('answer_accuracy')}")
    # paired comparison recount for answer_accuracy P2 overall all datasets
    pair_rows = list(csv.DictReader(open(OUT / "paired_comparison.csv")))
    for pr in pair_rows:
        if pr["metric"] != "answer_accuracy": continue
        old, new = pr["model_old"], pr["model_new"]; ds, proto = pr["dataset"], pr["protocol"]; scope = pr["scope"]
        if scope == "overall":
            ids = [r["id"] for r in recs_by[ds]]
        elif ds == "dev300":
            if scope.startswith("rule:"):
                key = scope.split(":", 1)[1]
                if key == "other_tasks_and_uncertain":
                    allowed = {"comparison", "counting", "extremum", "other_or_uncertain"}
                    ids = [r["id"] for r in recs_by[ds] if preps[r["id"]]["task_type_prelabel"] in allowed]
                else:
                    ids = [r["id"] for r in recs_by[ds] if preps[r["id"]]["task_type_prelabel"] == key]
            elif scope.startswith("ai_binary:"):
                sub = scope.split(":", 1)[1]
                if sub == "all_198": ids = [i for i in ai_rows]
                else: ids = [i for i, r in ai_rows.items() if r["ai_binary_candidate"] == sub]
            else: continue
        else: continue
        oi = {x["id"]: x for x in recomp[(old, ds, proto)][0]}
        ni = {x["id"]: x for x in recomp[(new, ds, proto)][0]}
        corr = sum(1 for i in ids if (not oi[i]["answer_accuracy"]) and ni[i]["answer_accuracy"])
        deg = sum(1 for i in ids if oi[i]["answer_accuracy"] and (not ni[i]["answer_accuracy"]))
        bothc = sum(1 for i in ids if oi[i]["answer_accuracy"] and ni[i]["answer_accuracy"])
        bothw = sum(1 for i in ids if (not oi[i]["answer_accuracy"]) and (not ni[i]["answer_accuracy"]))
        checks[f"paired|{pr['comparison']}|{ds}|{proto}|{scope}|corrected"] = corr == int(pr["corrected"])
        checks[f"paired|{pr['comparison']}|{ds}|{proto}|{scope}|degraded"] = deg == int(pr["degraded"])
        checks[f"paired|{pr['comparison']}|{ds}|{proto}|{scope}|both_correct"] = bothc == int(pr["both_correct"])
        checks[f"paired|{pr['comparison']}|{ds}|{proto}|{scope}|both_wrong"] = bothw == int(pr["both_wrong"])
        if not (corr == int(pr["corrected"]) and deg == int(pr["degraded"]) and bothc == int(pr["both_correct"]) and bothw == int(pr["both_wrong"])):
            errors.append(f"paired recount mismatch {pr['comparison']} {ds} {proto} {scope}")
    # only allowed datasets appear
    forbidden = [k for k in manifest.get("datasets", {}) if any(x in k for x in ["test", "holdout", "official", "clean"])]
    checks["no_forbidden_dataset_in_manifest"] = not forbidden
    if forbidden: errors.append(f"forbidden datasets: {forbidden}")
    checks["total_rows_6750"] = row_count == 6750
    if row_count != 6750: errors.append(f"total rows {row_count} != 6750")
    checks["all_metrics_rows_27"] = len(metrics) == 27
    checks["all_prediction_files_27"] = all((OUT / "predictions" / m / f"{d}_{p}.jsonl").exists() for m in MODELS for d in DATASETS for p in PROTOCOLS)
    result = {"schema": "v6_e10_stage1_independent_recheck_v1", "all_pass": (not errors and all(checks.values())),
              "n_checks": len(checks), "failed_checks": [k for k, v in checks.items() if not v],
              "errors": errors, "total_prediction_rows": row_count, "metrics_rows": len(metrics),
              "task_breakdown_rows": len(task_rows), "paired_rows": len(pair_rows),
              "checks": checks}
    (OUT / "independent_recheck.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"all_pass": result["all_pass"], "n_checks": result["n_checks"], "failed_checks": result["failed_checks"][:20], "errors": errors[:20], "total_rows": row_count}, ensure_ascii=False, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
