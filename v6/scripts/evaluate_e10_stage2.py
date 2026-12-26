#!/usr/bin/env python3
"""E10 Stage-2 diagnostics D1-D5: prompt sensitivity, option order, process fidelity/coverage."""
import csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi"); V6 = ROOT / "v6"
OUT = V6 / "reports/e10_stage2_diagnostics"
S1 = V6 / "reports/e10_stage1_eval"
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(V6 / "scripts")); sys.path.insert(0, str(ROOT / "v5/d6"))
import evaluate_e10 as ev
import evaluate_e10_stage1 as s1
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, parse_bare_answer, norm_expr

MODELS = ["E9", "E10_A", "E10_B"]
DATASETS = ["dev300", "h_full", "h_lookup"]
PROMPTS = ["D1_reparse", "D2_training_prompt", "P2", "P3", "D3", "D4"]
MODEL_INFO = {
    "E9": {"model_name": "E9-432", "adapter": "v5/runs/full_e9_s42/checkpoint-432"},
    "E10_A": {"model_name": "E10-A-432", "adapter": "v6/runs/full_e10_a_s42/checkpoint-432"},
    "E10_B": {"model_name": "E10-B-432", "adapter": "v6/runs/full_e10_b_s42/checkpoint-432"},
}
JOB_PREFIX = {"E9": "e9", "E10_A": "e10a", "E10_B": "e10b"}
PROMPT_LABEL = {"D1_reparse": "Direct", "D2_training_prompt": "Direct(D2)", "P2": "P2", "P3": "P3", "D3": "D3_concise", "D4": "D4_concise_swapped"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def load_jsonl(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(p, rows):
    if not rows:
        Path(p).write_text(""); return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def ratio(num, den): return {"numerator": int(num), "denominator": int(den), "rate": (num / den if den else None)}
def mean(vals):
    vals = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(vals) / len(vals) if vals else None


def recs_for(ds):
    rows = s1.truth_records(ds)
    if ds == "dev300":
        # attach human/augmented source already present in dev records
        pass
    return rows


def direct_reparse_item(rec, pred):
    raw = pred.get("raw_output") or ""; err = pred.get("error")
    m = evaluate(raw, rec, prompt="P0")
    ans_ok = bool(m["content_answer_accuracy"]); unit_ok = bool(m["unit_aware_accuracy"])
    plan = ev.parse_plan_state(raw); expr = ev.parse_expression_state(raw)
    answer_tag = get_tag(raw, "answer")
    answer_tag_present = bool(answer_tag is not None and str(answer_tag).strip())
    ev_tag = get_tag(raw, "evidence")
    evidence_present = ev_tag is not None
    evidence_parse_valid = False; f1 = None; ev_correct = None
    gold_ev = rec.get("evidence") or []
    if evidence_present:
        try:
            pe = parse_evidence(ev_tag, allow_empty=False)
            evidence_parse_valid = bool(pe)
        except Exception:
            pe = []; evidence_parse_valid = False
        if gold_ev:
            try:
                f1 = float(evidence_f1(pe, gold_ev)["f1"]) if evidence_parse_valid else 0.0
            except Exception:
                f1 = 0.0
            ev_correct = bool(f1 is not None and f1 >= 1 - 1e-9)
    elif gold_ev:
        # Missing Evidence on gold-process items is a process failure, not excluded from denominator.
        f1 = 0.0; ev_correct = False
    plan_valid = plan["state"] == "valid"
    plan_label = plan["label"] if plan_valid else None
    expr_valid = expr["state"] not in ("missing", "invalid")
    strict_p2 = ev.strict_format_check(raw, protocol="p2")[0]
    # expression exact if gold annotation exists
    expr_exact = None
    if "expression" in rec:
        expr_exact = bool(expr["tag_present"] and expr_valid and norm_expr(expr["expr_text"]) == norm_expr(rec.get("expression")))
    strict_p3 = ev.strict_format_check(raw, protocol="p3")[0]
    # direct parse failure definition (same as stage1 direct)
    if err or not str(raw).strip(): parse_fail = True
    else:
        parse_fail = not bool((answer_tag_present) or (parse_bare_answer(raw) is not None))
    item = {
        "id": rec["id"], "answer_accuracy": ans_ok, "unit_accuracy": unit_ok,
        "strict_format_valid": bool(strict_p2), "strict_p3_format_valid": bool(strict_p3),
        "parse_failure": bool(parse_fail), "expression_state": expr["state"],
        "expression_valid": bool(expr_valid), "expression_tag_present": bool(expr["tag_present"]),
        "expression_decision": expr["decision"] if expr["decision"] in ("lookup", "calculate") else None,
        "execution_mode": None, "execution_only_correct": None, "execution_plus_fallback_correct": None,
        "evidence_f1": f1, "evidence_correct": ev_correct, "evidence_present": evidence_present,
        "evidence_parse_valid": evidence_parse_valid, "answer_tag_present": answer_tag_present,
        "expression_exact_correct": expr_exact,
        "unnecessary_arithmetic": bool(expr["state"] == "valid_arithmetic"),
        "empty_expression": bool(expr["state"] == "valid_empty"),
        "plan_present": bool(plan["tag_present"]), "plan_valid": bool(plan_valid), "plan_label": plan_label,
        "plan_expression_consistent": bool(expr_valid and expr["decision"] in ("lookup", "calculate") and plan_label == expr["decision"]) if plan_valid else None,
        "output_tokens": pred.get("output_tokens"), "latency_ms": pred.get("latency_ms"), "error": err,
        "truncated": bool(pred.get("truncated")) if pred.get("truncated") is not None else None,
    }
    item["process_complete"] = bool(plan_valid and evidence_parse_valid and expr_valid and answer_tag_present)
    return item


def structured_reparse_item(rec, pred, protocol):
    # use frozen stage1 scorer logic, with explicit strict protocol p2/p3
    b = s1.score_item(rec, pred, "p2" if protocol == "P2" else "p3")
    raw = pred.get("raw_output") or ""
    plan = ev.parse_plan_state(raw); expr = ev.parse_expression_state(raw)
    ev_tag = get_tag(raw, "evidence")
    answer_tag = get_tag(raw, "answer")
    try:
        ep = parse_evidence(ev_tag, allow_empty=False) if ev_tag is not None else []
        ev_parse_valid = bool(ep)
    except Exception:
        ev_parse_valid = False
    item = {k: b.get(k) for k in [
        "answer_accuracy", "unit_accuracy", "strict_format_valid", "parse_failure", "expression_state",
        "expression_valid", "expression_decision", "execution_mode", "execution_only_correct",
        "execution_plus_fallback_correct", "evidence_f1", "evidence_correct", "expression_exact_correct",
        "unnecessary_arithmetic", "empty_expression", "plan_present", "plan_valid", "plan_label",
        "plan_expression_consistent", "truncated", "error"]}
    item.update({
        "evidence_present": ev_tag is not None, "evidence_parse_valid": ev_parse_valid,
        "expression_tag_present": bool(expr["tag_present"]),
        "answer_tag_present": bool(answer_tag is not None and str(answer_tag).strip()),
        "output_tokens": pred.get("output_tokens"), "latency_ms": pred.get("latency_ms"),
    })
    item["process_complete"] = bool(item["plan_valid"] and item["evidence_parse_valid"] and item["expression_valid"] and item["answer_tag_present"])
    return item


def add_fidelity(item, truth):
    """process_fidelity on gold-process datasets; conditional exact process match."""
    if item.get("evidence_f1") is None or truth not in ("lookup", "calculate"):
        item["process_fidelity"] = None
    elif truth == "lookup":
        item["process_fidelity"] = bool(item["answer_accuracy"] and item.get("evidence_correct") is True and item.get("empty_expression") is True and item.get("strict_format_valid") is True)
    else:
        item["process_fidelity"] = bool(item["answer_accuracy"] and item.get("evidence_correct") is True and item.get("expression_exact_correct") is True and item.get("strict_format_valid") is True)
    return item


def summarize(items, truth_by_id, protocol, dataset):
    n = len(items)
    def r(field_or_pred, den=None):
        if callable(field_or_pred):
            num = sum(1 for x in items if field_or_pred(x))
        else:
            num = sum(1 for x in items if x.get(field_or_pred) is True)
        return ratio(num, n if den is None else den)
    m = {"n": n, "answer_accuracy": r("answer_accuracy"), "unit_accuracy": r("unit_accuracy"),
         "strict_format_rate": r("strict_format_valid") if protocol not in ("D1_reparse", "D2_training_prompt") else ratio(sum(1 for x in items if x.get("strict_format_valid") is True), n),
         "parse_failure_rate": r("parse_failure"), "expression_valid_rate": r("expression_valid"),
         "avg_output_tokens": mean([x.get("output_tokens") for x in items]), "avg_latency_ms": mean([x.get("latency_ms") for x in items])}
    if protocol in ("D1_reparse", "D2_training_prompt"):
        m["execution_accuracy"] = None; m["execution_plus_fallback_accuracy"] = None
    else:
        m["execution_accuracy"] = r("execution_only_correct"); m["execution_plus_fallback_accuracy"] = r("execution_plus_fallback_correct")
    ev_rows = [x for x in items if x.get("evidence_f1") is not None]
    m["evidence_f1"] = {"mean": mean([x["evidence_f1"] for x in ev_rows]), "n": len(ev_rows)} if ev_rows else None
    expr_rows = [x for x in items if x.get("expression_exact_correct") is not None]
    m["expression_accuracy"] = ratio(sum(1 for x in expr_rows if x["expression_exact_correct"]), len(expr_rows)) if expr_rows else None
    lookup = [x for x in items if truth_by_id.get(x["id"]) == "lookup"]
    m["unnecessary_arithmetic_rate"] = ratio(sum(1 for x in lookup if x.get("unnecessary_arithmetic") is True), len(lookup)) if lookup else None
    m["empty_expression_rate"] = ratio(sum(1 for x in lookup if x.get("empty_expression") is True), len(lookup)) if lookup else None
    vp = [x for x in items if x.get("plan_valid") is True]
    m["explicit_plan_coverage"] = ratio(len(vp), n)
    pc = sum(1 for x in items if x.get("plan_valid") is True and truth_by_id.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth_by_id.get(x["id"]))
    m["explicit_plan_accuracy"] = ratio(pc, n)
    inf = sum(1 for x in items if x.get("expression_decision") in ("lookup", "calculate") and truth_by_id.get(x["id"]) in ("lookup", "calculate") and x.get("expression_decision") == truth_by_id.get(x["id"]))
    m["inferred_task_accuracy"] = ratio(inf, n)
    m["plan_expression_consistency"] = ratio(sum(1 for x in vp if x.get("plan_expression_consistent") is True), len(vp)) if vp else None
    pf = [x for x in items if x.get("process_fidelity") is not None]
    m["process_fidelity_rate"] = ratio(sum(1 for x in pf if x["process_fidelity"] is True), len(pf)) if pf else None
    ec = [x for x in items if x.get("evidence_correct") is True]
    m["evidence_correct_answer_wrong_rate"] = ratio(sum(1 for x in ec if not x["answer_accuracy"]), len(ec)) if ec else None
    pce = [x for x in items if x.get("plan_valid") is True and truth_by_id.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth_by_id.get(x["id"]) and x.get("evidence_correct") is not None]
    m["plan_correct_evidence_wrong_rate"] = ratio(sum(1 for x in pce if x.get("evidence_correct") is False), len(pce)) if pce else None
    m["_counts"] = {
        "plan_valid_lookup": sum(1 for x in items if x.get("plan_valid") and x.get("plan_label") == "lookup"),
        "plan_valid_calculate": sum(1 for x in items if x.get("plan_valid") and x.get("plan_label") == "calculate"),
        "plan_present": sum(1 for x in items if x.get("plan_present") is True),
        "plan_invalid": sum(1 for x in items if x.get("plan_present") is True and x.get("plan_valid") is False),
        "plan_missing": sum(1 for x in items if x.get("plan_present") is False),
        "plan_correct": pc, "inferred_correct": inf,
        "evidence_correct": len(ec), "evidence_correct_answer_wrong": sum(1 for x in ec if not x["answer_accuracy"]),
        "plan_correct_gold_evidence": len(pce), "plan_correct_evidence_wrong": sum(1 for x in pce if x.get("evidence_correct") is False),
        "process_fidelity_n": len(pf), "process_fidelity_correct": sum(1 for x in pf if x["process_fidelity"] is True),
        "evidence_present": sum(1 for x in items if x.get("evidence_present") is True),
        "evidence_parse_valid": sum(1 for x in items if x.get("evidence_parse_valid") is True),
        "expression_present": sum(1 for x in items if x.get("expression_tag_present") is True),
        "process_complete_count": sum(1 for x in items if x.get("process_complete") is True),
    }
    return m


def flatten(model, dataset, prompt, m):
    def val(x):
        if x is None: return None
        if isinstance(x, dict) and "rate" in x: return x["rate"]
        if isinstance(x, dict) and "mean" in x: return x["mean"]
        return x
    return {"model": model, "dataset": dataset, "prompt": prompt, "n": m["n"],
            "answer_accuracy": val(m["answer_accuracy"]), "strict_format_rate": val(m["strict_format_rate"]),
            "parse_failure_rate": val(m["parse_failure_rate"]), "expression_valid_rate": val(m["expression_valid_rate"]),
            "execution_accuracy": val(m["execution_accuracy"]), "execution_plus_fallback_accuracy": val(m["execution_plus_fallback_accuracy"]),
            "evidence_f1": val(m["evidence_f1"]), "unit_accuracy": val(m["unit_accuracy"]),
            "expression_accuracy": val(m["expression_accuracy"]),
            "unnecessary_arithmetic_rate": val(m["unnecessary_arithmetic_rate"]),
            "empty_expression_rate": val(m["empty_expression_rate"]),
            "explicit_plan_coverage": val(m["explicit_plan_coverage"]),
            "explicit_plan_accuracy": val(m["explicit_plan_accuracy"]),
            "inferred_task_accuracy": val(m["inferred_task_accuracy"]),
            "plan_expression_consistency": val(m["plan_expression_consistency"]),
            "process_fidelity_rate": val(m["process_fidelity_rate"]),
            "evidence_correct_answer_wrong_rate": val(m["evidence_correct_answer_wrong_rate"]),
            "plan_correct_evidence_wrong_rate": val(m["plan_correct_evidence_wrong_rate"]),
            "avg_output_tokens": m["avg_output_tokens"], "avg_latency_ms": m["avg_latency_ms"]}


def load_stage2_predictions(model, prompt, ds, recs, prep):
    """Return raw prediction rows for protocol/dataset. D3/D4 split combined job outputs."""
    if prompt in ("D1_reparse", "D2_training_prompt", "P2", "P3"):
        mp = {"D1_reparse": "direct", "D2_training_prompt": "direct", "P2": "p2", "P3": "p3"}[prompt]
        path = S1 / "predictions" / model / f"{ds}_{mp}.jsonl"
        rows = load_jsonl(path)
        return rows, {"source": str(path.relative_to(ROOT)), "source_sha256": sha(path), "reused_stage1": True}
    job = f"{JOB_PREFIX[model]}_{prompt}"
    path = V6 / "runs/e10_stage2_eval" / job / "predictions.jsonl"
    if not path.exists(): raise FileNotFoundError(path)
    allp = load_jsonl(path)
    ids = {r["id"] for r in recs}
    rows = [p for p in allp if p["id"] in ids]
    return rows, {"source": str(path.relative_to(ROOT)), "source_sha256": sha(path), "reused_stage1": False,
                  "job": job, "run_config": str((path.parent / "run_config.json").relative_to(ROOT))}


def plan_distribution(items):
    c = Counter()
    for x in items:
        if x.get("plan_valid") is True: c[f"valid_{x.get('plan_label')}"] += 1
        elif x.get("plan_present") is True: c["invalid"] += 1
        else: c["missing"] += 1
    return c


def main():
    prep = json.loads((OUT / "manifest_prep.json").read_text())
    recs_by = {ds: recs_for(ds) for ds in DATASETS}
    rec_map = {ds: {r["id"]: r for r in recs_by[ds]} for ds in DATASETS}
    ai_truth = {r["id"]: {"lookup": "lookup", "calculate": "calculate"}[r["ai_binary_candidate"]] for r in load_jsonl(V6 / "manifests/dev300_ai_binary_slice.jsonl")}
    items_by = {}; raw_sources = {}
    for model in MODELS:
        for ds in DATASETS:
            recs = recs_by[ds]; truth = {r["id"]: r["_task_label"] for r in recs}
            for prompt in PROMPTS:
                raw_preds, src = load_stage2_predictions(model, prompt, ds, recs, prep)
                ids = [p.get("id") for p in raw_preds]
                if len(ids) != len(set(ids)) or set(ids) != set(rec_map[ds]):
                    raise ValueError(f"ID mismatch {model} {ds} {prompt}: n={len(ids)}")
                byid = {p["id"]: p for p in raw_preds}
                items = []
                for rec in recs:
                    pred = byid[rec["id"]]
                    if prompt in ("D1_reparse", "D2_training_prompt"):
                        it = direct_reparse_item(rec, pred)
                    else:
                        it = structured_reparse_item(rec, pred, prompt)
                    it.update({"id": rec["id"], "model": model, "model_name": MODEL_INFO[model]["model_name"],
                               "dataset": ds, "prompt": prompt, "question": rec["question"], "gold": rec["answer"],
                               "task_label": rec.get("_task_label"), "task_prelabel": rec.get("_task_prelabel"),
                               "source": rec.get("source"), "chart_type": rec.get("chart_type")})
                    add_fidelity(it, rec.get("_task_label"))
                    items.append(it)
                items_by[(model, ds, prompt)] = items
                raw_sources[f"{model}|{ds}|{prompt}"] = {**src, "n": len(items), "errors": sum(1 for x in items if x.get("error")),
                                                         "plan_counts": dict(plan_distribution(items))}
                if prompt in ("D3", "D4", "D1_reparse"):
                    pp = OUT / "predictions" / prompt / model / f"{ds}.jsonl"
                    write_jsonl(pp, items)
                    raw_sources[f"{model}|{ds}|{prompt}"]["enriched_path"] = str(pp.relative_to(ROOT))
                    raw_sources[f"{model}|{ds}|{prompt}"]["enriched_sha256"] = sha(pp)
                print("scored", model, ds, prompt, len(items), "plan", dict(plan_distribution(items)), flush=True)
    # metrics.csv
    metrics_rows = []; metrics_by = {}; plan_rows = []; fidelity_rows = []
    for model in MODELS:
        for ds in DATASETS:
            truth = {r["id"]: r["_task_label"] for r in recs_by[ds]}
            for prompt in PROMPTS:
                items = items_by[(model, ds, prompt)]
                m = summarize(items, truth, prompt, ds)
                metrics_by[(model, ds, prompt)] = m
                metrics_rows.append(flatten(model, ds, prompt, m))
                pc = plan_distribution(items)
                plan_rows.append({"model": model, "dataset": ds, "prompt": prompt, "n": len(items),
                                  "valid_lookup": pc.get("valid_lookup", 0), "valid_calculate": pc.get("valid_calculate", 0),
                                  "invalid": pc.get("invalid", 0), "missing": pc.get("missing", 0),
                                  "plan_present": sum(1 for x in items if x.get("plan_present") is True),
                                  "plan_valid": sum(1 for x in items if x.get("plan_valid") is True),
                                  "plan_correct": m["_counts"]["plan_correct"],
                                  "plan_coverage_rate": m["explicit_plan_coverage"]["rate"],
                                  "plan_accuracy_all_n": m["explicit_plan_accuracy"]["rate"]})
                if ds in ("h_full", "h_lookup"):
                    c = m["_counts"]; n = len(items)
                    fidelity_rows.append({"model": model, "dataset": ds, "prompt": prompt, "n": n,
                                          "answer_correct": c.get("answer_correct", sum(1 for x in items if x.get("answer_accuracy"))),
                                          "evidence_correct": c["evidence_correct"], "empty_expression_valid": sum(1 for x in items if x.get("empty_expression") is True),
                                          "expression_exact_correct": sum(1 for x in items if x.get("expression_exact_correct") is True),
                                          "strict_format_valid": sum(1 for x in items if x.get("strict_format_valid") is True),
                                          "process_fidelity_correct": c["process_fidelity_correct"], "process_fidelity_n": c["process_fidelity_n"],
                                          "process_fidelity_rate": m["process_fidelity_rate"]["rate"] if m["process_fidelity_rate"] else None})
    write_csv(OUT / "metrics.csv", metrics_rows)
    write_csv(OUT / "plan_distribution.csv", plan_rows)
    write_csv(OUT / "process_fidelity.csv", fidelity_rows)
    # D1/D2 direct reparse dedicated table
    d1_rows = []
    for model in MODELS:
        for ds in DATASETS:
            m = metrics_by[(model, ds, "D1_reparse")]; c = m["_counts"]; items = items_by[(model, ds, "D1_reparse")]
            d1_rows.append({"model": model, "dataset": ds, "n": len(items),
                            "plan_present": c["plan_present"], "plan_valid_lookup": c["plan_valid_lookup"],
                            "plan_valid_calculate": c["plan_valid_calculate"], "plan_invalid": c["plan_invalid"],
                            "plan_missing": c["plan_missing"], "plan_correct": c["plan_correct"],
                            "evidence_present": c["evidence_present"], "evidence_parse_valid": c["evidence_parse_valid"],
                            "evidence_correct": c["evidence_correct"],
                            "expression_present": c["expression_present"], "expression_valid": sum(1 for x in items if x.get("expression_valid") is True),
                            "expression_empty": sum(1 for x in items if x.get("empty_expression") is True),
                            "expression_arithmetic": sum(1 for x in items if x.get("unnecessary_arithmetic") is True),
                            "strict_format_valid_p2_optional_plan": sum(1 for x in items if x.get("strict_format_valid") is True),
                            "process_complete": c["process_complete_count"],
                            "process_fidelity": c["process_fidelity_correct"], "process_fidelity_n": c["process_fidelity_n"],
                            "answer_accuracy": m["answer_accuracy"]["rate"],
                            "evidence_f1": m["evidence_f1"]["mean"] if m["evidence_f1"] else None})
    write_csv(OUT / "d1_direct_reparse.csv", d1_rows)
    # D5 coverage: synthetic vs natural (human/augmented/rule)
    d5_rows = []
    for model in MODELS:
        for prompt in PROMPTS:
            groups = []
            for ds in ["h_full", "h_lookup"]:
                groups.append((f"synthetic_{ds}", items_by[(model, ds, prompt)]))
            dev_items = items_by[(model, "dev300", prompt)]
            groups.append(("natural_all", dev_items))
            groups.append(("natural_human", [x for x in dev_items if x.get("source") == "human"]))
            groups.append(("natural_augmented", [x for x in dev_items if x.get("source") == "augmented"]))
            groups.append(("natural_rule_lookup", [x for x in dev_items if x.get("task_prelabel") == "lookup"]))
            groups.append(("natural_rule_arithmetic", [x for x in dev_items if x.get("task_prelabel") == "arithmetic"]))
            for gname, items in groups:
                n = len(items)
                if not n: continue
                truth = {x["id"]: x.get("task_label") for x in items}
                # for natural rule lookup/arithmetic override truth to slice label
                if gname == "natural_rule_lookup": truth = {x["id"]: "lookup" for x in items}
                if gname == "natural_rule_arithmetic": truth = {x["id"]: "calculate" for x in items}
                pc = plan_distribution(items)
                d5_rows.append({
                    "model": model, "prompt": prompt, "group": gname, "n": n,
                    "plan_present_rate": sum(1 for x in items if x.get("plan_present") is True) / n,
                    "plan_valid_rate": sum(1 for x in items if x.get("plan_valid") is True) / n,
                    "plan_valid_lookup_rate": pc.get("valid_lookup", 0) / n,
                    "plan_valid_calculate_rate": pc.get("valid_calculate", 0) / n,
                    "evidence_present_rate": sum(1 for x in items if x.get("evidence_present") is True) / n,
                    "evidence_parse_valid_rate": sum(1 for x in items if x.get("evidence_parse_valid") is True) / n,
                    "expression_present_rate": sum(1 for x in items if x.get("expression_tag_present") is True) / n,
                    "expression_valid_rate": sum(1 for x in items if x.get("expression_valid") is True) / n,
                    "complete_process_coverage": sum(1 for x in items if x.get("process_complete") is True) / n,
                    "strict_format_rate": sum(1 for x in items if x.get("strict_format_valid") is True) / n,
                    "answer_accuracy": sum(1 for x in items if x.get("answer_accuracy") is True) / n,
                    "plan_accuracy_all_n": sum(1 for x in items if x.get("plan_valid") is True and truth.get(x["id"]) in ("lookup", "calculate") and x.get("plan_label") == truth.get(x["id"])) / n,
                    "process_fidelity_rate": (sum(1 for x in items if x.get("process_fidelity") is True) / sum(1 for x in items if x.get("process_fidelity") is not None)) if any(x.get("process_fidelity") is not None for x in items) else None,
                })
    write_csv(OUT / "d5_coverage.csv", d5_rows)
    # prompt comparison long format
    comp_rows = []
    pairs = [("D3", "P3", "D3_vs_P3"), ("D3", "P2", "D3_vs_P2"), ("D4", "D3", "D4_vs_D3"),
             ("D4", "P3", "D4_vs_P3"), ("D3", "D2_training_prompt", "D3_vs_D2"), ("D2_training_prompt", "D1_reparse", "D2_vs_D1")]
    cols = ["answer_accuracy", "strict_format_rate", "expression_valid_rate", "evidence_f1", "expression_accuracy",
            "unnecessary_arithmetic_rate", "empty_expression_rate", "explicit_plan_coverage", "explicit_plan_accuracy",
            "inferred_task_accuracy", "process_fidelity_rate", "avg_output_tokens", "avg_latency_ms"]
    for model in MODELS:
        for ds in DATASETS:
            for old, new, cname in pairs:
                mo = metrics_by[(model, ds, old)]; mn = metrics_by[(model, ds, new)]
                for col in cols:
                    vo = mo[col]["rate"] if isinstance(mo.get(col), dict) and "rate" in mo[col] else (mo[col]["mean"] if isinstance(mo.get(col), dict) and "mean" in mo[col] else mo.get(col))
                    vn = mn[col]["rate"] if isinstance(mn.get(col), dict) and "rate" in mn[col] else (mn[col]["mean"] if isinstance(mn.get(col), dict) and "mean" in mn[col] else mn.get(col))
                    comp_rows.append({"model": model, "dataset": ds, "comparison": cname, "metric": col,
                                      "old_prompt": old, "new_prompt": new, "value_old": vo, "value_new": vn,
                                      "diff_new_minus_old": (vn - vo) if (vo is not None and vn is not None) else None})
    write_csv(OUT / "prompt_comparison.csv", comp_rows)
    # manifest
    manifest = {
        "schema": "v6_e10_stage2_diagnostics_manifest_v1", "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "stage2_diagnostics_complete", "boundary": {"models": ["E9-432", "E10-A-432", "E10-B-432"], "step": 432,
            "datasets": DATASETS, "no_new_training": True, "no_extra_seeds": True, "no_e10_c": True,
            "forbidden_final_test_or_holdout_accessed": False, "original_stage1_results_preserved": True},
        "models": {m: {"model_name": MODEL_INFO[m]["model_name"], "base_model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"),
                       "adapter_path": MODEL_INFO[m]["adapter"], "adapter_sha256": sha(ROOT / MODEL_INFO[m]["adapter"] / "adapter_model.safetensors")} for m in MODELS},
        "prompts": prep["prompts"], "prompt_definitions": {
            "D1_reparse": "No new inference: parse Evidence/Plan/Expression tags from existing Stage-1 Direct raw outputs.",
            "D2_training_prompt": "Training-consistent native instruction; verified identical to Direct prompt for all E10-A/B training records and all 750 eval records after image-token handling; reuses Direct raw outputs.",
            "P2": "Original frozen P2 prompt from Stage 1 (optional Plan allowed).",
            "P3": "Original frozen P3 prompt from Stage 1 (explicit Plan required; all three models).",
            "D3": "Concise structured instruction asking for plan/evidence/expression/answer; exploratory diagnostic prompt.",
            "D4": "Same concise structured instruction with calculate listed before lookup; tests option-order bias."},
        "d2_training_instruction_check": prep["d2_training_instruction_check"],
        "inference_config": {"base_model": str(ROOT / "qwen/Qwen3-VL-2B-Instruct"), "dtype": "bfloat16", "attn_implementation": "sdpa",
                             "max_new_tokens": 512, "do_sample": False, "image_max_pixels": 16777216, "image_min_pixels": 65536,
                             "record_prompt": True, "evidence": "none", "no_image": False, "same_for_all_models": True},
        "raw_sources": raw_sources,
        "metric_definitions": {
            "answer_accuracy": "content_answer_accuracy via frozen chart_eval.evaluate (P0 Direct/D1/D2; P2/P3/D3/D4 structured)",
            "strict_format_rate": "strict_format_check; for D1/D2/Direct as diagnostic optional-Plan P2 strict; for P2 optional Plan; for P3/D3/D4 explicit Plan required",
            "process_fidelity_rate": "gold-process datasets only: lookup = answer correct AND Evidence exact AND valid empty Expression AND strict format; calculate = answer correct AND Evidence exact AND Expression exact AND strict format",
            "process_complete_coverage": "valid explicit Plan AND Evidence present+parseable AND Expression valid AND nonempty answer tag",
            "plan_distribution": "valid explicit plan labels lookup/calculate; invalid/missing separately",
            "d5_groups": "synthetic_hfull/synthetic_hlookup vs natural_all/human/augmented/rule lookup/rule arithmetic; dev300 human/augmented source is original data source field",
        },
        "outputs": {"metrics_csv": "v6/reports/e10_stage2_diagnostics/metrics.csv", "plan_distribution_csv": "v6/reports/e10_stage2_diagnostics/plan_distribution.csv",
                    "process_fidelity_csv": "v6/reports/e10_stage2_diagnostics/process_fidelity.csv", "d1_direct_reparse_csv": "v6/reports/e10_stage2_diagnostics/d1_direct_reparse.csv",
                    "d5_coverage_csv": "v6/reports/e10_stage2_diagnostics/d5_coverage.csv", "prompt_comparison_csv": "v6/reports/e10_stage2_diagnostics/prompt_comparison.csv",
                    "predictions_dir": "v6/reports/e10_stage2_diagnostics/predictions", "report": "v6/reports/e10_stage2_diagnostics/diagnostics_report.md"},
    }
    # summarize D1/D2/D3/D4 observations; report generated separately in finalize script
    (OUT / "diagnostics_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"combos": len(items_by), "metrics_rows": len(metrics_rows), "plan_rows": len(plan_rows),
                      "fidelity_rows": len(fidelity_rows), "d5_rows": len(d5_rows), "comparison_rows": len(comp_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
