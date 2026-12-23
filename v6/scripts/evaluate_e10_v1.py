#!/usr/bin/env python3
"""Frozen legacy scorer (v1) preserved for historical E10 baseline results; do not edit."""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
V6 = ROOT / "v6"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(V6 / "scripts"))
sys.path.insert(0, str(ROOT / "v5/d6"))
from chart_eval import (  # noqa: E402
    evaluate, get_tag, parse_evidence, parse_value, evidence_f1, infer_operation, norm_unit, norm_text,
)
from execution_policy import resolve_final_answer  # noqa: E402

ID_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
OP_RE = re.compile(r"[+\-*/]")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_dataset(dataset):
    if dataset == "h_lookup":
        rows = load_jsonl(V6 / "manifests/h_lookup.jsonl")
        for r in rows:
            r["_task_label"] = "lookup"
            r["_task_label_source"] = "H-lookup gold task_type"
            r["_confirmed"] = True
        return rows
    if dataset == "h_full":
        rows = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
        for r in rows:
            r["_task_label"] = "calculate"
            r["_task_label_source"] = "H-full synthetic arithmetic"
            r["_confirmed"] = True
        return rows
    if dataset == "dev300":
        rows = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
        lab = {r["id"]: r for r in load_jsonl(V6 / "manifests/dev300_task_types.jsonl")}
        for r in rows:
            l = lab[r["id"]]
            r["_task_prelabel"] = l["task_type_prelabel"]
            r["_task_label"] = {"lookup": "lookup", "arithmetic": "calculate", "comparison": "calculate"}.get(l["task_type_prelabel"])
            r["_task_label_source"] = "dev300 rule prelabel (unconfirmed; other/counting/extremum excluded from plan truth)"
            r["_confirmed"] = False
        return rows
    raise ValueError(dataset)


def struct_format_ok(raw):
    raw = raw or ""
    ev = get_tag(raw, "evidence"); ex = get_tag(raw, "expression"); ans = get_tag(raw, "answer")
    if ev is None or ex is None or ans is None or not str(ans).strip():
        return False
    try:
        parse_evidence(ev, allow_empty=True)
    except Exception:
        return False
    return True


def parse_plan(raw):
    tag = get_tag(raw or "", "plan")
    if tag is None:
        return None
    s = str(tag).strip().lower()
    return s if s in ("lookup", "calculate") else "invalid"


def expr_decision(raw):
    expr = get_tag(raw or "", "expression")
    if expr is None:
        return "lookup", "", False
    expr = str(expr).strip()
    return ("calculate" if OP_RE.search(expr) else "lookup"), expr, True


def evidence_exact_single(raw, gold_evidence):
    if len(gold_evidence) != 1:
        return None
    ev = get_tag(raw or "", "evidence")
    if ev is None:
        return False
    try:
        pred = parse_evidence(ev, allow_empty=False)
    except Exception:
        return False
    if len(pred) != 1:
        return False
    p, g = pred[0], gold_evidence[0]
    return bool(
        norm_text(p.get("category", "")) == norm_text(g.get("category", ""))
        and norm_text(p.get("series", "")) == norm_text(g.get("series", ""))
        and abs(float(p.get("value", 0)) - float(g.get("value", 0))) <= 1e-9 * max(1.0, abs(float(g.get("value", 0))))
        and norm_unit(p.get("unit", "")) == norm_unit(g.get("unit", ""))
    )


def eval_p2(dataset, pred_path, model_name):
    recs = load_dataset(dataset)
    rec_by = {r["id"]: r for r in recs}
    preds = load_jsonl(pred_path)
    ids = [p.get("id") for p in preds]
    if len(ids) != len(set(ids)) or set(ids) != set(rec_by):
        raise ValueError(f"prediction ID mismatch: {dataset} {pred_path}")
    counts = Counter()
    groups = defaultdict(lambda: Counter())
    op_conf = Counter(); op_gold = Counter()
    lookup_den = 0; calc_den = 0; plan_den = 0
    n = len(recs)
    pred_by = {p["id"]: p for p in preds}
    for rec in recs:
        raw = pred_by[rec["id"]].get("raw_output") or ""
        gold_ans = rec.get("answer", "")
        gold_ev = rec.get("evidence") or []
        task = rec["_task_label"]
        pred_plan = parse_plan(raw)
        expr_dec, expr, expr_tag = expr_decision(raw)
        explicit_plan = pred_plan in ("lookup", "calculate")
        decision = pred_plan if explicit_plan else expr_dec
        # Structured answer & execution+fallback scoring
        m = evaluate(raw, rec, prompt="P2")
        sa_ok = bool(m["content_answer_accuracy"])
        pol = resolve_final_answer(raw)
        ex_text = pol.get("answer", "") if pol.get("mode") != "no_answer" else ""
        ex_ok = bool(ex_text and evaluate(f"<answer>{ex_text}</answer>", rec, prompt="P0")["content_answer_accuracy"])
        fmt_ok = struct_format_ok(raw)
        plan_valid = explicit_plan
        plan_consistent = (pred_plan == expr_dec) if explicit_plan else None
        # evidence F1 on datasets with gold evidence
        f1 = None
        if gold_ev:
            ev = get_tag(raw or "", "evidence")
            try:
                pe = parse_evidence(ev, allow_empty=True) if ev is not None else []
                f1 = float(evidence_f1(pe, gold_ev)["f1"])
            except Exception:
                f1 = 0.0
        single_ev = evidence_exact_single(raw, gold_ev) if len(gold_ev) == 1 else None
        has_op = bool(OP_RE.search(expr))
        empty_expr_ok = bool(expr_tag and expr == "")
        # metrics
        counts["n"] += 1
        counts["format_valid"] += int(fmt_ok)
        counts["structured_answer_correct"] += int(sa_ok)
        counts["execution_plus_fallback_correct"] += int(ex_ok)
        counts["explicit_plan_present"] += int(explicit_plan)
        counts["plan_consistent"] += int(expr_dec == decision)
        counts["plan_exp_consistent_explicit_den"] += int(explicit_plan)
        counts["plan_exp_consistent_explicit_num"] += int(explicit_plan and plan_consistent)
        if f1 is not None:
            counts["f1_sum"] += f1; counts["f1_n"] += 1
        if single_ev is not None:
            counts["single_ev_num"] += int(single_ev); counts["single_ev_n"] += 1
        if task in ("lookup", "calculate"):
            plan_den += 1
            counts["plan_true_correct"] += int(decision == task)
            counts["plan_explicit_correct"] += int(explicit_plan and pred_plan == task)
            counts["plan_correct_exec_error"] += int(decision == task and not ex_ok)
            counts["plan_wrong_answer_correct"] += int(decision != task and sa_ok)
            counts["plan_wrong_exec_correct"] += int(decision != task and ex_ok)
        if task == "lookup":
            lookup_den += 1
            counts["lookup_n"] += 1
            counts["lookup_unnecessary_operator"] += int(has_op)
            counts["empty_expr_valid"] += int(empty_expr_ok)
            counts["lookup_sa_correct"] += int(sa_ok)
        if task == "calculate":
            calc_den += 1
            counts["calc_n"] += 1
            gold_op = rec.get("operation")
            pred_op = None
            if expr:
                try: pred_op = infer_operation(expr)
                except Exception: pred_op = "invalid"
            counts["arithmetic_op_den"] += int(gold_op in ("sum", "difference", "average", "ratio"))
            counts["arithmetic_op_num"] += int(gold_op in ("sum", "difference", "average", "ratio") and pred_op == gold_op)
            if gold_op in ("sum", "difference", "average", "ratio"):
                op_gold[gold_op] += 1
                op_conf[(gold_op, pred_op or "none")] += 1
        # per-task-label grouping
        if task:
            groups[task]["n"] += 1
            groups[task]["sa_correct"] += int(sa_ok)
            groups[task]["ex_correct"] += int(ex_ok)
            groups[task]["plan_correct"] += int(decision == task)
            groups[task]["unnecessary_op"] += int(task == "lookup" and has_op)
    def ratio(num, den):
        return {"numerator": int(num), "denominator": int(den), "rate": (num / den if den else None)}
    out = {
        "schema": "v6_e10_eval_v1",
        "dataset": dataset, "protocol": "p2", "model_name": model_name, "predictions": str(pred_path),
        "n": n, "task_labels_confirmed": all(r.get("_confirmed") for r in recs),
        "task_label_source": recs[0].get("_task_label_source") if recs else None,
        "metrics": {
            "structured_answer_accuracy": ratio(counts["structured_answer_correct"], n),
            "execution_plus_fallback_accuracy": ratio(counts["execution_plus_fallback_correct"], n),
            "format_validity": ratio(counts["format_valid"], n),
            "evidence_f1": {"mean": (counts["f1_sum"] / counts["f1_n"]) if counts["f1_n"] else None, "n": counts["f1_n"]},
            "plan_accuracy": ratio(counts["plan_true_correct"], plan_den),
            "plan_accuracy_explicit_den": ratio(counts["plan_explicit_correct"], counts["explicit_plan_present"]),
            "plan_expression_consistency": ratio(counts["plan_exp_consistent_explicit_num"], counts["plan_exp_consistent_explicit_den"]),
            "plan_correct_but_execution_error": ratio(counts["plan_correct_exec_error"], plan_den),
            "plan_wrong_but_structured_answer_correct": ratio(counts["plan_wrong_answer_correct"], plan_den),
            "plan_wrong_but_execution_correct": ratio(counts["plan_wrong_exec_correct"], plan_den),
            "lookup_unnecessary_computation_rate": ratio(counts["lookup_unnecessary_operator"], lookup_den),
            "arithmetic_operation_recall": ratio(counts["arithmetic_op_num"], counts["arithmetic_op_den"]),
            "single_evidence_accuracy": ratio(counts["single_ev_num"], counts["single_ev_n"]) if counts["single_ev_n"] else None,
            "empty_expression_validity": ratio(counts["empty_expr_valid"], lookup_den),
            "explicit_plan_present_rate": ratio(counts["explicit_plan_present"], n),
        },
        "counts": dict(counts),
        "by_task": {k: dict(v) for k, v in sorted(groups.items())},
        "operation_confusion": {f"{g}->{p}": c for (g, p), c in sorted(op_conf.items())},
        "operation_gold_counts": dict(op_gold),
    }
    return out


def eval_direct(dataset, pred_path, model_name):
    recs = load_dataset(dataset); by = {r["id"]: r for r in recs}
    preds = load_jsonl(pred_path)
    ids = [p.get("id") for p in preds]
    if len(ids) != len(set(ids)) or set(ids) != set(by):
        raise ValueError(f"prediction ID mismatch: {dataset} {pred_path}")
    pred_by = {p["id"]: p for p in preds}
    ok = 0; by_source = defaultdict(lambda: [0, 0])
    for rid, rec in by.items():
        raw = pred_by[rid].get("raw_output") or ""
        m = evaluate(raw, rec, prompt="P0")
        hit = bool(m["content_answer_accuracy"])
        ok += int(hit)
        s = rec.get("source", "unknown"); by_source[s][1] += 1; by_source[s][0] += int(hit)
    return {"schema": "v6_e10_eval_v1", "dataset": dataset, "protocol": "direct", "model_name": model_name,
            "predictions": str(pred_path), "n": len(recs),
            "metrics": {"structured_answer_accuracy": {"numerator": ok, "denominator": len(recs), "rate": ok / len(recs) if recs else None}},
            "by_source": {k: {"numerator": v[0], "denominator": v[1], "rate": v[0] / v[1] if v[1] else None} for k, v in by_source.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dev300", "h_lookup", "h_full"])
    ap.add_argument("--protocol", required=True, choices=["direct", "p2"])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--model-name", default="model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.protocol == "p2":
        res = eval_p2(args.dataset, args.predictions, args.model_name)
    else:
        res = eval_direct(args.dataset, args.predictions, args.model_name)
    res["generated_at"] = datetime.now().isoformat(timespec="seconds")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
