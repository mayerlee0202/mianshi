#!/usr/bin/env python3
"""Evaluate E10 baseline/E10 model predictions with corrected plan/expression diagnostics (schema v2)."""
import argparse
import ast
import hashlib
import json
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
    evaluate, get_tag, parse_evidence, evidence_f1, infer_operation, norm_unit, norm_text, parse_expression,
)
from execution_policy import resolve_final_answer  # noqa: E402

SCHEMA = "v6_e10_eval_v2"
LEGACY_SCHEMA = "v6_e10_eval_v1"
P2_TEMPLATE_PATH = ROOT / "v4/prompts/v3/P2.txt"
P3_TEMPLATE_PATH = V6 / "prompts/P3.txt"
EXPRESSION_STATES = ["valid_empty", "valid_arithmetic", "valid_single_variable", "valid_other", "missing", "invalid"]
PLAN_STATES = ["missing", "valid", "invalid"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_dataset(dataset):
    if dataset == "h_lookup":
        rows = load_jsonl(V6 / "manifests/h_lookup.jsonl")
        for r in rows:
            r["_task_label"] = "lookup"
            r["_task_prelabel"] = "lookup"
            r["_task_label_source"] = "H-lookup gold task_type"
            r["_confirmed"] = True
        return rows
    if dataset == "h_full":
        rows = load_jsonl(ROOT / "v4/data/h_full_300.jsonl")
        for r in rows:
            r["_task_label"] = "calculate"
            r["_task_prelabel"] = "calculate"
            r["_task_label_source"] = "H-full synthetic arithmetic"
            r["_confirmed"] = True
        return rows
    if dataset == "dev300":
        rows = load_jsonl(ROOT / "data/processed/dev_300/dev_300.jsonl")
        lab = {r["id"]: r for r in load_jsonl(V6 / "manifests/dev300_task_types.jsonl")}
        for r in rows:
            l = lab[r["id"]]
            r["_task_prelabel"] = l["task_type_prelabel"]
            # Primary binary Plan truth uses only explicit lookup and arithmetic;
            # comparison/counting/extremum/other_or_uncertain are reported separately.
            r["_task_label"] = {"lookup": "lookup", "arithmetic": "calculate"}.get(l["task_type_prelabel"])
            r["_task_label_source"] = (
                "dev300 rule prelabel (unconfirmed); primary Plan metrics use lookup/arithmetic only; "
                "comparison/counting/extremum/other_or_uncertain reported separately"
            )
            r["_confirmed"] = False
        return rows
    if dataset == "dev300_ai_binary":
        rows = load_jsonl(V6 / "manifests/dev300_ai_binary_slice.jsonl")
        for r in rows:
            r["_task_prelabel"] = r.get("ai_binary_candidate", "")
            r["_task_label"] = {"lookup": "lookup", "calculate": "calculate"}.get(r.get("ai_binary_candidate"))
            r["_task_label_source"] = "AI-reviewed exploratory binary slice from dev300_ai.csv; human_confirmed=false; original rule labels preserved separately"
            r["_confirmed"] = False
        return rows
    raise ValueError(dataset)


def _has_open_tag(raw, name):
    return re.search(rf"<{name}(?:\s[^>]*)?>", raw or "", flags=re.I) is not None


def parse_plan_state(raw):
    raw = raw or ""
    open_tag = _has_open_tag(raw, "plan")
    content = get_tag(raw, "plan")
    if not open_tag:
        return {"tag_present": False, "state": "missing", "label": None, "content": None, "malformed": False}
    if content is None:
        return {"tag_present": True, "state": "invalid", "label": None, "content": None, "malformed": True}
    label = str(content).strip().lower()
    if label in ("lookup", "calculate"):
        return {"tag_present": True, "state": "valid", "label": label, "content": content, "malformed": False}
    return {"tag_present": True, "state": "invalid", "label": None, "content": content, "malformed": False}


def parse_plan(raw):
    """Legacy helper: valid label, 'invalid' for a present malformed/label tag, None if absent."""
    info = parse_plan_state(raw)
    if info["state"] == "valid":
        return info["label"]
    if info["state"] == "invalid":
        return "invalid"
    return None


def _declared_evidence_vars(raw):
    """Variables declared by Evidence, without requiring evidence values to parse numerically."""
    ev = get_tag(raw or "", "evidence")
    if ev is None:
        return set()
    try:
        return {e["var"] for e in parse_evidence(ev, allow_empty=True)}
    except Exception:
        pass
    vars_ = set()
    for part in re.split(r";", ev):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            return set()
        var = part.split("=", 1)[0].strip().lower()
        if var:
            vars_.add(var)
    return vars_


def parse_expression_state(raw):
    """Classify Expression tag: valid_empty -> lookup; valid_arithmetic -> calculate;
    missing/invalid -> invalid; valid single variable/other recorded separately."""
    raw = raw or ""
    open_tag = _has_open_tag(raw, "expression")
    content = get_tag(raw, "expression")
    info = {"state": "missing", "decision": "invalid", "expr_text": "", "tag_present": False, "syntax_valid": False}
    if not open_tag:
        return info
    info["tag_present"] = True
    if content is None:
        info["state"] = "invalid"
        return info
    text = str(content).strip()
    info["expr_text"] = text
    if text == "":
        info["state"] = "valid_empty"
        info["decision"] = "lookup"
        info["syntax_valid"] = True
        return info
    allowed = _declared_evidence_vars(raw)
    try:
        tree = parse_expression(text, allowed_vars=allowed)
    except Exception:
        info["state"] = "invalid"
        return info
    info["syntax_valid"] = True
    body = tree.body
    if isinstance(body, ast.Name):
        info["state"] = "valid_single_variable"
        info["decision"] = "invalid"  # legal expression, but not a lookup/calculate decision
    elif isinstance(body, (ast.BinOp, ast.UnaryOp, ast.Call)):
        info["state"] = "valid_arithmetic"
        info["decision"] = "calculate"
    else:
        info["state"] = "valid_other"
        info["decision"] = "invalid"
    return info


def expr_decision(raw):
    """Legacy helper returning (decision, expression text, expression tag present)."""
    info = parse_expression_state(raw)
    return info["decision"], info["expr_text"], info["tag_present"]


def struct_format_ok(raw, protocol="p2"):
    raw = raw or ""
    ev = get_tag(raw, "evidence")
    ans = get_tag(raw, "answer")
    if ev is None or ans is None or not str(ans).strip():
        return False
    try:
        parse_evidence(ev, allow_empty=True)
    except Exception:
        return False
    expr = parse_expression_state(raw)
    if expr["state"] in ("missing", "invalid"):
        return False
    if protocol == "p3":
        if parse_plan_state(raw)["state"] != "valid":
            return False
    return True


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


def _ratio(num, den):
    return {"numerator": int(num), "denominator": int(den), "rate": (num / den if den else None)}


def _expression_variable_names(raw):
    expr = get_tag(raw or "", "expression")
    if expr is None or not str(expr).strip():
        return set()
    try:
        tree = parse_expression(str(expr), allowed_vars=None)
    except Exception:
        return set()
    function_names = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in function_names}


def strict_format_check(raw, protocol="p2"):
    """Strict structural validity:
    - required tags unique and in protocol order (P2: evidence,expression,answer; P3: plan,evidence,expression,answer)
    - no non-whitespace text outside tags; no unknown/duplicate/malformed tags
    - Evidence non-empty and parseable
    - Expression legal; arithmetic expressions must reference >=1 evidence variable
    - P3 requires a valid plan tag; optional plan in P2 must be unique/valid and precede Evidence
    Returns (ok, reasons).
    """
    raw = raw or ""
    reasons = []
    mandatory = ["evidence", "expression", "answer"] if protocol == "p2" else ["plan", "evidence", "expression", "answer"]
    known = ["plan", "evidence", "expression", "answer"]
    opens = [(m.start(), m.group(1).lower()) for m in re.finditer(r"<([a-zA-Z_]+)(?:\s[^>]*)?>", raw)]
    closes = [(m.start(), m.group(1).lower()) for m in re.finditer(r"</([a-zA-Z_]+)>", raw)]
    op_names = [n for _, n in opens]; cl_names = [n for _, n in closes]
    if any(n not in known for n in op_names + cl_names):
        reasons.append("unknown_tag")
    for t in known:
        if op_names.count(t) > 1 or cl_names.count(t) > 1:
            reasons.append(f"duplicate_tag:{t}")
    for t in mandatory:
        if op_names.count(t) != 1 or cl_names.count(t) != 1:
            reasons.append(f"missing_or_malformed_tag:{t}")
    plan_info = parse_plan_state(raw)
    if protocol == "p2" and plan_info["tag_present"] and plan_info["state"] != "valid":
        reasons.append("invalid_optional_plan")
    # Complete tag pairs + order; detect overlaps/unmatched.
    pair_re = re.compile(r"<(plan|evidence|expression|answer)>(.*?)</\1>", flags=re.S | re.I)
    pairs = [(m.start(), m.end(), m.group(1).lower(), m.group(2)) for m in pair_re.finditer(raw)]
    expected = ["plan", "evidence", "expression", "answer"] if protocol == "p3" else (["plan"] if plan_info["tag_present"] else []) + ["evidence", "expression", "answer"]
    if [x[2] for x in pairs] != expected:
        reasons.append("tag_order_or_pairing_invalid")
    if protocol == "p3" and plan_info["state"] != "valid":
        reasons.append("p3_plan_invalid_or_missing")
    if protocol == "p2" and plan_info["tag_present"] and plan_info["state"] != "valid":
        reasons.append("p2_plan_invalid")
    # Outside-tag text must be whitespace only and pairs must be non-overlapping and cover all tag tokens.
    outside = raw
    for st, en, _, _ in sorted(pairs, key=lambda x: x[0], reverse=True):
        outside = outside[:st] + outside[en:]
    outside = re.sub(r"</?(?:plan|evidence|expression|answer)(?:\s[^>]*)?>", "", outside, flags=re.I)
    if outside.strip():
        reasons.append("text_outside_tags")
    # Evidence non-empty and parseable
    ev = get_tag(raw, "evidence")
    ev_items = None
    if ev is None or not str(ev).strip():
        reasons.append("evidence_empty_or_missing")
    else:
        try:
            ev_items = parse_evidence(ev, allow_empty=False)
            if not ev_items:
                reasons.append("evidence_empty_or_missing")
        except Exception:
            reasons.append("evidence_invalid")
    # Expression legal
    expr = parse_expression_state(raw)
    if expr["state"] in ("missing", "invalid"):
        reasons.append("expression_invalid")
    # Arithmetic expressions must reference evidence variables
    if expr["state"] == "valid_arithmetic":
        vars_used = _expression_variable_names(raw)
        ev_vars = {e["var"] for e in (ev_items or [])}
        if not vars_used:
            reasons.append("arithmetic_expression_no_evidence_variable")
        elif not vars_used.issubset(ev_vars):
            reasons.append("arithmetic_expression_unknown_evidence_variable")
    if protocol == "p3" and plan_info["state"] != "valid":
        if "p3_plan_invalid_or_missing" not in reasons:
            reasons.append("p3_plan_invalid_or_missing")
    return (len(set(reasons)) == 0), sorted(set(reasons))


def _plan_expr_consistent(plan_info, expr_info):
    return bool(
        plan_info["state"] == "valid"
        and expr_info["state"] in ("valid_empty", "valid_arithmetic")
        and plan_info["label"] == expr_info["decision"]
    )


def _slice_metrics(c):
    out = {
        "n": int(c["n"]),
        "plan_evaluable_n": int(c["plan_evaluable_n"]),
        "structured_answer_accuracy": _ratio(c["structured_answer_correct"], c["n"]),
        "execution_plus_fallback_accuracy": _ratio(c["execution_plus_fallback_correct"], c["n"]),
        "format_validity": _ratio(c["format_valid"], c["n"]),
        "plan_present": int(c["plan_present"]),
        "plan_valid": int(c["plan_valid"]),
        "invalid_plan": int(c["invalid_plan"]),
        "plan_missing": int(c["plan_missing"]),
        "plan_correct": int(c["plan_correct"]),
        "expression_state_counts": {s: int(c[f"expr_{s}"]) for s in EXPRESSION_STATES},
        "expression_state_distribution": {s: _ratio(c[f"expr_{s}"], c["n"]) for s in EXPRESSION_STATES},
        "single_variable_expression_rate": _ratio(c["expr_valid_single_variable"], c["n"]),
    }
    if c["plan_evaluable_n"]:
        out["plan_accuracy_full"] = _ratio(c["plan_correct"], c["plan_evaluable_n"])
        out["plan_valid_rate"] = _ratio(c["plan_valid"], c["plan_evaluable_n"])
        out["invalid_plan_rate"] = _ratio(c["invalid_plan"], c["plan_evaluable_n"])
        out["expression_decision_accuracy"] = _ratio(c["expression_decision_correct"], c["plan_evaluable_n"])
    return out


def evaluate_structured_records(recs, preds, dataset, model_name, protocol="p2", pred_path=""):
    rec_by = {r["id"]: r for r in recs}
    ids = [p.get("id") for p in preds]
    if len(ids) != len(set(ids)) or set(ids) != set(rec_by):
        raise ValueError(f"prediction ID mismatch: {dataset} {pred_path}")
    pred_by = {p["id"]: p for p in preds}
    n = len(recs)
    counts = Counter()
    expr_counts_all = Counter()
    plan_state_counts_all = Counter()
    slices = defaultdict(Counter)
    op_conf = Counter(); op_gold = Counter()
    plan_eval_prelabels = Counter()
    for rec in recs:
        raw = pred_by[rec["id"]].get("raw_output") or ""
        task = rec.get("_task_label")
        prelabel = rec.get("_task_prelabel") or (task if task else "no_task_truth")
        plan = parse_plan_state(raw)
        expr = parse_expression_state(raw)
        plan_present = plan["tag_present"]
        plan_valid = plan["state"] == "valid"
        plan_invalid = plan["state"] == "invalid"
        plan_missing = plan["state"] == "missing"
        expr_state = expr["state"]
        expr_decision = expr["decision"]
        expr_valid_decision = expr_decision in ("lookup", "calculate")
        combined_decision = plan["label"] if plan_valid else expr_decision
        # Scoring
        m = evaluate(raw, rec, prompt="P2" if protocol in ("p2", "p3") else "P0")
        sa_ok = bool(m["content_answer_accuracy"])
        pol = resolve_final_answer(raw)
        ex_text = pol.get("answer", "") if pol.get("mode") != "no_answer" else ""
        ex_ok = bool(ex_text and evaluate(f"<answer>{ex_text}</answer>", rec, prompt="P0")["content_answer_accuracy"])
        fmt_ok = struct_format_ok(raw, protocol=protocol)
        strict_ok, strict_reasons = strict_format_check(raw, protocol=protocol)
        gold_ev = rec.get("evidence") or []
        f1 = None
        if gold_ev:
            ev = get_tag(raw, "evidence")
            try:
                pe = parse_evidence(ev, allow_empty=True) if ev is not None else []
                f1 = float(evidence_f1(pe, gold_ev)["f1"])
            except Exception:
                f1 = 0.0
        single_ev = evidence_exact_single(raw, gold_ev) if len(gold_ev) == 1 else None
        # All-item counters
        counts["n"] += 1
        counts["format_valid"] += int(fmt_ok)
        counts["strict_format_valid"] += int(strict_ok)
        for rsn in strict_reasons:
            counts[f"strict_fail_{rsn}"] += 1
        counts["structured_answer_correct"] += int(sa_ok)
        counts["execution_plus_fallback_correct"] += int(ex_ok)
        if f1 is not None:
            counts["f1_sum"] += f1; counts["f1_n"] += 1
        if single_ev is not None:
            counts["single_ev_num"] += int(single_ev); counts["single_ev_n"] += 1
        expr_counts_all[expr_state] += 1
        plan_state_counts_all[plan["state"]] += 1
        # Per-slice descriptive counters (all rows, including no-task-truth)
        sl = slices[prelabel]
        sl["n"] += 1
        sl["structured_answer_correct"] += int(sa_ok)
        sl["execution_plus_fallback_correct"] += int(ex_ok)
        sl["format_valid"] += int(fmt_ok)
        sl[f"expr_{expr_state}"] += 1
        if task in ("lookup", "calculate"):
            sl["plan_evaluable_n"] += 1
            sl["plan_present"] += int(plan_present)
            sl["plan_valid"] += int(plan_valid)
            sl["invalid_plan"] += int(plan_invalid)
            sl["plan_missing"] += int(plan_missing)
            if plan_valid and plan["label"] == task:
                sl["plan_correct"] += 1
            if expr_valid_decision and expr_decision == task:
                sl["expression_decision_correct"] += 1
        # Primary plan/expression metrics: ONLY rows with known binary truth (lookup/arithmetic)
        if task in ("lookup", "calculate"):
            counts["plan_evaluable_n"] += 1
            plan_eval_prelabels[task] += 1
            counts["plan_present"] += int(plan_present)
            counts["plan_valid"] += int(plan_valid)
            counts["invalid_plan"] += int(plan_invalid)
            counts["plan_missing"] += int(plan_missing)
            if plan_valid and plan["label"] == task:
                counts["plan_correct"] += 1
            if plan_valid:
                consistent = _plan_expr_consistent(plan, expr)
                counts["plan_valid_consistent_num"] += int(consistent)
                if expr_valid_decision:
                    counts["plan_valid_with_valid_expr_n"] += 1
                    counts["plan_valid_expr_pair_consistent_num"] += int(plan["label"] == expr_decision)
            if plan_missing:
                counts["plan_missing_expression_decision_correct"] += int(expr_valid_decision and expr_decision == task)
                counts["plan_missing_expression_valid"] += int(expr_valid_decision)
            if expr_valid_decision:
                counts["valid_expression_decision_n"] += 1
                counts["valid_expression_decision_correct"] += int(expr_decision == task)
            counts["expression_decision_correct"] += int(expr_valid_decision and expr_decision == task)
            if combined_decision == task:
                counts["combined_decision_correct"] += 1
            counts["combined_plan_correct_exec_error"] += int(combined_decision == task and not ex_ok)
            counts["combined_plan_wrong_answer_correct"] += int(combined_decision != task and sa_ok)
            counts["combined_plan_wrong_exec_correct"] += int(combined_decision != task and ex_ok)
        if task == "lookup":
            counts["lookup_n"] += 1
            counts["lookup_unnecessary_operator"] += int(expr_state == "valid_arithmetic")
            counts["lookup_empty_expr_valid"] += int(expr_state == "valid_empty")
        if task == "calculate":
            counts["calc_n"] += 1
            gold_op = rec.get("operation")
            pred_op = None
            if expr_state == "valid_arithmetic":
                try:
                    pred_op = infer_operation(expr["expr_text"])
                except Exception:
                    pred_op = "invalid"
            if gold_op in ("sum", "difference", "average", "ratio"):
                counts["arithmetic_op_den"] += 1
                counts["arithmetic_op_num"] += int(pred_op == gold_op)
                op_gold[gold_op] += 1
                op_conf[(gold_op, pred_op or "none")] += 1
    P = counts["plan_evaluable_n"]
    metrics = {
        "structured_answer_accuracy": _ratio(counts["structured_answer_correct"], n),
        "execution_plus_fallback_accuracy": _ratio(counts["execution_plus_fallback_correct"], n),
        "format_validity": _ratio(counts["format_valid"], n),
        "strict_format_validity": _ratio(counts["strict_format_valid"], n),
        "strict_format_failure_reasons": {k.replace("strict_fail_", ""): int(v) for k, v in sorted(counts.items()) if k.startswith("strict_fail_")},
        "evidence_f1": {"mean": (counts["f1_sum"] / counts["f1_n"]) if counts["f1_n"] else None, "n": counts["f1_n"]},
        # Explicit plan metrics: numerator/denominator scopes explicitly shown in each ratio.
        "plan_present_rate": _ratio(counts["plan_present"], P),
        "plan_valid_rate": _ratio(counts["plan_valid"], P),
        "invalid_plan_rate": _ratio(counts["invalid_plan"], P),
        "plan_missing_rate": _ratio(counts["plan_missing"], P),
        "plan_valid_rate_given_present": _ratio(counts["plan_valid"], counts["plan_present"]),
        "invalid_plan_rate_given_present": _ratio(counts["invalid_plan"], counts["plan_present"]),
        "plan_accuracy_full": _ratio(counts["plan_correct"], P),
        "plan_accuracy_given_valid": _ratio(counts["plan_correct"], counts["plan_valid"]),
        "plan_expression_consistency": _ratio(counts["plan_valid_consistent_num"], counts["plan_valid"]),
        "plan_expression_consistency_given_both_valid": _ratio(counts["plan_valid_expr_pair_consistent_num"], counts["plan_valid_with_valid_expr_n"]),
        # Expression diagnostic decision (never adds to explicit Plan numerator)
        "expression_decision_accuracy": _ratio(counts["expression_decision_correct"], P),
        "expression_decision_accuracy_given_valid_expression": _ratio(counts["valid_expression_decision_correct"], counts["valid_expression_decision_n"]),
        "plan_missing_expression_decision_accuracy": _ratio(counts["plan_missing_expression_decision_correct"], counts["plan_missing"]),
        "combined_plan_decision_accuracy": _ratio(counts["combined_decision_correct"], P),
        "combined_plan_correct_but_execution_error": _ratio(counts["combined_plan_correct_exec_error"], P),
        "combined_plan_wrong_but_structured_answer_correct": _ratio(counts["combined_plan_wrong_answer_correct"], P),
        "combined_plan_wrong_but_execution_correct": _ratio(counts["combined_plan_wrong_exec_correct"], P),
        # Lookup/calculation behavior
        "lookup_unnecessary_computation_rate": _ratio(counts["lookup_unnecessary_operator"], counts["lookup_n"]),
        "arithmetic_operation_recall": _ratio(counts["arithmetic_op_num"], counts["arithmetic_op_den"]),
        "single_evidence_accuracy": _ratio(counts["single_ev_num"], counts["single_ev_n"]) if counts["single_ev_n"] else None,
        "empty_expression_validity": _ratio(counts["lookup_empty_expr_valid"], counts["lookup_n"]),
        "expression_state_distribution": {s: _ratio(expr_counts_all[s], n) for s in EXPRESSION_STATES},
        "single_variable_expression_rate": _ratio(expr_counts_all["valid_single_variable"], n),
    }
    prompt_meta = {"protocol": protocol, "legacy_scoring_version": LEGACY_SCHEMA, "scoring_version": "v2"}
    if protocol == "p2" and P2_TEMPLATE_PATH.exists():
        prompt_meta["prompt_path"] = str(P2_TEMPLATE_PATH)
        prompt_meta["prompt_sha256"] = sha256_file(P2_TEMPLATE_PATH)
    if protocol == "p3" and P3_TEMPLATE_PATH.exists():
        prompt_meta["prompt_path"] = str(P3_TEMPLATE_PATH)
        prompt_meta["prompt_sha256"] = sha256_file(P3_TEMPLATE_PATH)
    return {
        "schema": SCHEMA,
        "dataset": dataset,
        "protocol": protocol,
        "model_name": model_name,
        "predictions": str(pred_path),
        "n": n,
        "task_labels_confirmed": all(r.get("_confirmed") for r in recs),
        "task_label_source": recs[0].get("_task_label_source") if recs else None,
        "primary_plan_scope": (
            {"source": "dev300 binary prelabels", "included_prelabels": ["lookup", "arithmetic"],
             "excluded_and_reported_separately": ["comparison", "counting", "extremum", "other_or_uncertain"],
             "included_labels": ["lookup", "calculate"], "plan_evaluable_n": P}
            if dataset == "dev300" else
            {"source": "AI-reviewed exploratory dev300 binary slice (unconfirmed)", "included_prelabels": ["lookup", "calculate"],
             "excluded_and_reported_separately": ["nonbinary_other", "priority_check_37_pending"],
             "included_labels": ["lookup", "calculate"], "plan_evaluable_n": P}
            if dataset == "dev300_ai_binary" else
            {"source": "gold task type", "included_labels": ["lookup"] if dataset == "h_lookup" else ["calculate"], "plan_evaluable_n": P}
        ),
        "plan_metric_definitions": {
            "scope": "primary plan metrics use only plan_evaluable rows: dev300 lookup+arithmetic (132), H-lookup all 150 lookup, H-full all 300 calculate",
            "plan_present_rate": "plan_present / plan_evaluable_n (present includes valid + invalid tags)",
            "plan_valid_rate": "plan_valid / plan_evaluable_n",
            "invalid_plan_rate": "invalid_plan / plan_evaluable_n",
            "plan_accuracy_full": "valid explicit plan AND equals true task / plan_evaluable_n; missing/invalid/wrong plans are incorrect",
            "plan_accuracy_given_valid": "valid explicit plan correct / plan_valid_n",
            "plan_expression_consistency": "valid explicit plan + valid expression decision (valid_empty/valid_arithmetic) + matching labels / plan_valid_n; missing/invalid/single-variable expression counts as inconsistent",
            "expression_decision_accuracy": "expression-derived valid decision (empty=lookup, valid arithmetic=calculate; missing/invalid/single-variable=invalid) correct / plan_evaluable_n",
            "plan_missing_expression_decision_accuracy": "explicit plan missing rows whose expression-derived valid decision is correct / explicit plan missing rows; diagnostic only, never added to explicit plan correctness",
            "combined_plan_decision_accuracy": "valid explicit plan else expression decision correct / plan_evaluable_n; diagnostic only",
            "expression_state": "valid_empty=lookup; valid_arithmetic=calculate; valid_single_variable separately recorded; missing and invalid both yield expression decision invalid",
        },
        "protocol_metadata": prompt_meta,
        "strict_format_rules": "required tags unique and in protocol order; no stray/unknown/duplicate tags; Evidence non-empty and parseable; Expression legal; arithmetic Expression must reference >=1 evidence variable; P3 requires valid <plan>lookup|calculate</plan>; P2 optional Plan if present must be unique/valid before Evidence",
        "metrics": metrics,
        "counts": {
            **{k: (int(v) if isinstance(v, int) else float(v)) for k, v in counts.items()},
            "expression_state_counts_all": {s: int(expr_counts_all[s]) for s in EXPRESSION_STATES},
            "plan_state_counts_all": {s: int(plan_state_counts_all[s]) for s in PLAN_STATES},
        },
        "task_slices": {k: _slice_metrics(c) for k, c in sorted(slices.items())},
        "operation_confusion": {f"{g}->{p}": c for (g, p), c in sorted(op_conf.items())},
        "operation_gold_counts": dict(op_gold),
    }


def eval_p2(dataset, pred_path, model_name):
    recs = load_dataset(dataset); preds = load_jsonl(pred_path)
    return evaluate_structured_records(recs, preds, dataset, model_name, protocol="p2", pred_path=pred_path)


def eval_p3(dataset, pred_path, model_name):
    recs = load_dataset(dataset); preds = load_jsonl(pred_path)
    return evaluate_structured_records(recs, preds, dataset, model_name, protocol="p3", pred_path=pred_path)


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
        hit = bool(evaluate(raw, rec, prompt="P0")["content_answer_accuracy"])
        ok += int(hit)
        s = rec.get("source", "unknown"); by_source[s][1] += 1; by_source[s][0] += int(hit)
    return {"schema": SCHEMA, "scoring_version": "v2", "legacy_scoring_version": LEGACY_SCHEMA,
            "dataset": dataset, "protocol": "direct", "model_name": model_name,
            "predictions": str(pred_path), "n": len(recs),
            "metrics": {"structured_answer_accuracy": _ratio(ok, len(recs))},
            "by_source": {k: _ratio(v[0], v[1]) for k, v in by_source.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dev300", "dev300_ai_binary", "h_lookup", "h_full"])
    ap.add_argument("--protocol", required=True, choices=["direct", "p2", "p3"])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--model-name", default="model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.protocol == "p2":
        res = eval_p2(args.dataset, args.predictions, args.model_name)
    elif args.protocol == "p3":
        res = eval_p3(args.dataset, args.predictions, args.model_name)
    else:
        res = eval_direct(args.dataset, args.predictions, args.model_name)
    res["generated_at"] = datetime.now().isoformat(timespec="seconds")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
