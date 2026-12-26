#!/usr/bin/env python3
"""Stage-3 metric helpers: plan-aware process fidelity, plan-action conflicts, process coverage."""
import ast, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "v6/scripts")); sys.path.insert(0, str(ROOT / "v5/d6"))
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, parse_bare_answer, norm_expr, norm_text, norm_unit  # noqa: E402
import evaluate_e10 as ev  # noqa: E402

PLAN_REQUIRED = {"P3", "D3", "D4"}
DIRECT_PROMPTS = {"D1_reparse", "D2_training_prompt"}
PROCESS_TRUTHS = {"lookup", "calculate"}


def is_plan_required(prompt):
    return prompt in PLAN_REQUIRED


def _parse_evidence_safe(raw):
    ev_tag = get_tag(raw or "", "evidence")
    raw_evidence = ev_tag
    parsed = []
    valid = False
    if ev_tag is not None:
        try:
            parsed = parse_evidence(ev_tag, allow_empty=False)
            valid = bool(parsed)
        except Exception:
            parsed = []
            valid = False
    return ev_tag, raw_evidence, parsed, valid


def action_from_expression(expr_info):
    if expr_info["state"] == "valid_empty":
        return "lookup"
    if expr_info["state"] == "valid_arithmetic":
        return "calculate"
    return None


def conflict_category(plan_info, expr_info):
    """Return mutually exclusive audit category plus conflict/judgeable booleans."""
    state = expr_info["state"]
    action = action_from_expression(expr_info)
    plan_valid = plan_info["state"] == "valid"
    plan_label = plan_info["label"] if plan_valid else None
    judgeable = bool(plan_valid and action is not None)
    conflict = bool(judgeable and plan_label != action)
    if state == "valid_single_variable":
        cat = "single_variable"
    elif state == "valid_other":
        cat = "valid_other"
    elif state in ("missing", "invalid"):
        cat = "invalid_missing_expression"
    elif not plan_valid:
        cat = "invalid_missing_plan"
    elif conflict:
        cat = "conflict_lookup_valid_arithmetic" if plan_label == "lookup" else "conflict_calculate_valid_empty"
    else:
        cat = "consistent_lookup_valid_empty" if plan_label == "lookup" else "consistent_calculate_valid_arithmetic"
    return {
        "plan_action_category": cat,
        "plan_action_conflict": bool(conflict),
        "plan_action_judgeable": judgeable,
        "expression_action": action,
        "conflict_lookup_arithmetic": bool(plan_label == "lookup" and state == "valid_arithmetic"),
        "conflict_calculate_empty": bool(plan_label == "calculate" and state == "valid_empty"),
        "consistent_lookup_empty": bool(plan_label == "lookup" and state == "valid_empty"),
        "consistent_calculate_arithmetic": bool(plan_label == "calculate" and state == "valid_arithmetic"),
    }


def score_raw_item(rec, raw, prompt):
    """Reparse one raw output into original/plan-aware/conflict/coverage fields.

    No model prediction is inferred or regenerated here. rec must carry _task_label
    (lookup/calculate or None) and possibly _task_prelabel.
    """
    raw = raw or ""
    direct = prompt in DIRECT_PROMPTS
    plan_required = is_plan_required(prompt)
    plan = ev.parse_plan_state(raw)
    expr = ev.parse_expression_state(raw)
    ev_tag, raw_evidence, pe, ev_valid = _parse_evidence_safe(raw)
    answer_tag = get_tag(raw or "", "answer")
    answer_tag_present = bool(answer_tag is not None and str(answer_tag).strip())
    expr_tag_present = bool(expr["tag_present"])
    expr_valid = expr["state"] not in ("missing", "invalid")
    empty_expr = expr["state"] == "valid_empty"
    arithmetic_expr = expr["state"] == "valid_arithmetic"
    plan_valid = plan["state"] == "valid"
    plan_label = plan["label"] if plan_valid else None
    task = rec.get("_task_label")
    m = evaluate(raw, rec, prompt="P0" if direct else "P2")
    answer_ok = bool(m.get("content_answer_accuracy"))
    unit_ok = bool(m.get("unit_aware_accuracy"))
    # Strict format: optional Plan for Direct/D1/D2/P2; required Plan for P3/D3/D4.
    strict_info = ev.strict_format_check(raw, protocol="p3" if plan_required else "p2")
    strict_ok = bool(strict_info[0])
    if direct:
        if not raw.strip(): parse_failure = True
        else: parse_failure = not bool(answer_tag_present or (parse_bare_answer(raw) is not None))
    else:
        parse_failure = not bool(raw.strip()) or not answer_tag_present
    # Gold-process fields only when the dataset has process gold (H-full/H-lookup).
    gold_ev = rec.get("evidence") or []
    f1 = None; ev_correct = None
    if gold_ev:
        if ev_valid:
            try: f1 = float(evidence_f1(pe, gold_ev)["f1"])
            except Exception: f1 = 0.0
        else:
            f1 = 0.0
        ev_correct = bool(f1 is not None and f1 >= 1.0 - 1e-9)
    expr_exact = None
    if "expression" in rec:
        ge = rec.get("expression")
        # valid lookup expression is empty; valid arithmetic expression matches gold text
        expr_exact = bool(expr_tag_present and expr_valid and norm_expr(expr["expr_text"]) == norm_expr(ge))
    # Original process fidelity (same definition as historical Stage 2).
    orig_pf = None; plan_aware = None; explicit_joint = None; orig_correct_plan_wrong = None
    if gold_ev and task in PROCESS_TRUTHS:
        if task == "lookup":
            base = bool(answer_ok and ev_correct is True and empty_expr and strict_ok)
        else:
            base = bool(answer_ok and ev_correct is True and expr_exact is True and strict_ok)
        orig_pf = base
        plan_match = bool(plan_valid and plan_label == task)
        plan_aware = bool(base and plan_match)
        explicit_joint = bool(base and plan_match)  # legacy-free explicit-plan joint; missing Plan is false
        orig_correct_plan_wrong = bool(base and not plan_match)
    cat = conflict_category(plan, expr)
    # Coverage fields
    answer_coverage = bool(answer_tag_present)
    evidence_coverage = bool(ev_valid)
    expression_coverage = bool(expr_valid)
    ev_expr_ans_coverage = bool(evidence_coverage and expression_coverage and answer_coverage)
    plan_ev_expr_ans_coverage = bool(plan_valid and evidence_coverage and expression_coverage and answer_coverage)
    return {
        "id": rec["id"], "task_label": task, "plan_state": plan["state"], "plan_present": bool(plan["tag_present"]),
        "plan_valid": plan_valid, "plan_label": plan_label, "plan_required": plan_required,
        "expression_state": expr["state"], "expression_tag_present": expr_tag_present,
        "expression_valid": expr_valid, "empty_expression": empty_expr, "arithmetic_expression": arithmetic_expr,
        "expression_exact_correct": expr_exact, "expression_decision": expr["decision"] if expr["decision"] in ("lookup", "calculate") else None,
        "evidence_tag_present": ev_tag is not None, "evidence_parse_valid": ev_valid,
        "evidence_parsed": pe, "evidence_f1": f1, "evidence_correct": ev_correct,
        "answer_tag_present": answer_tag_present, "strict_format_valid": strict_ok, "parse_failure": bool(parse_failure),
        "answer_correct": answer_ok, "unit_correct": unit_ok,
        "original_process_fidelity": orig_pf, "plan_aware_process_fidelity": plan_aware,
        "explicit_plan_full_joint_correct": explicit_joint,
        "original_process_correct_plan_wrong": orig_correct_plan_wrong,
        "process_fidelity": orig_pf,
        "process_complete": bool(plan_valid and evidence_coverage and expression_coverage and answer_coverage),
        **cat,
        # requested raw-recovery names
        "parsed_answer": (str(answer_tag).strip() if answer_tag is not None and str(answer_tag).strip() else ""),
        "evidence": raw_evidence, "expression": (expr["expr_text"] if expr_tag_present else None),
        "plan_action_conflict": bool(cat["plan_action_conflict"]),
        "coverage": {
            "plan": bool(plan_valid), "evidence": evidence_coverage, "expression": expression_coverage,
            "answer": answer_coverage, "evidence_expression_answer": ev_expr_ans_coverage,
            "plan_evidence_expression_answer": plan_ev_expr_ans_coverage,
        },
    }


def ratio(num, den):
    return {"numerator": int(num), "denominator": int(den), "rate": (num / den if den else None)}


def aggregate_items(items):
    n = len(items)
    def cnt(key): return sum(1 for x in items if x.get(key) is True)
    def ra(key, den=None): return ratio(cnt(key), n if den is None else den)
    # gold process denominator (NA if no gold process rows)
    gp = [x for x in items if x.get("original_process_fidelity") is not None]
    pfd = len(gp)
    lookup_items = [x for x in items if x.get("task_label") == "lookup"]
    calc_items = [x for x in items if x.get("task_label") == "calculate"]
    conf_items = [x for x in items if x.get("plan_action_judgeable") is True]
    cov = {k: sum(1 for x in items if x["coverage"][k]) for k in ["plan", "evidence", "expression", "answer", "evidence_expression_answer", "plan_evidence_expression_answer"]}
    cats = Counter(x["plan_action_category"] for x in items)
    expr_states = Counter(x["expression_state"] for x in items)
    plan_states = Counter(x["plan_state"] for x in items)
    ev_rows = [x for x in items if x.get("evidence_f1") is not None]
    ev_f1 = {"mean": (sum(x["evidence_f1"] for x in ev_rows) / len(ev_rows) if ev_rows else None), "n": len(ev_rows)}
    exp_rows = [x for x in items if x.get("expression_exact_correct") is not None]
    expr_acc = ratio(sum(1 for x in exp_rows if x["expression_exact_correct"]), len(exp_rows)) if exp_rows else None
    plan_corr = sum(1 for x in items if x.get("plan_valid") and x.get("task_label") in PROCESS_TRUTHS and x.get("plan_label") == x.get("task_label"))
    inferred_corr = sum(1 for x in items if x.get("expression_action") in PROCESS_TRUTHS and x.get("task_label") in PROCESS_TRUTHS and x.get("expression_action") == x.get("task_label"))
    valid_plans = [x for x in items if x.get("plan_valid")]
    plan_consistent = sum(1 for x in valid_plans if x.get("expression_action") in PROCESS_TRUTHS and x.get("plan_label") == x.get("expression_action"))
    ec = [x for x in items if x.get("evidence_correct") is True]
    pce = [x for x in valid_plans if x.get("task_label") in PROCESS_TRUTHS and x.get("plan_label") == x.get("task_label") and x.get("evidence_correct") is not None]
    return {
        "evidence_f1": ev_f1, "expression_accuracy": expr_acc,
        "explicit_plan_coverage": ratio(sum(1 for x in items if x.get("plan_valid")), n),
        "explicit_plan_accuracy": ratio(plan_corr, n),
        "inferred_task_accuracy": ratio(inferred_corr, n),
        "plan_expression_consistency": ratio(plan_consistent, len(valid_plans)) if valid_plans else None,
        "evidence_correct_answer_wrong_rate": ratio(sum(1 for x in ec if not x.get("answer_correct")), len(ec)) if ec else None,
        "plan_correct_evidence_wrong_rate": ratio(sum(1 for x in pce if x.get("evidence_correct") is False), len(pce)) if pce else None,
        "n": n, "gold_process_n": pfd,
        "answer_accuracy": ra("answer_correct"), "unit_accuracy": ra("unit_correct"),
        "strict_format_rate": ra("strict_format_valid"), "parse_failure_rate": ra("parse_failure"),
        "expression_valid_rate": ra("expression_valid"),
        "original_process_fidelity": ratio(cnt("original_process_fidelity"), pfd) if pfd else None,
        "plan_aware_process_fidelity": ratio(cnt("plan_aware_process_fidelity"), pfd) if pfd else None,
        "explicit_plan_full_joint_correct": ratio(cnt("explicit_plan_full_joint_correct"), pfd) if pfd else None,
        "original_process_correct_plan_wrong_count": cnt("original_process_correct_plan_wrong"),
        "plan_action_conflict_all": ratio(cnt("plan_action_conflict"), n),
        "plan_action_conflict_judgeable": ratio(cnt("plan_action_conflict"), len(conf_items)),
        "plan_action_judgeable_coverage": ratio(len(conf_items), n),
        "plan_coverage": ratio(cov["plan"], n), "evidence_coverage": ratio(cov["evidence"], n),
        "expression_coverage": ratio(cov["expression"], n), "answer_coverage": ratio(cov["answer"], n),
        "evidence_expression_answer_coverage": ratio(cov["evidence_expression_answer"], n),
        "plan_evidence_expression_answer_coverage": ratio(cov["plan_evidence_expression_answer"], n),
        "plan_action_category_counts": dict(sorted(cats.items())),
        "plan_action_category_rates": {k: v / n for k, v in sorted(cats.items())},
        "expression_state_counts": dict(sorted(expr_states.items())),
        "plan_state_counts": dict(sorted(plan_states.items())),
        "lookup_n": len(lookup_items), "calculate_n": len(calc_items),
        "empty_expression_rate_lookup": ratio(sum(1 for x in lookup_items if x.get("empty_expression") is True), len(lookup_items)) if lookup_items else None,
        "unnecessary_arithmetic_rate_lookup": ratio(sum(1 for x in lookup_items if x.get("arithmetic_expression") is True), len(lookup_items)) if lookup_items else None,
        "coverage_sums": cov,
        "judgeable_n": len(conf_items), "conflict_n": cnt("plan_action_conflict"),
        "expr_action_counts": {
            "valid_empty": sum(1 for x in items if x["expression_state"] == "valid_empty"),
            "valid_arithmetic": sum(1 for x in items if x["expression_state"] == "valid_arithmetic"),
            "valid_single_variable": sum(1 for x in items if x["expression_state"] == "valid_single_variable"),
            "valid_other": sum(1 for x in items if x["expression_state"] == "valid_other"),
            "invalid": sum(1 for x in items if x["expression_state"] == "invalid"),
            "missing": sum(1 for x in items if x["expression_state"] == "missing"),
        },
    }
