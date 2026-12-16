#!/usr/bin/env python3
"""D6.2 supplemental diagnostics using existing frozen 320 predictions only.

This script never runs inference, never changes frozen samples/scoring, and writes
only to v5/reports/d6/d62_supplement/.
"""
import ast
import csv
import hashlib
import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path("/mnt/hdd/lhy/mianshi")
D6 = ROOT / "v5/d6"
FROZEN = ROOT / "v5/reports/d6/d62"
OUT = ROOT / "v5/reports/d6/d62_supplement"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(D6))
from chart_eval import get_tag, norm_text, parse_bare_answer, parse_evidence  # noqa: E402
from scoring import answer_correct, parse_value  # noqa: E402
from evaluate_counterfactual import answer_ok  # noqa: E402

THRESH = Decimal("0.005000001")
TEST_POINTS = [(2.0, 1.0), (1.0, 4.0), (5.0, 3.0), (0.5, 2.5)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def metric(num, den):
    return {"numerator": int(num), "denominator": int(den), "rate": (float(num) / den) if den else None}


def close_value(a, b, tol=1e-9):
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def abs_error_le(pred, gold, threshold=THRESH):
    if pred is None or gold is None:
        return False, None
    try:
        diff = abs(Decimal(str(pred)) - Decimal(str(gold)))
    except (InvalidOperation, ValueError):
        return False, None
    return diff <= threshold, float(diff)


def direct_answer_text(raw):
    ans = get_tag(raw or "", "answer")
    if ans is not None and str(ans).strip():
        return str(ans).strip()
    bare = parse_bare_answer(raw or "")
    return bare or ""


def parse_direct_answer_value(raw):
    text = direct_answer_text(raw)
    if not text:
        return None, text
    p = parse_value(text)
    return (p["value"] if p is not None else None), text


def parse_evidence_items(raw):
    tag = get_tag(raw or "", "evidence")
    if tag is None:
        return False, [], "missing_evidence_tag"
    try:
        items = parse_evidence(tag, allow_empty=False)
    except Exception as e:
        return False, [], f"{type(e).__name__}: {e}"
    return True, items, None


def canonical_unit(unit):
    s = str(unit or "").strip().lower()
    s = re.sub(r"[.,]", " ", s)
    s = re.sub(r"\bu\s+s\s+dollars?\b|\bus\s+dollars?\b", "usd", s)
    s = re.sub(r"\bdollars?\b|\busd\b", "usd", s)
    s = re.sub(r"\beuros?\b|\beur\b", "eur", s)
    s = re.sub(r"\byen\b|\bjpy\b", "jpy", s)
    s = re.sub(r"\bthousands?\b", "thousand", s)
    s = re.sub(r"\bmillions?\b", "million", s)
    s = re.sub(r"\bbillions?\b", "billion", s)
    s = re.sub(r"\bmetric\s+tons?\b", "metric ton", s)
    s = re.sub(r"\bbarrels?\b", "barrel", s)
    s = re.sub(r"\bpercent(?:age)?\b|%", "percent", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_reliable_unit(series):
    text = str(series or "").strip()
    m = re.search(r"\(in\s+([^)]+)\)\s*$", text, flags=re.I)
    if m is None:
        m = re.search(r"\bin\s+(.+?)\s*$", text, flags=re.I)
    if m is None:
        return None
    cand = m.group(1).strip()
    if re.search(r"\b(thousands?|millions?|billions?|euros?|dollars?|yen|metric\s+tons?|barrels?\s+per\s+day)\b", cand, flags=re.I):
        return cand
    return None


class SafeExpressionError(ValueError):
    pass


def validate_expr_node(node):
    if isinstance(node, ast.Expression):
        validate_expr_node(node.body)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise SafeExpressionError("non-numeric constant")
        if not math.isfinite(float(node.value)):
            raise SafeExpressionError("non-finite constant")
        return
    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load) or not node.id:
            raise SafeExpressionError("invalid variable")
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        validate_expr_node(node.operand)
        return
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        validate_expr_node(node.left)
        validate_expr_node(node.right)
        return
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1 and not node.keywords):
            raise SafeExpressionError("only abs() is allowed")
        validate_expr_node(node.args[0])
        return
    raise SafeExpressionError(f"disallowed node: {type(node).__name__}")


def parse_safe_expr(expr_text):
    text = str(expr_text or "").strip()
    if not text:
        raise SafeExpressionError("empty expression")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise SafeExpressionError(f"SyntaxError: {e.msg}")
    validate_expr_node(tree)
    return tree


def eval_safe_tree(node, env):
    if isinstance(node, ast.Expression):
        return eval_safe_tree(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise SafeExpressionError(f"undefined variable: {node.id}")
        return float(env[node.id])
    if isinstance(node, ast.UnaryOp):
        v = eval_safe_tree(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        left = eval_safe_tree(node.left, env)
        right = eval_safe_tree(node.right, env)
        if isinstance(node.op, ast.Add):
            out = left + right
        elif isinstance(node.op, ast.Sub):
            out = left - right
        elif isinstance(node.op, ast.Mult):
            out = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise SafeExpressionError("division by zero")
            out = left / right
        else:
            raise SafeExpressionError("unsupported binary op")
        if not math.isfinite(out):
            raise SafeExpressionError("non-finite result")
        return out
    if isinstance(node, ast.Call):
        return abs(eval_safe_tree(node.args[0], env))
    raise SafeExpressionError(f"disallowed evaluation node: {type(node).__name__}")


def expr_names(node):
    if isinstance(node, ast.Expression):
        return expr_names(node.body)
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.UnaryOp):
        return expr_names(node.operand)
    if isinstance(node, ast.BinOp):
        return expr_names(node.left) | expr_names(node.right)
    if isinstance(node, ast.Call):
        return expr_names(node.args[0])
    return set()


def expected_operation_value(op, target_value, non_target_value):
    if op == "sum":
        return target_value + non_target_value
    if op == "difference":
        return abs(target_value - non_target_value)
    if op == "average":
        return (target_value + non_target_value) / 2.0
    if op == "ratio":
        return target_value / non_target_value
    raise ValueError(op)


def expression_semantics_correct(tree, items, target_category, non_target_category, operation, target_value, non_target_value):
    if tree is None or not items:
        return False
    target_items = [it for it in items if norm_text(it.get("category", "")) == norm_text(target_category)]
    non_target_items = [it for it in items if norm_text(it.get("category", "")) == norm_text(non_target_category)]
    if not target_items or not non_target_items:
        return False
    tvar = target_items[0].get("var")
    nvar = non_target_items[0].get("var")
    if not tvar or not nvar or tvar == nvar:
        return False
    if expr_names(tree) != {tvar, nvar}:
        return False
    # For difference, the gold answer is |target - non-target|; direction-aware
    # evaluation on the actual frozen chart operands accepts a-b only when the
    # resulting signed value is non-negative (or abs(...) in either order).
    test_points = [(float(target_value), float(non_target_value))] if operation == "difference" else TEST_POINTS
    for tval, nval in test_points:
        env = {tvar: tval, nvar: nval}
        try:
            got = eval_safe_tree(tree, env)
            exp = expected_operation_value(operation, tval, nval)
        except Exception:
            return False
        if not math.isfinite(got) or abs(got - exp) > 1e-9 * max(1.0, abs(exp)):
            return False
    return True


def executed_5pct_correct(gold_rounded, exec_value):
    if exec_value is None or not math.isfinite(exec_value):
        return False
    return bool(answer_correct(gold_rounded, str(exec_value)))


def analyze_output(model_name, model_key, pair, variant, raw, frozen_row):
    is_orig = variant == "original"
    gold_rounded = pair["original_answer"] if is_orig else pair["counterfactual_answer"]
    gold_true = pair["original_answer_value"] if is_orig else pair["counterfactual_answer_value"]
    target_value = pair["original_value"] if is_orig else pair["counterfactual_value"]
    non_target_value = pair["non_target_value"]
    target_category = pair["target_category"]
    non_target_category = pair["non_target_category"]
    series = pair["series"]
    operation = pair["operation"]

    direct_text = direct_answer_text(raw)
    direct_val, _ = parse_direct_answer_value(raw)
    direct_hp, direct_abs_err = abs_error_le(direct_val, gold_true)

    frozen_key = "original_answer_correct" if is_orig else "counterfactual_answer_correct"
    direct_5pct = bool(frozen_row.get(frozen_key))
    fresh_5pct = bool(answer_ok(raw, gold_rounded))
    assert direct_5pct == fresh_5pct, (model_key, pair["pair_id"], variant, direct_5pct, fresh_5pct)

    parse_ok, items, parse_err = parse_evidence_items(raw)
    strict_target = bool(frozen_row.get("original_target_evidence_correct" if is_orig else "counterfactual_target_evidence_correct"))
    strict_non_target = bool(frozen_row.get("original_non_target_evidence_correct" if is_orig else "counterfactual_non_target_evidence_correct"))
    both_operands_strict = bool(strict_target and strict_non_target)

    def item_value_match(it, value):
        try:
            return abs(float(it.get("value", 0)) - float(value)) <= 1e-9 * max(1.0, abs(float(value)))
        except Exception:
            return False

    cat_value_target = bool(parse_ok and any(
        norm_text(it.get("category", "")) == norm_text(target_category) and item_value_match(it, target_value)
        for it in items
    ))
    cat_value_non_target = bool(parse_ok and any(
        norm_text(it.get("category", "")) == norm_text(non_target_category) and item_value_match(it, non_target_value)
        for it in items
    ))
    series_match_any = bool(parse_ok and any(norm_text(it.get("series", "")) == norm_text(series) for it in items))
    series_match_all = bool(parse_ok and bool(items) and all(norm_text(it.get("series", "")) == norm_text(series) for it in items))

    expected_unit_raw = extract_reliable_unit(series)
    reliable_unit_available = expected_unit_raw is not None
    expected_unit_can = canonical_unit(expected_unit_raw) if reliable_unit_available else None
    unit_match_any = None
    unit_match_all = None
    model_units = []
    if reliable_unit_available:
        if not parse_ok:
            unit_match_any = False
            unit_match_all = False
        else:
            model_units = [canonical_unit(it.get("unit", "")) for it in items]
            unit_match_any = bool(items and any(u == expected_unit_can for u in model_units))
            unit_match_all = bool(items and all(u == expected_unit_can for u in model_units))

    expression_text = get_tag(raw or "", "expression")
    expression_text = expression_text.strip() if expression_text is not None else ""
    expression_parse_ok = False
    expression_parse_error = None
    expr_tree = None
    try:
        expr_tree = parse_safe_expr(expression_text)
        expression_parse_ok = True
    except Exception as e:
        expression_parse_error = f"{type(e).__name__}: {e}"

    expression_correct = bool(
        expression_parse_ok and expression_semantics_correct(
            expr_tree, items if parse_ok else [], target_category, non_target_category, operation,
            target_value, non_target_value
        )
    )
    operands_correct = both_operands_strict

    executable = False
    exec_value = None
    execution_error = None
    if not parse_ok:
        execution_error = "evidence_parse_failed"
    elif not expression_parse_ok:
        execution_error = "expression_parse_failed"
    else:
        try:
            env = {it["var"]: float(it["value"]) for it in items}
            exec_value = eval_safe_tree(expr_tree, env)
            if not math.isfinite(exec_value):
                raise SafeExpressionError("non-finite result")
            executable = True
        except Exception as e:
            execution_error = f"{type(e).__name__}: {e}"
            exec_value = None

    answer_exec_ok = False
    answer_exec_diff = None
    if executable and direct_val is not None:
        answer_exec_ok, answer_exec_diff = abs_error_le(direct_val, exec_value)
    execution_gold_ok = False
    execution_gold_diff = None
    if executable:
        execution_gold_ok, execution_gold_diff = abs_error_le(exec_value, gold_true)
    executed_5pct = bool(executable and executed_5pct_correct(gold_rounded, exec_value))
    executed_hp = bool(executable and execution_gold_ok)

    if not executable:
        outcome_hp = "unexecutable"
    elif direct_hp and executed_hp:
        outcome_hp = "unchanged_correct"
    elif (not direct_hp) and executed_hp:
        outcome_hp = "corrected"
    elif direct_hp and (not executed_hp):
        outcome_hp = "degraded"
    else:
        outcome_hp = "unchanged_wrong"
    if not executable:
        outcome_5pct = "unexecutable"
    elif direct_5pct and executed_5pct:
        outcome_5pct = "unchanged_correct"
    elif (not direct_5pct) and executed_5pct:
        outcome_5pct = "corrected"
    elif direct_5pct and (not executed_5pct):
        outcome_5pct = "degraded"
    else:
        outcome_5pct = "unchanged_wrong"

    return {
        "model": model_name, "model_key": model_key, "pair_id": pair["pair_id"], "operation": operation,
        "variant": variant, "question": pair["question"],
        "gold_answer_rounded": gold_rounded, "gold_answer_true": gold_true,
        "target_category": target_category, "non_target_category": non_target_category, "series": series,
        "raw_output": raw,
        "direct_answer_text": direct_text, "direct_answer_value": direct_val,
        "direct_5pct_correct": direct_5pct, "direct_highprec_correct": bool(direct_hp),
        "direct_highprec_abs_error": direct_abs_err,
        "evidence_parse_ok": bool(parse_ok), "evidence_parse_error": parse_err,
        "evidence_items_json": json.dumps(items, ensure_ascii=False),
        "strict_target_evidence": strict_target, "strict_non_target_evidence": strict_non_target,
        "both_operands_strict": both_operands_strict,
        "category_value_target": cat_value_target, "category_value_non_target": cat_value_non_target,
        "series_match_any": series_match_any, "series_match_all": series_match_all,
        "reliable_unit_available": reliable_unit_available, "expected_unit_raw": expected_unit_raw,
        "expected_unit_canonical": expected_unit_can, "model_units_canonical": json.dumps(model_units, ensure_ascii=False),
        "unit_match_any": unit_match_any, "unit_match_all": unit_match_all,
        "expression_text": expression_text, "expression_parse_ok": expression_parse_ok,
        "expression_parse_error": expression_parse_error, "expression_correct": expression_correct,
        "operands_correct": operands_correct,
        "executable": executable, "executed_value": exec_value, "execution_error": execution_error,
        "answer_matches_execution": bool(answer_exec_ok), "answer_execution_abs_diff": answer_exec_diff,
        "execution_matches_gold": bool(execution_gold_ok), "execution_gold_abs_diff": execution_gold_diff,
        "executed_5pct_correct": executed_5pct, "executed_highprec_correct": executed_hp,
        "outcome_highprec": outcome_hp, "outcome_5pct": outcome_5pct,
    }


def all_metric(rows, key):
    return metric(sum(1 for r in rows if r.get(key) is True), len(rows))


def output_metrics(rows):
    n = len(rows)
    def rate_metric(key):
        return all_metric(rows, key)
    d = {
        "n_outputs": n,
        "direct_answer_5pct": rate_metric("direct_5pct_correct"),
        "direct_answer_highprec": rate_metric("direct_highprec_correct"),
        "executed_answer_5pct": rate_metric("executed_5pct_correct"),
        "executed_answer_highprec": rate_metric("executed_highprec_correct"),
        "execution_coverage": metric(sum(1 for r in rows if r["executable"]), n),
        "unexecutable": metric(sum(1 for r in rows if not r["executable"]), n),
        "corrected_highprec": metric(sum(1 for r in rows if r["outcome_highprec"] == "corrected"), n),
        "degraded_highprec": metric(sum(1 for r in rows if r["outcome_highprec"] == "degraded"), n),
        "unchanged_correct_highprec": metric(sum(1 for r in rows if r["outcome_highprec"] == "unchanged_correct"), n),
        "unchanged_wrong_highprec": metric(sum(1 for r in rows if r["outcome_highprec"] == "unchanged_wrong"), n),
        "corrected_5pct": metric(sum(1 for r in rows if r["outcome_5pct"] == "corrected"), n),
        "degraded_5pct": metric(sum(1 for r in rows if r["outcome_5pct"] == "degraded"), n),
        "direct_correct_unexecutable_highprec": metric(sum(1 for r in rows if r["direct_highprec_correct"] and not r["executable"]), n),
        "evidence_parse_success": rate_metric("evidence_parse_ok"),
        "strict_target_evidence": rate_metric("strict_target_evidence"),
        "strict_non_target_evidence": rate_metric("strict_non_target_evidence"),
        "both_operands_strict": rate_metric("both_operands_strict"),
        "category_value_target": rate_metric("category_value_target"),
        "category_value_non_target": rate_metric("category_value_non_target"),
        "series_match_any": rate_metric("series_match_any"),
        "series_match_all": rate_metric("series_match_all"),
        "operands_correct": rate_metric("operands_correct"),
        "expression_parse_ok": rate_metric("expression_parse_ok"),
        "expression_correct": rate_metric("expression_correct"),
        "answer_matches_execution": rate_metric("answer_matches_execution"),
        "execution_matches_gold": rate_metric("execution_matches_gold"),
    }
    reliable = [r for r in rows if r["reliable_unit_available"]]
    d["reliable_unit_coverage"] = metric(len(reliable), n)
    d["unit_reliable_outputs"] = len(reliable)
    d["unit_match_any"] = metric(sum(1 for r in reliable if r["unit_match_any"] is True), len(reliable))
    d["unit_match_all"] = metric(sum(1 for r in reliable if r["unit_match_all"] is True), len(reliable))
    return d


def pair_metrics(orig, cf):
    return {
        "pair_id": orig["pair_id"], "model": orig["model"], "model_key": orig["model_key"],
        "operation": orig["operation"], "question": orig["question"],
        "original_answer_5pct": orig["direct_5pct_correct"], "counterfactual_answer_5pct": cf["direct_5pct_correct"],
        "paired_answer_5pct": bool(orig["direct_5pct_correct"] and cf["direct_5pct_correct"]),
        "original_answer_highprec": orig["direct_highprec_correct"], "counterfactual_answer_highprec": cf["direct_highprec_correct"],
        "paired_answer_highprec": bool(orig["direct_highprec_correct"] and cf["direct_highprec_correct"]),
        "strict_both_operands_original": orig["both_operands_strict"], "strict_both_operands_counterfactual": cf["both_operands_strict"],
        "strict_both_operands_paired": bool(orig["both_operands_strict"] and cf["both_operands_strict"]),
        "category_value_both_operands_original": bool(orig["category_value_target"] and orig["category_value_non_target"]),
        "category_value_both_operands_counterfactual": bool(cf["category_value_target"] and cf["category_value_non_target"]),
        "category_value_both_operands_paired": bool(orig["category_value_target"] and orig["category_value_non_target"] and cf["category_value_target"] and cf["category_value_non_target"]),
        "expression_correct_original": orig["expression_correct"], "expression_correct_counterfactual": cf["expression_correct"],
        "answer_matches_execution_original": orig["answer_matches_execution"], "answer_matches_execution_counterfactual": cf["answer_matches_execution"],
        "execution_matches_gold_original": orig["execution_matches_gold"], "execution_matches_gold_counterfactual": cf["execution_matches_gold"],
        "executable_original": orig["executable"], "executable_counterfactual": cf["executable"],
        "both_executable": bool(orig["executable"] and cf["executable"]),
        "direct_paired_highprec": bool(orig["direct_highprec_correct"] and cf["direct_highprec_correct"]),
        "executed_paired_highprec": bool(orig["executed_highprec_correct"] and cf["executed_highprec_correct"]),
        "executed_paired_5pct": bool(orig["executed_5pct_correct"] and cf["executed_5pct_correct"]),
        "original_outcome_highprec": orig["outcome_highprec"], "counterfactual_outcome_highprec": cf["outcome_highprec"],
        "original_raw_output": orig["raw_output"], "counterfactual_raw_output": cf["raw_output"],
    }


def summarize_group(outputs, pairs):
    orig_rows = [r for r in outputs if r["variant"] == "original"]
    cf_rows = [r for r in outputs if r["variant"] == "counterfactual"]
    return {
        "n_outputs": len(outputs), "n_pairs": len(pairs),
        "high_precision_answer_scoring": {
            "original_single": metric(sum(1 for r in orig_rows if r["direct_highprec_correct"]), len(orig_rows)),
            "counterfactual_single": metric(sum(1 for r in cf_rows if r["direct_highprec_correct"]), len(cf_rows)),
            "paired": metric(sum(1 for p in pairs if p["paired_answer_highprec"]), len(pairs)),
            "frozen_5pct_original_single": metric(sum(1 for r in orig_rows if r["direct_5pct_correct"]), len(orig_rows)),
            "frozen_5pct_counterfactual_single": metric(sum(1 for r in cf_rows if r["direct_5pct_correct"]), len(cf_rows)),
            "frozen_5pct_paired": metric(sum(1 for p in pairs if p["paired_answer_5pct"]), len(pairs)),
        },
        "evidence_decomposition": {
            "original": output_metrics(orig_rows),
            "counterfactual": output_metrics(cf_rows),
            "paired_both_operands_strict": metric(sum(1 for p in pairs if p["strict_both_operands_paired"]), len(pairs)),
            "paired_both_operands_category_value": metric(sum(1 for p in pairs if p["category_value_both_operands_paired"]), len(pairs)),
        },
        "arithmetic_diagnostics": {
            "original": output_metrics(orig_rows),
            "counterfactual": output_metrics(cf_rows),
        },
        "deterministic_execution": {
            "overall": output_metrics(outputs),
            "original": output_metrics(orig_rows),
            "counterfactual": output_metrics(cf_rows),
            "paired": {
                "executable_both": metric(sum(1 for p in pairs if p["both_executable"]), len(pairs)),
                "direct_paired_highprec": metric(sum(1 for p in pairs if p["direct_paired_highprec"]), len(pairs)),
                "executed_paired_highprec": metric(sum(1 for p in pairs if p["executed_paired_highprec"]), len(pairs)),
                "executed_paired_5pct": metric(sum(1 for p in pairs if p["executed_paired_5pct"]), len(pairs)),
            },
        },
    }


def flatten_summary(tree, path=()):
    rows = []
    if isinstance(tree, dict):
        if set(tree.keys()) == {"numerator", "denominator", "rate"}:
            rows.append({
                "metric_path": "/".join(path), "metric": path[-1] if path else "",
                "numerator": tree["numerator"], "denominator": tree["denominator"], "rate": tree["rate"],
            })
        else:
            for k, v in tree.items():
                if isinstance(v, dict):
                    rows.extend(flatten_summary(v, path + (str(k),)))
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def md_metric(m):
    if m is None:
        return "—"
    if m["rate"] is None:
        return f"undefined ({m['numerator']}/{m['denominator']})"
    return f"{m['rate'] * 100:.2f}% ({m['numerator']}/{m['denominator']})"


def short_raw(raw, limit=220):
    s = str(raw or "").replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "..."


def select_cases(outputs):
    specs = [
        ("high_precision_vs_5pct_disagreement", lambda r: r["direct_5pct_correct"] != r["direct_highprec_correct"]),
        ("category_value_correct_but_series_wrong", lambda r: r["category_value_target"] and not r["strict_target_evidence"]),
        ("expression_wrong_with_parseable_evidence", lambda r: r["evidence_parse_ok"] and r["expression_parse_ok"] and not r["expression_correct"]),
        ("answer_inconsistent_with_execution", lambda r: r["executable"] and not r["answer_matches_execution"]),
        ("execution_result_not_gold", lambda r: r["executable"] and not r["execution_matches_gold"]),
        ("execution_corrects_direct_answer", lambda r: r["outcome_highprec"] == "corrected"),
        ("execution_degrades_direct_answer", lambda r: r["outcome_highprec"] == "degraded"),
        ("unexecutable", lambda r: not r["executable"]),
        ("operands_wrong", lambda r: not r["operands_correct"]),
        ("reliable_unit_match_available", lambda r: r["reliable_unit_available"] and r["unit_match_any"] is True),
    ]
    sorted_rows = sorted(outputs, key=lambda r: (r["model_key"], r["pair_id"], r["variant"]))
    cases = []
    usage = {}
    for reason, pred in specs:
        cand = [r for r in sorted_rows if pred(r)]
        if cand:
            def usage_key(r):
                return (usage.get((r["model_key"], r["pair_id"], r["variant"]), 0), r["model_key"], r["pair_id"], r["variant"])
            r = sorted(cand, key=usage_key)[0]
            usage[(r["model_key"], r["pair_id"], r["variant"])] = usage.get((r["model_key"], r["pair_id"], r["variant"]), 0) + 1
            cases.append({
                "reason": reason, "model": r["model"], "model_key": r["model_key"], "pair_id": r["pair_id"],
                "variant": r["variant"], "operation": r["operation"], "question": r["question"],
                "gold_answer_rounded": r["gold_answer_rounded"], "gold_answer_true": r["gold_answer_true"],
                "direct_answer_text": r["direct_answer_text"], "direct_answer_value": r["direct_answer_value"],
                "direct_5pct_correct": r["direct_5pct_correct"], "direct_highprec_correct": r["direct_highprec_correct"],
                "direct_highprec_abs_error": r["direct_highprec_abs_error"],
                "strict_target_evidence": r["strict_target_evidence"], "strict_non_target_evidence": r["strict_non_target_evidence"],
                "both_operands_strict": r["both_operands_strict"],
                "category_value_target": r["category_value_target"], "series_match_any": r["series_match_any"],
                "reliable_unit_available": r["reliable_unit_available"], "unit_match_any": r["unit_match_any"],
                "operands_correct": r["operands_correct"],
                "expression_text": r["expression_text"], "expression_correct": r["expression_correct"],
                "executable": r["executable"], "execution_error": r["execution_error"],
                "executed_value": r["executed_value"],
                "answer_matches_execution": r["answer_matches_execution"],
                "execution_matches_gold": r["execution_matches_gold"],
                "outcome_highprec": r["outcome_highprec"], "raw_output": r["raw_output"],
            })
    return cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_jsonl(D6 / "counterfactual_manifest.jsonl")
    manifest_by = {r["pair_id"]: r for r in manifest}
    assert len(manifest) == 40
    protocol = json.loads((D6 / "d62_protocol.json").read_text())
    frozen_records = load_jsonl(FROZEN / "paired_records.jsonl")
    frozen_by = {(r["model_key"], r["pair_id"]): r for r in frozen_records}
    assert len(frozen_records) == 160

    all_outputs = []
    all_pairs = []
    per_model = {}
    for model in protocol["models"]:
        key = model["key"]
        name = model["name"]
        raw_rows = load_jsonl(ROOT / f"v5/predictions/d62_{key}/predictions.jsonl")
        assert len(raw_rows) == 80
        pred_by = {r["id"]: r for r in raw_rows}
        assert len(pred_by) == 80
        model_outputs = []
        model_pairs = []
        for pair in manifest:
            pid = pair["pair_id"]
            frow = frozen_by[(key, pid)]
            o_raw = (pred_by[f"{pid}__original"].get("raw_output") or "")
            c_raw = (pred_by[f"{pid}__counterfactual"].get("raw_output") or "")
            assert o_raw == (frow.get("original_raw_output") or "")
            assert c_raw == (frow.get("counterfactual_raw_output") or "")
            o = analyze_output(name, key, pair, "original", o_raw, frow)
            c = analyze_output(name, key, pair, "counterfactual", c_raw, frow)
            p = pair_metrics(o, c)
            model_outputs.extend([o, c])
            model_pairs.append(p)
        per_model[key] = (name, model_outputs, model_pairs)
        all_outputs.extend(model_outputs)
        all_pairs.extend(model_pairs)
    assert len(all_outputs) == 320 and len(all_pairs) == 160

    frozen_files = ["d62_summary.md", "summary.json", "model_summary.csv", "operation_summary.csv", "pair_errors.csv", "paired_records.jsonl"]
    input_checksums = {
        "counterfactual_manifest.jsonl": sha256_file(D6 / "counterfactual_manifest.jsonl"),
        "d62_protocol.json": sha256_file(D6 / "d62_protocol.json"),
        "d62_eval_manifest.jsonl": sha256_file(D6 / "d62_eval_manifest.jsonl"),
        "frozen_reports": {f: sha256_file(FROZEN / f) for f in frozen_files},
        "raw_predictions": {m["key"]: sha256_file(ROOT / f"v5/predictions/d62_{m['key']}/predictions.jsonl") for m in protocol["models"]},
    }
    reliable_units = []
    for pair in manifest:
        u = extract_reliable_unit(pair["series"])
        reliable_units.append({
            "pair_id": pair["pair_id"], "operation": pair["operation"], "series": pair["series"],
            "reliable_unit_available": u is not None, "expected_unit_raw": u,
            "expected_unit_canonical": canonical_unit(u) if u is not None else None,
        })
    summary = {
        "schema": "v5_d6_2_supplemental_diagnostics_v1",
        "frozen_commit": protocol["frozen_commit"],
        "input_checksums": input_checksums,
        "boundaries": {
            "inference_rerun": False, "retraining": False, "frozen_reports_overwritten": False,
            "scoring_protocol_modified": False, "checkpoint_modified": False,
            "final_tests_accessed": False,
        },
        "definitions": {
            "high_precision_answer": "direct model answer numeric value vs unrounded manifest original_answer_value/counterfactual_answer_value; absolute error <= 0.005000001 using Decimal",
            "frozen_5pct_answer": "frozen D6.2 direct answer score from v5/reports/d6/d62/paired_records.jsonl (same as frozen evaluator)",
            "paired": "both original and counterfactual images satisfy the stated condition; denominator 40 pairs",
            "strict_evidence": "frozen target/non-target evidence match: category + series + value (tolerance 1e-9*max(1,abs(gold)))",
            "category_value": "any parseable predicted evidence item has matching category and value; series and unit ignored",
            "series_match_any": "at least one parseable predicted evidence item has normalized series equal to gold series",
            "series_match_all": "all parseable predicted evidence items have normalized series equal to gold series",
            "unit_reliable": "series contains an explicit unit phrase in parentheses or after 'in' with known unit vocabulary; expected unit canonicalized",
            "unit_match_any": "reliable-unit subset only: at least one parseable predicted evidence item has canonical unit equal to expected canonical unit; parse failure/unexecutable item false",
            "both_operands_strict_paired": "strict target AND strict non-target evidence both correct on BOTH original and counterfactual outputs; denominator all 40 pairs",
            "expression_correct": "safe AST parse and semantic equivalence after mapping predicted evidence variables to target/non-target categories; expected sum=T+N, average=(T+N)/2, ratio=T/N, difference=abs(T-N) with actual-operand orientation (a-b accepted only when non-negative for the frozen target/non-target values); no value-based gold fallback",
            "answer_matches_execution": "executable model expression result vs direct model numeric answer abs error <= 0.005000001; non-executable is false and retained in denominator",
            "execution_matches_gold": "executable model expression result vs unrounded true gold abs error <= 0.005000001; non-executable is false and retained in denominator",
            "execution_coverage": "parseable model evidence + safe parseable model expression + evaluable with model evidence only; denominator all outputs",
            "corrected": "executable and direct answer incorrect (high precision primary) and executed answer correct",
            "degraded": "executable and direct answer correct and executed answer incorrect",
            "unexecutable": "evidence parse failed, expression parse failed, unknown variable, division by zero, or non-finite result; kept in all full denominators",
            "executed_answer": "value obtained by safely evaluating the model-generated expression using only model-generated evidence values; no gold fallback",
        },
        "reliable_unit_pairs": sum(1 for x in reliable_units if x["reliable_unit_available"]),
        "models": {},
    }
    for key, (name, outs, pairs) in per_model.items():
        by_op = {}
        for op in ["sum", "difference", "average", "ratio"]:
            by_op[op] = summarize_group([r for r in outs if r["operation"] == op], [p for p in pairs if p["operation"] == op])
        summary["models"][key] = {
            "name": name, "key": key, "metrics": summarize_group(outs, pairs), "by_operation": by_op,
        }
    (OUT / "supplement_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    summary_csv_rows = []
    by_op_csv_rows = []
    for key, (name, outs, pairs) in per_model.items():
        group = summary["models"][key]["metrics"]
        for row in flatten_summary(group):
            summary_csv_rows.append({"model": name, "model_key": key, "operation": "all", **row})
        for op in ["sum", "difference", "average", "ratio"]:
            for row in flatten_summary(summary["models"][key]["by_operation"][op]):
                by_op_csv_rows.append({"model": name, "model_key": key, "operation": op, **row})
    write_csv(OUT / "supplement_summary.csv", summary_csv_rows)
    write_csv(OUT / "supplement_by_operation.csv", by_op_csv_rows)
    write_csv(OUT / "supplement_per_output.csv", all_outputs)
    write_csv(OUT / "supplement_per_pair.csv", all_pairs)
    write_csv(OUT / "supplement_reliable_units.csv", reliable_units)
    cases = select_cases(all_outputs)
    write_csv(OUT / "supplement_cases.csv", cases)

    # Markdown report generated from actual computed results.
    L = []
    L += [
        "# D6.2 Supplemental Diagnostics Report", "",
        f"Frozen commit: `{summary['frozen_commit']}`; existing 320 predictions only; no retraining/re-inference; frozen D6.2 reports were not overwritten.", "",
        "## Inputs and boundaries", "",
        f"- Counterfactual manifest SHA256: `{input_checksums['counterfactual_manifest.jsonl']}`",
        f"- D6.2 protocol SHA256: `{input_checksums['d62_protocol.json']}`",
        f"- Eval manifest SHA256: `{input_checksums['d62_eval_manifest.jsonl']}`",
        f"- Frozen D6.2 paired records SHA256: `{input_checksums['frozen_reports']['paired_records.jsonl']}`",
        f"- Reliable explicit unit pair count: {summary['reliable_unit_pairs']}/40 (details in `supplement_reliable_units.csv`)",
        "- Final test sets were not accessed; checkpoints and frozen scoring were not modified.", "",
        "## 1. High-precision answer scoring", "",
        "`5%` = preserved frozen D6.2 answer score; `HP` = absolute error <= 0.005000001 against unrounded manifest answer value.", "",
        "| model | 5% Orig | 5% CF | 5% Paired | HP Orig | HP CF | HP Paired |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, (name, outs, pairs) in per_model.items():
        m = summary["models"][key]["metrics"]["high_precision_answer_scoring"]
        L.append(f"| {name} | {md_metric(m['frozen_5pct_original_single'])} | {md_metric(m['frozen_5pct_counterfactual_single'])} | {md_metric(m['frozen_5pct_paired'])} | {md_metric(m['original_single'])} | {md_metric(m['counterfactual_single'])} | {md_metric(m['paired'])} |")

    L += ["", "## 2. Evidence decomposition (original and counterfactual separately)", "",
          "Strict = category + series + value (frozen formal matching). Category+Value ignores series/unit. Series/Unit are field-level diagnostics, not replacements for formal strict metrics. Unit denominators are only outputs in the reliable-unit subset. Both-operands paired is full 40-pair denominator.", ""]
    for key, (name, outs, pairs) in per_model.items():
        ed = summary["models"][key]["metrics"]["evidence_decomposition"]
        o = ed["original"]; c = ed["counterfactual"]
        L += [f"### {name}", "",
              "| scope | Strict target | Strict non-target | Both operands strict | Category+Value target | Series match any | Series match all | Unit match any (reliable) | Unit match all (reliable) | Parse success |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, d in [("Original", o), ("Counterfactual", c)]:
            L.append(f"| {label} | {md_metric(d['strict_target_evidence'])} | {md_metric(d['strict_non_target_evidence'])} | {md_metric(d['both_operands_strict'])} | {md_metric(d['category_value_target'])} | {md_metric(d['series_match_any'])} | {md_metric(d['series_match_all'])} | {md_metric(d['unit_match_any'])} | {md_metric(d['unit_match_all'])} | {md_metric(d['evidence_parse_success'])} |")
        L.append(f"| Paired | — | — | {md_metric(ed['paired_both_operands_strict'])} | {md_metric(ed['paired_both_operands_category_value'])} | — | — | — | — | — |")
        L.append("")

    L += ["## 3. Arithmetic error diagnostics", "",
          "All denominators are 40 outputs per image variant; unexecutable/parse-failed outputs remain incorrect in the full denominator. `Operands` = both target and non-target strict evidence correct. `Expr` = safe-parsed expression semantically matches the required operation on mapped target/non-target variables. `Ans=Exec` = direct numeric answer equals executed model expression (abs <= 0.005000001). `Exec=Gold` = executed expression equals unrounded gold (abs <= 0.005000001).", "",
          "| model | variant | Operands correct | Expr parse OK | Expr correct | Ans=Exec | Exec=Gold | Executable |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, (name, outs, pairs) in per_model.items():
        ar = summary["models"][key]["metrics"]["arithmetic_diagnostics"]
        for label, v in [("Original", ar["original"]), ("Counterfactual", ar["counterfactual"])]:
            L.append(f"| {name} | {label} | {md_metric(v['operands_correct'])} | {md_metric(v['expression_parse_ok'])} | {md_metric(v['expression_correct'])} | {md_metric(v['answer_matches_execution'])} | {md_metric(v['execution_matches_gold'])} | {md_metric(v['execution_coverage'])} |")
    L += ["", "## 4. Deterministic expression execution comparison", "",
          "Safe AST whitelist parser (+ - * / parentheses, unary signs, numeric constants, abs); no Python `eval`; only model-generated evidence and expression are used. Unexecutable outputs remain in full denominators. Primary counts below use high-precision answer correctness; 5% counts and per-variant/paired scopes are in `supplement_summary.csv` and `supplement_summary.json`.", "",
          "| model | scope | Coverage | Direct 5% | Exec 5% | Direct HP | Exec HP | Corrected (HP) | Degraded (HP) | Unexecutable |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, (name, outs, pairs) in per_model.items():
        de = summary["models"][key]["metrics"]["deterministic_execution"]
        for label, v in [("All 80", de["overall"]), ("Original 40", de["original"]), ("Counterfactual 40", de["counterfactual"])]:
            L.append(f"| {name} | {label} | {md_metric(v['execution_coverage'])} | {md_metric(v['direct_answer_5pct'])} | {md_metric(v['executed_answer_5pct'])} | {md_metric(v['direct_answer_highprec'])} | {md_metric(v['executed_answer_highprec'])} | {md_metric(v['corrected_highprec'])} | {md_metric(v['degraded_highprec'])} | {md_metric(v['unexecutable'])} |")
    L += ["", "Paired execution checks (denominator 40 pairs; both images):", ""]
    for key, (name, outs, pairs) in per_model.items():
        de = summary["models"][key]["metrics"]["deterministic_execution"]["paired"]
        L.append(f"- {name}: executable both {md_metric(de['executable_both'])}; direct paired HP {md_metric(de['direct_paired_highprec'])}; executed paired HP {md_metric(de['executed_paired_highprec'])}; executed paired 5% {md_metric(de['executed_paired_5pct'])}")
    L += ["", "## 5. By-operation results", "",
          "Full per-operation metrics in `supplement_by_operation.csv`; key summary below (O=original, CF=counterfactual, Pair=paired, HP=high precision).", ""]
    for key, (name, outs, pairs) in per_model.items():
        L += [f"### {name}", "",
              "| op | HP O | HP CF | HP Pair | Both strict Pair | Expr O | Expr CF | Ans=Exec O | Ans=Exec CF | Exec=Gold O | Exec=Gold CF | Coverage | Direct HP | Exec HP | Corr | Degr | Unexec |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for op in ["sum", "difference", "average", "ratio"]:
            g = summary["models"][key]["by_operation"][op]
            hp = g["high_precision_answer_scoring"]; ev = g["evidence_decomposition"]; ar = g["arithmetic_diagnostics"]; ex = g["deterministic_execution"]["overall"]
            ao = ar["original"]; ac = ar["counterfactual"]
            L.append(f"| {op} | {md_metric(hp['original_single'])} | {md_metric(hp['counterfactual_single'])} | {md_metric(hp['paired'])} | {md_metric(ev['paired_both_operands_strict'])} | {md_metric(ao['expression_correct'])} | {md_metric(ac['expression_correct'])} | {md_metric(ao['answer_matches_execution'])} | {md_metric(ac['answer_matches_execution'])} | {md_metric(ao['execution_matches_gold'])} | {md_metric(ac['execution_matches_gold'])} | {md_metric(ex['execution_coverage'])} | {md_metric(ex['direct_answer_highprec'])} | {md_metric(ex['executed_answer_highprec'])} | {md_metric(ex['corrected_highprec'])} | {md_metric(ex['degraded_highprec'])} | {md_metric(ex['unexecutable'])} |")
        L.append("")

    L += ["## 6. Representative error/behavior cases", "",
          "Selected deterministically from actual per-output rows (full cases with raw outputs in `supplement_cases.csv`).", "",
          "| reason | model | pair_id | variant | op | direct_hp | strict_target | expr_correct | executable | executed_value | exec=gold | outcome_hp |", 
          "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for c in cases:
        L.append(f"| {c['reason']} | {c['model']} | {c['pair_id']} | {c['variant']} | {c['operation']} | {c['direct_highprec_correct']} | {c['strict_target_evidence']} | {c['expression_correct']} | {c['executable']} | {c['executed_value']} | {c['execution_matches_gold']} | {c['outcome_highprec']} |")
    L += ["", "Case raw output snippets:", ""]
    for c in cases:
        L.append(f"- **{c['reason']}** — {c['model']} / {c['pair_id']} / {c['variant']} ({c['operation']}), direct answer `{c['direct_answer_text']}`, gold `{c['gold_answer_rounded']}` (true `{c['gold_answer_true']}`), expression `{c['expression_text']}`: `{short_raw(c['raw_output'])}`")
    L += ["", "## Definitions and files", "",
          "- High-precision threshold: `0.005000001` absolute error against unrounded manifest answer value (`Decimal`), not rounded gold string.",
          "- Frozen 5% relaxed flags are taken from preserved D6.2 `paired_records.jsonl`; the original D6.2 reports were not overwritten.",
          "- Strict evidence = category + series + value with tolerance `1e-9*max(1,abs(gold))`, target and non-target separately; category+value ignores series/unit; series/unit are diagnostics only and are NOT substitutions for formal strict metrics.",
          "- Unit subset: explicit series unit labels extracted from parentheses `(in ...)` or `in ...` containing known unit words (`thousand/million/billion/euro/dollar/yen/metric ton/barrel per day`); canonicalized singular/currency/scale aliases; `unit_match_any` and `unit_match_all` both reported, denominator only reliable-subset outputs.",
          "- Both operands strictly correct paired: strict target and strict non-target correct on both original and counterfactual images, denominator all 40 pairs.",
          "- Expression correctness uses safe AST parsing (`+ - * /`, unary signs, numeric constants, parentheses, `abs` only; no `eval`) and semantic checks after mapping predicted variables to target/non-target categories; sum/average/ratio are checked on positive symbol-free test points, while difference checks actual frozen target/non-target orientation so non-negative `a-b`/`b-a` or either `abs(...)` form can be correct.",
          "- Executed answer uses only model-generated evidence values and expression; no gold completion/fallback. Unexecutable outputs are retained in all full denominators.",
          "- Exact metric paths and numerators/denominators are in `supplement_summary.csv` (all models) and `supplement_by_operation.csv`; full per-output and per-pair diagnostics are in `supplement_per_output.csv` and `supplement_per_pair.csv`.", ""]
    (OUT / "supplement_report.md").write_text("\n".join(L).rstrip("\n") + "\n")
    print(json.dumps({"out": str(OUT), "outputs": len(all_outputs), "pairs": len(all_pairs), "cases": len(cases), "all_cases": cases}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
