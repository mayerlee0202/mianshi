#!/usr/bin/env python3
"""D6.3 frozen deterministic execution and failure-fallback policy.

The policy consumes only a model raw output. It never receives gold answers,
tables, or inference callbacks. Execution uses model-generated evidence values
and a safe AST whitelist expression evaluator (+ - * /, unary signs, numeric
constants, parentheses, abs). No Python eval is used.

Fallback policy:
  1. If evidence + expression parse safely and evaluate to a finite number:
     return structured execution numeric answer.
  2. Otherwise, use the model direct <answer> text verbatim if present.
  3. Otherwise return an explicit no_answer result.
"""
import ast
import math
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from chart_eval import get_tag, parse_bare_answer, parse_evidence  # noqa: E402

POLICY_VERSION = "v5_d63_execution_policy_v2"
POLICY_SCHEMA = POLICY_VERSION
MAX_EXPRESSION_CHARS = 512
MAX_AST_NODES = 128


class SafeExpressionError(ValueError):
    pass


def validate_expression_node(node):
    if isinstance(node, ast.Expression):
        validate_expression_node(node.body)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise SafeExpressionError("non_numeric_constant")
        if not math.isfinite(float(node.value)):
            raise SafeExpressionError("non_finite_constant")
        return
    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load) or not node.id:
            raise SafeExpressionError("invalid_variable")
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        validate_expression_node(node.operand)
        return
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        validate_expression_node(node.left)
        validate_expression_node(node.right)
        return
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1 and not node.keywords):
            raise SafeExpressionError("unsupported_function_or_call")
        validate_expression_node(node.args[0])
        return
    raise SafeExpressionError(f"disallowed_node:{type(node).__name__}")


def parse_safe_expression(expr_text):
    text = str(expr_text or "").strip()
    if not text:
        raise SafeExpressionError("empty_expression")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise SafeExpressionError("expression_too_long")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise SafeExpressionError(f"syntax_error:{e.msg}")
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise SafeExpressionError("expression_too_complex")
    validate_expression_node(tree)
    return tree


def evaluate_expression(tree, env):
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise SafeExpressionError(f"undefined_variable:{node.id}")
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            v = visit(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Add):
                out = left + right
            elif isinstance(node.op, ast.Sub):
                out = left - right
            elif isinstance(node.op, ast.Mult):
                out = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise SafeExpressionError("division_by_zero")
                out = left / right
            else:
                raise SafeExpressionError("unsupported_binary_op")
            if not math.isfinite(out):
                raise SafeExpressionError("non_finite_result")
            return out
        if isinstance(node, ast.Call):
            return abs(visit(node.args[0]))
        raise SafeExpressionError(f"disallowed_eval_node:{type(node).__name__}")
    result = visit(tree)
    if not math.isfinite(result):
        raise SafeExpressionError("non_finite_result")
    return float(result)


def format_numeric_answer(value):
    if not math.isfinite(float(value)):
        raise SafeExpressionError("non_finite_answer")
    s = format(Decimal(str(float(value))), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("", "-0"):
        s = "0"
    return s


def expression_variables(node):
    if isinstance(node, ast.Expression):
        return expression_variables(node.body)
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.UnaryOp):
        return expression_variables(node.operand)
    if isinstance(node, ast.BinOp):
        return expression_variables(node.left) | expression_variables(node.right)
    if isinstance(node, ast.Call):
        return expression_variables(node.args[0])
    return set()


def extract_direct_answer(raw_output):
    tag = get_tag(raw_output or "", "answer")
    if tag is not None and str(tag).strip():
        return str(tag).strip()
    bare = parse_bare_answer(raw_output or "")
    return bare or ""


def execute_structured_output(raw_output):
    """Execute only model-generated evidence and expression; returns status dict."""
    evidence_tag = get_tag(raw_output or "", "evidence")
    expression_tag = get_tag(raw_output or "", "expression")
    expression_text = expression_tag.strip() if expression_tag is not None else ""
    if evidence_tag is None:
        return {"executable": False, "value": None, "error": "missing_evidence_tag", "evidence_count": 0, "expression": expression_text}
    try:
        evidence = parse_evidence(evidence_tag, allow_empty=False)
    except Exception as e:
        return {"executable": False, "value": None, "error": f"evidence_parse_failed:{type(e).__name__}:{e}", "evidence_count": 0, "expression": expression_text}
    if not evidence:
        return {"executable": False, "value": None, "error": "empty_evidence", "evidence_count": 0, "expression": expression_text}
    for it in evidence:
        try:
            val = float(it.get("value"))
        except Exception:
            return {"executable": False, "value": None, "error": f"non_numeric_evidence_value:{it.get('var')}", "evidence_count": len(evidence), "expression": expression_text}
        if not math.isfinite(val):
            return {"executable": False, "value": None, "error": f"non_finite_evidence_value:{it.get('var')}", "evidence_count": len(evidence), "expression": expression_text}
    if expression_tag is None or not expression_text:
        return {"executable": False, "value": None, "error": "missing_expression_tag", "evidence_count": len(evidence), "expression": expression_text}
    try:
        tree = parse_safe_expression(expression_text)
        env = {it["var"]: float(it["value"]) for it in evidence}
        names = expression_variables(tree)
        if not names:
            raise SafeExpressionError("expression_has_no_evidence_variable")
        unknown = sorted(n for n in names if n not in env)
        if unknown:
            raise SafeExpressionError(f"undefined_variable:{unknown[0]}")
        if not (names & set(env)):
            raise SafeExpressionError("expression_has_no_evidence_variable")
        value = evaluate_expression(tree, env)
        if not math.isfinite(value):
            raise SafeExpressionError("non_finite_result")
    except Exception as e:
        return {"executable": False, "value": None, "error": f"expression_failed:{type(e).__name__}:{e}", "evidence_count": len(evidence), "expression": expression_text}
    return {"executable": True, "value": float(value), "error": None, "evidence_count": len(evidence), "expression": expression_text}


def resolve_final_answer(raw_output):
    """Apply the frozen D6.3 policy to one raw model output (no gold input)."""
    direct = extract_direct_answer(raw_output)
    ex = execute_structured_output(raw_output)
    if ex["executable"]:
        return {
            "schema": POLICY_SCHEMA,
            "mode": "structured_execution",
            "answer": format_numeric_answer(ex["value"]),
            "direct_answer": direct,
            "value": ex["value"],
            "fallback_used": False,
            "fallback_reason": None,
            "execution_error": None,
            "evidence_count": ex["evidence_count"],
            "expression": ex["expression"],
        }
    if direct:
        return {
            "schema": POLICY_SCHEMA,
            "mode": "direct_fallback",
            "answer": direct,
            "direct_answer": direct,
            "value": None,
            "fallback_used": True,
            "fallback_reason": ex["error"],
            "execution_error": ex["error"],
            "evidence_count": ex["evidence_count"],
            "expression": ex["expression"],
        }
    return {
        "schema": POLICY_SCHEMA,
        "mode": "no_answer",
        "answer": "",
        "direct_answer": "",
        "value": None,
        "fallback_used": True,
        "fallback_reason": ex["error"] + ";no_direct_answer",
        "execution_error": ex["error"],
        "evidence_count": ex["evidence_count"],
        "expression": ex["expression"],
    }
