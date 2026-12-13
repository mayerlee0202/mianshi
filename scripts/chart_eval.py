#!/usr/bin/env python3
import ast
import re

from scoring import answer_correct, parse_value

TAG_RE = re.compile(r"<([a-zA-Z_]+)>(.*?)</\1>", flags=re.S)
UNIT_ALIASES = {
    "": "",
    "1": "",
    "none": "",
    "unitless": "",
    "dimensionless": "",
    "%": "percent",
    "percent": "percent",
    "percentage": "percent",
    "pp": "pp",
    "percentage point": "pp",
    "percentage points": "pp",
    "k": "thousand",
    "thousand": "thousand",
    "m": "million",
    "million": "million",
    "b": "billion",
    "g": "billion",
    "billion": "billion",
    "usd": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "$": "usd",
}


def norm_text(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def norm_entity(s):
    return norm_text(s)


def norm_unit(unit):
    return UNIT_ALIASES.get(norm_text(unit), norm_text(unit))


def get_tag(text, name):
    if not isinstance(text, str):
        return None
    m = re.search(f"<{name}>(.*?)</{name}>", text, flags=re.S | re.I)
    return m.group(1).strip() if m else None


def parse_evidence(text):
    if not text:
        return []
    content = get_tag(text, "evidence")
    if content is None:
        content = text
    content = content.strip()
    if not content:
        return []
    items = []
    for part in re.split(r";\s*", content):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"missing variable assignment: {part!r}")
        var, rest = part.split("=", 1)
        var = var.strip().lower()
        if "|" in rest:
            fields = [x.strip() for x in rest.split("|")]
            if len(fields) != 4:
                raise ValueError(f"bad pipe evidence: {part!r}")
            category, series, value, unit = fields
        else:
            fields = [x.strip() for x in rest.split(",")]
            if len(fields) != 4:
                raise ValueError(f"bad comma evidence: {part!r}")
            series, category, value, unit = fields
        items.append({
            "var": var,
            "category": category,
            "series": series,
            "value": float(value),
            "unit": norm_unit(unit),
        })
    return items


def _node_value(node, env):
    if isinstance(node, ast.Expression):
        return _node_value(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown variable: {node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _node_value(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
    if isinstance(node, ast.BinOp):
        left = _node_value(node.left, env)
        right = _node_value(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1:
            return abs(_node_value(node.args[0], env))
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


def parse_expression(expr):
    tree = ast.parse(str(expr), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
                                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd,
                                 ast.Load, ast.Call)):
            raise ValueError(f"disallowed expression node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "abs"):
                raise ValueError("only abs() is allowed")
    return tree


def execute_expression(expr, evidence):
    env = {e["var"]: e["value"] for e in evidence}
    return _node_value(parse_expression(expr), env)


def infer_operation(expr):
    if not expr:
        return None
    tree = parse_expression(expr)
    body = tree.body
    if isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == "abs":
        if body.args and isinstance(body.args[0], ast.BinOp) and isinstance(body.args[0].op, ast.Sub):
            return "difference"
    if isinstance(body, ast.BinOp):
        if isinstance(body.op, ast.Sub):
            return "difference"
        if isinstance(body.op, ast.Add):
            return "sum"
        if isinstance(body.op, ast.Div):
            if isinstance(body.left, ast.BinOp) and isinstance(body.left.op, ast.Add):
                right = body.right
                if isinstance(right, ast.Constant) and float(right.value) == 2.0:
                    return "average"
            return "ratio"
    return None


def norm_expr(expr):
    return re.sub(r"\s+", "", str(expr or "").lower())


def evidence_f1(pred_evidence, gold_evidence):
    if not pred_evidence or not gold_evidence:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": len(pred_evidence), "fn": len(gold_evidence)}
    gold_by_key = {}
    for g in gold_evidence:
        gold_by_key.setdefault((norm_entity(g["category"]), norm_entity(g["series"])), []).append(g)
    used = set()
    tp = 0
    for p in pred_evidence:
        key = (norm_entity(p["category"]), norm_entity(p["series"]))
        for i, g in enumerate(gold_by_key.get(key, [])):
            if (key, i) in used:
                continue
            if abs(p["value"] - g["value"]) <= 1e-9 * max(1.0, abs(g["value"])) and norm_unit(p["unit"]) == norm_unit(g["unit"]):
                tp += 1
                used.add((key, i))
                break
    fp = len(pred_evidence) - tp
    fn = len(gold_evidence) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _gold_value(row):
    if "answer_value" in row:
        return float(row["answer_value"])
    parsed = parse_value(row.get("answer", ""))
    return parsed["value"] if parsed else None


def _execution_matches(value, gold_value, operation):
    if value is None or gold_value is None:
        return False
    if operation == "difference":
        value = abs(value)
    return abs(value - gold_value) <= 0.05 * max(1.0, abs(gold_value))


def evaluate(pred_text, gold_row, require_evidence=True, require_expression=True):
    pred_answer = get_tag(pred_text, "answer")
    pred_evidence_text = get_tag(pred_text, "evidence")
    pred_expression = get_tag(pred_text, "expression")
    format_ok = pred_answer is not None
    evidence_ok = True
    expression_ok = True
    pred_evidence = []
    try:
        pred_evidence = parse_evidence(pred_evidence_text) if pred_evidence_text is not None else []
    except Exception:
        evidence_ok = False
    try:
        if pred_expression:
            parse_expression(pred_expression)
    except Exception:
        expression_ok = False
    if require_evidence and (not pred_evidence_text or not evidence_ok):
        format_ok = False
    if require_expression and (not pred_expression or not expression_ok):
        format_ok = False
    gold_evidence = gold_row.get("evidence", [])
    gold_expression = gold_row.get("expression", "")
    gold_operation = gold_row.get("operation")
    answer_ok = bool(pred_answer is not None and answer_correct(gold_row.get("answer", ""), pred_answer))
    f1 = evidence_f1(pred_evidence, gold_evidence)
    pred_operation = infer_operation(pred_expression) if pred_expression and expression_ok else None
    operation_ok = bool(pred_operation == gold_operation)
    expression_exact = bool(pred_expression and norm_expr(pred_expression) == norm_expr(gold_expression))
    gold_value = _gold_value(gold_row)
    execution_ok = False
    consistency_ok = False
    if pred_expression and expression_ok and pred_evidence:
        try:
            executed = execute_expression(pred_expression, pred_evidence)
            execution_ok = _execution_matches(executed, gold_value, gold_operation)
            if pred_answer is not None:
                consistency_ok = _execution_matches(executed, parse_value(pred_answer)["value"] if parse_value(pred_answer) else None, gold_operation)
        except Exception:
            pass
    return {
        "answer_accuracy": answer_ok,
        "evidence_precision": f1["precision"],
        "evidence_recall": f1["recall"],
        "evidence_f1": f1["f1"],
        "operation_accuracy": operation_ok,
        "expression_exact_match": expression_exact,
        "execution_accuracy": execution_ok,
        "execution_consistency": consistency_ok,
        "format_validity": bool(format_ok),
        "pred_operation": pred_operation,
    }
