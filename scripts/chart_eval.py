#!/usr/bin/env python3
import ast
import re

from scoring import answer_correct, parse_value, unit_aware_correct

TAG_RE = re.compile(r"<([a-zA-Z_]+)>(.*?)</\1>", flags=re.S)
UNIT_ALIASES = {
    "": "", "1": "", "none": "", "unitless": "", "dimensionless": "",
    "%": "percent", "percent": "percent", "percentage": "percent",
    "pp": "pp", "percentage point": "pp", "percentage points": "pp",
    "k": "thousand", "thousand": "thousand",
    "m": "million", "million": "million",
    "b": "billion", "g": "billion", "billion": "billion",
    "usd": "usd", "dollar": "usd", "dollars": "usd", "$": "usd",
}
NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def norm_text(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def norm_unit(unit):
    return UNIT_ALIASES.get(norm_text(unit), norm_text(unit))


def get_tag(text, name):
    if not isinstance(text, str):
        return None
    m = re.search(f"<{name}>(.*?)</{name}>", text, flags=re.S | re.I)
    return m.group(1).strip() if m else None


def parse_evidence(text, allow_empty=True):
    if text is None:
        return []
    content = get_tag(text, "evidence")
    if content is None:
        content = text
    content = content.strip()
    if not content:
        if allow_empty:
            return []
        raise ValueError("empty evidence")
    items = []
    seen = set()
    for part in re.split(r";\s*", content):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"missing variable assignment: {part!r}")
        var, rest = part.split("=", 1)
        var = var.strip().lower()
        if not var:
            raise ValueError("empty variable name")
        if var in seen:
            raise ValueError(f"duplicate variable: {var}")
        seen.add(var)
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
            "var": var, "category": category, "series": series,
            "value": float(value), "unit": norm_unit(unit),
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


def parse_expression(expr, allowed_vars=None):
    if expr is None or not str(expr).strip():
        return None
    tree = ast.parse(str(expr), mode="eval")
    function_names = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
                                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd,
                                 ast.Load, ast.Call)):
            raise ValueError(f"disallowed expression node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "abs"):
                raise ValueError("only abs() is allowed")
        if isinstance(node, ast.Name) and id(node) not in function_names and allowed_vars is not None and node.id not in allowed_vars:
            raise ValueError(f"undefined variable: {node.id}")
    return tree


def execute_expression(expr, evidence):
    env = {e["var"]: e["value"] for e in evidence}
    tree = parse_expression(expr, allowed_vars=set(env))
    if tree is None:
        raise ValueError("empty expression")
    return _node_value(tree, env)


def infer_operation(expr):
    if expr is None or not str(expr).strip():
        return None
    body = parse_expression(expr).body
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
                if isinstance(body.right, ast.Constant) and float(body.right.value) == 2.0:
                    return "average"
            return "ratio"
    return None


def is_abs_expr(expr):
    if not expr:
        return False
    body = parse_expression(expr).body
    return isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == "abs"


def norm_expr(expr):
    return re.sub(r"\s+", "", str(expr or "").lower())


def expr_var_counts(expr):
    if not expr:
        return {}
    tree = parse_expression(expr)
    function_names = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    counts = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in function_names:
            counts[node.id] = counts.get(node.id, 0) + 1
    return counts


def _canonical_node(node):
    if isinstance(node, ast.Expression):
        return _canonical_node(node.body)
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return f"({sign}{_canonical_node(node.operand)})"
    if isinstance(node, ast.BinOp):
        left = _canonical_node(node.left)
        right = _canonical_node(node.right)
        if isinstance(node.op, ast.Add):
            terms = []
            for side in (node.left, node.right):
                if isinstance(side, ast.BinOp) and isinstance(side.op, ast.Add):
                    terms.extend([_canonical_node(side.left), _canonical_node(side.right)])
                else:
                    terms.append(_canonical_node(side))
            return "(" + "+".join(sorted(terms)) + ")"
        op = {ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(node.op))
        return f"({left}{op}{right})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs":
        return f"abs({_canonical_node(node.args[0])})"
    raise ValueError(f"unsupported canonical node: {type(node).__name__}")


def canonical_expr(expr):
    if expr is None or not str(expr).strip():
        return ""
    return _canonical_node(parse_expression(expr))


def remap_expression(expr, mapping):
    tree = parse_expression(expr)
    if tree is None:
        return ""
    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id=mapping.get(node.id, node.id), ctx=node.ctx), node)
    tree = Rename().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def align_evidence(pred_evidence, gold_evidence):
    gold_by_key = {}
    for g in gold_evidence:
        gold_by_key.setdefault((norm_text(g["category"]), norm_text(g["series"])), []).append(g)
    used = set()
    mapping = {}
    pairs = []
    for p in pred_evidence:
        key = (norm_text(p["category"]), norm_text(p["series"]))
        for i, g in enumerate(gold_by_key.get(key, [])):
            if (key, i) in used:
                continue
            mapping[p["var"]] = g["id"]
            pairs.append((p, g))
            used.add((key, i))
            break
    return mapping, pairs


def evidence_f1(pred_evidence, gold_evidence):
    if not pred_evidence or not gold_evidence:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": len(pred_evidence), "fn": len(gold_evidence)}
    _, pairs = align_evidence(pred_evidence, gold_evidence)
    tp = 0
    for p, g in pairs:
        if abs(p["value"] - g["value"]) <= 1e-9 * max(1.0, abs(g["value"])) and norm_unit(p["unit"]) == norm_unit(g["unit"]):
            tp += 1
    fp = len(pred_evidence) - tp
    fn = len(gold_evidence) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def display_tolerance(text):
    s = str(text or "")
    m = None
    for m in NUM_RE.finditer(s):
        pass
    if m is None:
        return 1e-9
    token = m.group(0).replace(",", "")
    if "." in token:
        d = len(token.split(".")[1])
        return 0.5 * (10 ** -d) + 1e-9
    return 0.5 + 1e-9


def _gold_value(row):
    if "answer_value" in row:
        return float(row["answer_value"])
    parsed = parse_value(row.get("answer", ""))
    return parsed["value"] if parsed else None


def _gold_absolute(row):
    return is_abs_expr(row.get("expression", ""))


def direction_aware_operation(pred_expr, gold_expr, mapping, gold_operation, gold_evidence=None):
    if not pred_expr or not gold_expr:
        return False
    remapped = remap_expression(pred_expr, mapping)
    pred_op = infer_operation(remapped)
    gold_op = infer_operation(gold_expr) or gold_operation
    if pred_op != gold_op:
        return False
    if expr_var_counts(remapped) != expr_var_counts(gold_expr):
        return False
    pred_canon = canonical_expr(remapped)
    gold_canon = canonical_expr(gold_expr)
    if gold_op in ("sum", "average"):
        return pred_canon == gold_canon
    if gold_op == "ratio":
        return pred_canon == gold_canon
    if gold_op == "difference":
        gold_abs = is_abs_expr(gold_expr)
        pred_abs = is_abs_expr(remapped)
        if gold_abs:
            if pred_abs:
                return True
            if gold_evidence:
                env = {g["id"]: g["value"] for g in gold_evidence}
                try:
                    return _node_value(parse_expression(remapped), env) >= -1e-9
                except Exception:
                    return False
            return False
        if pred_abs:
            if gold_evidence:
                env = {g["id"]: g["value"] for g in gold_evidence}
                try:
                    return _node_value(parse_expression(gold_expr), env) >= -1e-9
                except Exception:
                    return False
            return False
        return pred_canon == gold_canon
    return False


def _format_check(pred_text, prompt, pred_evidence, pred_expression, evidence_error, expression_error, is_synthetic):
    answer = get_tag(pred_text, "answer")
    evidence_tag = get_tag(pred_text, "evidence")
    expression_tag = get_tag(pred_text, "expression")
    if answer is None or not str(answer).strip():
        return False
    if evidence_error or expression_error:
        return False
    if prompt == "P0":
        return evidence_tag is None and expression_tag is None
    if not is_synthetic:
        return True
    if prompt == "P1":
        return evidence_tag is not None and bool(evidence_tag.strip()) and expression_tag is None
    if prompt == "P2":
        return evidence_tag is not None and bool(evidence_tag.strip()) and expression_tag is not None and bool(expression_tag.strip())
    return False


def parse_bare_answer(text):
    s = str(text or "").strip()
    if not s or "<" in s or ">" in s or "\n" in s:
        return None
    s = s.strip("\"'`").rstrip(".").strip()
    if not s or len(s) > 60 or len(s.split()) > 6:
        return None
    if re.search(r"(?i)\b(the|answer|because|therefore|chart|value|is|are|was|were)\b", s):
        return None
    if len(NUM_RE.findall(s)) > 1:
        return None
    return s


def evaluate(pred_text, gold_row, prompt="P2"):
    pred_answer = get_tag(pred_text, "answer")
    pred_evidence_text = get_tag(pred_text, "evidence")
    pred_expression = get_tag(pred_text, "expression")
    evidence_error = False
    expression_error = False
    pred_evidence = []
    try:
        pred_evidence = parse_evidence(pred_evidence_text, allow_empty=True) if pred_evidence_text is not None else []
    except Exception:
        evidence_error = True
    try:
        if pred_expression is not None and pred_expression.strip():
            parse_expression(pred_expression, allowed_vars={e["var"] for e in pred_evidence})
    except Exception:
        expression_error = True
    gold_evidence = gold_row.get("evidence")
    gold_expression = gold_row.get("expression")
    source = str(gold_row.get("source", "")).lower()
    is_synthetic = source.startswith("synthetic") or bool(gold_evidence)
    format_ok = _format_check(pred_text, prompt, pred_evidence, pred_expression, evidence_error, expression_error, is_synthetic)
    has_process = bool(gold_evidence) and bool(gold_expression)
    answer_tag_valid = bool(pred_answer is not None and str(pred_answer).strip())
    strict_answer_ok = bool(answer_tag_valid and answer_correct(gold_row.get("answer", ""), pred_answer))
    bare = None if answer_tag_valid else parse_bare_answer(pred_text)
    answer_for_content = pred_answer if answer_tag_valid else bare
    content_answer_ok = bool(answer_for_content and answer_correct(gold_row.get("answer", ""), answer_for_content))
    answer_fallback = bool(not answer_tag_valid and bare is not None)
    answer_ok = strict_answer_ok
    unit_ok, unit_note, unit_review = unit_aware_correct(gold_row.get("answer", ""), answer_for_content or "", gold_row.get("question", ""))
    if not has_process or prompt == "P0":
        return {
            "answer_accuracy": answer_ok,
            "strict_answer_accuracy": strict_answer_ok,
            "content_answer_accuracy": content_answer_ok,
            "answer_tag_valid": answer_tag_valid,
            "answer_fallback": answer_fallback,
            "unit_aware_accuracy": bool(unit_ok),
            "unit_note": unit_note,
            "evidence_f1": None,
            "operation_type_accuracy": None,
            "direction_aware_operation_accuracy": None,
            "expression_exact_match": None,
            "execution_accuracy": None,
            "execution_consistency": None,
            "format_validity": bool(format_ok),
            "pred_operation": None,
        }
    f1 = evidence_f1(pred_evidence, gold_evidence)
    if prompt == "P1":
        return {
            "answer_accuracy": answer_ok,
            "strict_answer_accuracy": strict_answer_ok,
            "content_answer_accuracy": content_answer_ok,
            "answer_tag_valid": answer_tag_valid,
            "answer_fallback": answer_fallback,
            "unit_aware_accuracy": bool(unit_ok),
            "unit_note": unit_note,
            "evidence_f1": f1["f1"],
            "operation_type_accuracy": None,
            "direction_aware_operation_accuracy": None,
            "expression_exact_match": None,
            "execution_accuracy": None,
            "execution_consistency": None,
            "format_validity": bool(format_ok),
            "pred_operation": None,
        }
    mapping, _ = align_evidence(pred_evidence, gold_evidence)
    pred_op = infer_operation(pred_expression) if pred_expression and not expression_error else None
    gold_op = gold_row.get("operation") or infer_operation(gold_expression)
    operation_type_ok = bool(pred_op == gold_op)
    direction_ok = (
        direction_aware_operation(pred_expression, gold_expression, mapping, gold_op, gold_evidence)
        and len(mapping) == len(pred_evidence)
    ) if pred_expression and not expression_error else False
    expression_exact = bool(pred_expression and norm_expr(pred_expression) == norm_expr(gold_expression))
    gold_value = _gold_value(gold_row)
    execution_ok = False
    consistency_ok = False
    if pred_expression and not expression_error and pred_evidence:
        try:
            executed = execute_expression(pred_expression, pred_evidence)
            compare_value = abs(executed) if _gold_absolute(gold_row) else executed
            execution_ok = abs(compare_value - gold_value) <= display_tolerance(gold_row.get("answer", ""))
            if pred_answer is not None:
                pred_value = parse_value(pred_answer)
                if pred_value is not None:
                    consistency_ok = abs(executed - pred_value["value"]) <= display_tolerance(gold_row.get("answer", ""))
        except Exception:
            pass
    return {
        "answer_accuracy": answer_ok,
        "strict_answer_accuracy": strict_answer_ok,
        "content_answer_accuracy": content_answer_ok,
        "answer_tag_valid": answer_tag_valid,
        "answer_fallback": answer_fallback,
        "unit_aware_accuracy": bool(unit_ok),
        "unit_note": unit_note,
        "evidence_f1": f1["f1"],
        "operation_type_accuracy": operation_type_ok,
        "direction_aware_operation_accuracy": direction_ok,
        "expression_exact_match": expression_exact,
        "execution_accuracy": execution_ok,
        "execution_consistency": consistency_ok,
        "format_validity": bool(format_ok),
        "pred_operation": pred_op,
    }
