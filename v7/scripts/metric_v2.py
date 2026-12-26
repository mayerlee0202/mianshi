#!/usr/bin/env python3
"""Metric v2: raw tag coverage, evidence alignment, semantic expression equivalence, instance checks.

Does not overwrite historical metric outputs. Reuses frozen chart_eval/evaluate_e10 parsers
where safe, and implements independent AST canonicalization for allowed arithmetic expressions.
"""
import ast
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'v6/scripts'))
sys.path.insert(0, str(ROOT / 'v5/d6'))
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, norm_expr, norm_unit, norm_text, display_tolerance, parse_value  # noqa: E402
import evaluate_e10 as ev  # noqa: E402

TAG_NAMES = ['plan', 'evidence', 'expression', 'answer']
PROCESS_TAGS = ['evidence', 'expression', 'answer']
ALL_PROCESS_TAGS = ['plan', 'evidence', 'expression', 'answer']
ALIGN_VALUE_RTOL = 1e-9
INSTANCE_ABS_TOL = 1e-8


def _tag_counts(raw, tag):
    raw = raw or ''
    opens = list(re.finditer(rf'<\s*{tag}\s*>', raw, flags=re.I))
    closes = list(re.finditer(rf'</\s*{tag}\s*>', raw, flags=re.I))
    complete = False
    first_start = None
    first_end = None
    for o in opens:
        c = next((x for x in closes if x.start() >= o.end()), None)
        if c is not None:
            complete = True
            first_start = o.start() if first_start is None else first_start
            first_end = c.end() if first_end is None else first_end
            break
    return {
        'complete': bool(complete),
        'open_count': len(opens), 'close_count': len(closes),
        'duplicate': bool(len(opens) > 1 or len(closes) > 1),
        'first_start': first_start, 'first_end': first_end,
    }


def raw_tag_info(raw):
    infos = {t: _tag_counts(raw, t) for t in TAG_NAMES}
    complete = {t: infos[t]['complete'] for t in TAG_NAMES}
    # order anomaly: consider only tags that have a complete pair; canonical order plan<evidence<expression<answer
    present = [(t, infos[t]['first_start']) for t in TAG_NAMES if infos[t]['complete']]
    canonical_order = [t for t in TAG_NAMES if t in {x[0] for x in present}]
    observed_order = [t for t, _ in sorted(present, key=lambda x: x[1])]
    order_anomaly = observed_order != canonical_order
    duplicates = [t for t in TAG_NAMES if infos[t]['duplicate']]
    return {
        'raw_evidence_coverage': complete['evidence'],
        'raw_expression_coverage': complete['expression'],
        'raw_answer_coverage': complete['answer'],
        'raw_plan_coverage': complete['plan'],
        'raw_process_coverage': all(complete[t] for t in PROCESS_TAGS),
        'raw_plan_process_coverage': all(complete[t] for t in ALL_PROCESS_TAGS),
        'raw_tag_duplicate': bool(duplicates),
        'raw_duplicate_tags': duplicates,
        'raw_tag_order_anomaly': bool(order_anomaly),
        'raw_tag_order_observed': observed_order,
        'raw_tag_counts': infos,
    }


def _normalize_key_text(s):
    return norm_text(s)


def _finite_num(v):
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def align_variables(pred_ev, gold_ev):
    """One-to-one entity alignment by normalized category+series+unit+value.

    Returns status in {aligned, ambiguous, alignment_failed, not_applicable} and mapping pred_var -> gold_id.
    Never forces a mapping when multiple candidates or collisions exist.
    """
    if not gold_ev:
        return {'status': 'not_applicable', 'mapping': {}, 'reason': 'no_gold_evidence', 'details': []}
    if pred_ev is None or len(pred_ev) == 0:
        return {'status': 'alignment_failed', 'mapping': {}, 'reason': 'missing_pred_evidence', 'details': []}
    if len(pred_ev) != len(gold_ev):
        return {'status': 'alignment_failed', 'mapping': {}, 'reason': 'evidence_count_mismatch',
                'details': {'pred_n': len(pred_ev), 'gold_n': len(gold_ev)}}
    edges = {}
    unmatched = []
    for p in pred_ev:
        cand = []
        pv = _finite_num(p.get('value'))
        if pv is None:
            unmatched.append({'var': p.get('var'), 'reason': 'nonfinite_pred_value'})
            edges[p.get('var')] = []
            continue
        for j, g in enumerate(gold_ev):
            if _normalize_key_text(p.get('category')) != _normalize_key_text(g.get('category')):
                continue
            if _normalize_key_text(p.get('series')) != _normalize_key_text(g.get('series')):
                continue
            if norm_unit(p.get('unit')) != norm_unit(g.get('unit')):
                continue
            gv = _finite_num(g.get('value'))
            if gv is None:
                continue
            if abs(pv - gv) > ALIGN_VALUE_RTOL * max(1.0, abs(gv)):
                continue
            cand.append(j)
        edges[p.get('var')] = cand
        if not cand:
            unmatched.append({'var': p.get('var'), 'category': p.get('category'), 'series': p.get('series'),
                              'value': p.get('value'), 'unit': p.get('unit'), 'reason': 'missing_entity_or_field_mismatch'})
    if unmatched:
        return {'status': 'alignment_failed', 'mapping': {}, 'reason': 'missing_entity_or_field_mismatch',
                'details': {'unmatched': unmatched}}
    multi = {k: v for k, v in edges.items() if len(v) > 1}
    if multi:
        return {'status': 'ambiguous', 'mapping': {}, 'reason': 'multiple_candidate_mappings',
                'details': {'multi': multi}}
    chosen = {k: v[0] for k, v in edges.items()}
    if len(set(chosen.values())) != len(chosen):
        return {'status': 'ambiguous', 'mapping': {}, 'reason': 'colliding_gold_targets', 'details': chosen}
    if len(chosen) != len(gold_ev):
        return {'status': 'alignment_failed', 'mapping': {}, 'reason': 'mapping_not_bijective',
                'details': {'mapped': len(chosen), 'gold_n': len(gold_ev)}}
    mapping = {p['var']: gold_ev[chosen[p['var']]]['id'] for p in pred_ev}
    return {'status': 'aligned', 'mapping': mapping, 'reason': 'unique_entity_value_unit_match',
            'details': {'selected_gold_indices': chosen}}


def _safe_validate_ast(tree, allowed_vars):
    function_names = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        allowed_nodes = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
                         ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Load, ast.Call)
        if not isinstance(node, allowed_nodes):
            raise ValueError(f'disallowed_node:{type(node).__name__}')
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError('non_numeric_constant')
            if not math.isfinite(float(node.value)):
                raise ValueError('non_finite_constant')
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == 'abs' and len(node.args) == 1 and not node.keywords):
                raise ValueError('only_abs_allowed')
        if isinstance(node, ast.Name) and id(node) not in function_names:
            if allowed_vars is not None and node.id not in allowed_vars:
                raise ValueError(f'undefined_variable:{node.id}')
    return tree


def safe_parse_expression(expr, allowed_vars=None):
    text = str(expr or '').strip()
    if not text:
        raise ValueError('empty_expression')
    if len(text) > 200:
        raise ValueError('expression_too_long')
    try:
        tree = ast.parse(text, mode='eval')
    except SyntaxError as e:
        raise ValueError(f'syntax_error:{e.msg}')
    return _safe_validate_ast(tree, allowed_vars)


def _frac(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError('non_numeric_constant')
    if not math.isfinite(float(v)):
        raise ValueError('non_finite_constant')
    return Fraction(str(float(v))) if isinstance(v, float) else Fraction(int(v))


def _atom_key(atom):
    return json.dumps(atom, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _poly_add_term(poly, atom, coeff):
    if coeff == 0:
        return
    key = _atom_key(atom)
    cur = poly.get(key)
    if cur is None:
        poly[key] = [atom, coeff]
    else:
        cur[1] += coeff
        if cur[1] == 0:
            del poly[key]


def _poly_mul(p, q):
    out = {}
    for _, (a1, c1) in p.items():
        for _, (a2, c2) in q.items():
            mono = tuple(sorted(a1 + a2, key=_atom_key))
            _poly_add_term(out, mono, c1 * c2)
    return out


def _poly_scale(p, k):
    out = {}
    for _, (a, c) in p.items():
        _poly_add_term(out, a, c * k)
    return out


def _poly_const(p):
    if len(p) == 1:
        only = next(iter(p.values()))
        if len(only[0]) == 0:
            return only[1]
    return None


def _canonical_poly_node(node):
    """Return polynomial dict monomial->[monomial_tuple, Fraction coeff] for AST node."""
    if isinstance(node, ast.Expression):
        return _canonical_poly_node(node.body)
    if isinstance(node, ast.Constant):
        out = {}
        _poly_add_term(out, (), _frac(node.value))
        return out
    if isinstance(node, ast.Name):
        out = {}
        _poly_add_term(out, (('var', node.id),), Fraction(1))
        return out
    if isinstance(node, ast.UnaryOp):
        p = _canonical_poly_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return p
        if isinstance(node.op, ast.USub):
            return _poly_scale(p, Fraction(-1))
        raise ValueError('unsupported_unary_op')
    if isinstance(node, ast.BinOp):
        l = _canonical_poly_node(node.left)
        r = _canonical_poly_node(node.right)
        if isinstance(node.op, ast.Add):
            out = dict(l)
            for _, (a, c) in r.items():
                _poly_add_term(out, a, c)
            return out
        if isinstance(node.op, ast.Sub):
            out = dict(l)
            for _, (a, c) in r.items():
                _poly_add_term(out, a, -c)
            return out
        if isinstance(node.op, ast.Mult):
            return _poly_mul(l, r)
        if isinstance(node.op, ast.Div):
            den_const = _poly_const(r)
            if den_const is not None:
                if den_const == 0:
                    raise ValueError('division_by_zero_constant')
                return _poly_scale(l, Fraction(1, 1) / den_const)
            # non-constant denominator: keep as an indivisible atom, after recursively canonicalizing num/den
            ln = canonical_poly_string(l)
            rn = canonical_poly_string(r)
            out = {}
            _poly_add_term(out, (('div', ln, rn),), Fraction(1))
            return out
        raise ValueError('unsupported_binary_op')
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id == 'abs' and len(node.args) == 1):
            raise ValueError('only_abs_allowed')
        arg = _canonical_poly_node(node.args[0])
        out = {}
        _poly_add_term(out, (('abs', canonical_poly_string(arg)),), Fraction(1))
        return out
    raise ValueError(f'unsupported_node:{type(node).__name__}')


def canonical_poly_string(poly):
    parts = []
    for key in sorted(poly.keys()):
        atom, coeff = poly[key]
        if coeff == 0:
            continue
        mon_s = '*'.join(_atom_key(a) for a in atom) if atom else '1'
        parts.append(f'{coeff.numerator}/{coeff.denominator}*{mon_s}')
    return ' + '.join(parts) if parts else '0/1*1'


def canonical_expression(expr, allowed_vars=None):
    tree = safe_parse_expression(expr, allowed_vars=allowed_vars)
    poly = _canonical_poly_node(tree)
    return canonical_poly_string(poly)


def remap_expression_safe(expr, mapping, allowed_vars):
    tree = safe_parse_expression(expr, allowed_vars=allowed_vars)
    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id and id(node) not in function_ids:
                new = mapping.get(node.id, node.id)
                return ast.copy_location(ast.Name(id=new, ctx=node.ctx), node)
            return node
    function_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    tree = Rename().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), tree


def safe_evaluate_node(tree, env):
    def ev_node(node):
        if isinstance(node, ast.Expression):
            return ev_node(node.body)
        if isinstance(node, ast.Constant):
            v = float(node.value)
            if not math.isfinite(v):
                raise ValueError('non_finite_constant')
            return v
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f'undefined_variable:{node.id}')
            v = float(env[node.id])
            if not math.isfinite(v):
                raise ValueError('non_finite_value')
            return v
        if isinstance(node, ast.UnaryOp):
            v = ev_node(node.operand)
            out = -v if isinstance(node.op, ast.USub) else v
            if not math.isfinite(out):
                raise ValueError('non_finite_result')
            return out
        if isinstance(node, ast.BinOp):
            l = ev_node(node.left); r = ev_node(node.right)
            if isinstance(node.op, ast.Add): out = l + r
            elif isinstance(node.op, ast.Sub): out = l - r
            elif isinstance(node.op, ast.Mult): out = l * r
            elif isinstance(node.op, ast.Div):
                if r == 0:
                    raise ValueError('division_by_zero')
                out = l / r
            else:
                raise ValueError('unsupported_binary_op')
            if not math.isfinite(out):
                raise ValueError('non_finite_result')
            return out
        if isinstance(node, ast.Call):
            out = abs(ev_node(node.args[0]))
            if not math.isfinite(out):
                raise ValueError('non_finite_result')
            return out
        raise ValueError('disallowed_eval_node')
    return ev_node(tree)


def safe_execute_expression(expr, evidence, allowed_vars=None):
    tree = safe_parse_expression(expr, allowed_vars=allowed_vars)
    env = {e['var']: float(e['value']) for e in evidence}
    val = safe_evaluate_node(tree, env)
    if not math.isfinite(val):
        raise ValueError('non_finite_result')
    return val


def _is_abs_difference_tree(tree):
    body = tree.body
    if isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == 'abs' and len(body.args) == 1:
        arg = body.args[0]
        return isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub)
    return False


def _direction_sensitive(gold_expr, gold_ev):
    if not gold_expr or not gold_ev or len(gold_ev) < 2:
        return False
    try:
        base = canonical_expression(gold_expr, allowed_vars={e['id'] for e in gold_ev})
    except Exception:
        return False
    ids = [e['id'] for e in gold_ev]
    # test swapping first two distinct variables; safe AST rename only
    mapping = {ids[0]: ids[1], ids[1]: ids[0]}
    try:
        swapped, _ = remap_expression_safe(gold_expr, mapping, allowed_vars=set(ids))
        sw = canonical_expression(swapped, allowed_vars=set(ids))
        return bool(sw != base)
    except Exception:
        return False


def score_raw_v2(rec, raw, prompt='D2_training_prompt'):
    """Extend Stage-3 metric scorer with raw tag coverage, alignment and semantic expression fields.

    rec fields: id, question, answer, evidence, expression, _task_label.
    Returns original Stage-3 fields plus v2 additions. All old metrics preserved.
    """
    from e10_stage3_metrics import score_raw_item
    base = score_raw_item(rec, raw, prompt)
    raw_info = raw_tag_info(raw)
    gold_ev = rec.get('evidence')
    pred_ev = base.get('evidence_parsed') or []
    task = rec.get('_task_label')
    gold_expr = rec.get('expression') if 'expression' in rec else None
    has_gold_process = bool(gold_ev) and gold_expr is not None
    align = align_variables(pred_ev, gold_ev) if gold_ev else {'status': 'not_applicable', 'mapping': {}, 'reason': 'no_gold_evidence', 'details': []}
    expr_state = base.get('expression_state')
    expr_text = base.get('expression') if base.get('expression') is not None else (get_tag(raw, 'expression') or '')
    expr_tag_present = bool(base.get('expression_tag_present'))
    expr_valid = bool(base.get('expression_valid'))
    expr_present_text = str(expr_text or '').strip()
    original_exact = base.get('expression_exact_correct')
    aligned_exact = None
    semantic_correct = None
    instance_correct = None
    semantic_reason = None
    variable_alignment_status = align['status']
    variable_mapping = align['mapping']
    abs_diff_variant = False
    direction_sensitive = False
    instance_error = None
    instance_value = None
    gold_instance_value = None

    if not has_gold_process:
        aligned_exact = None; semantic_correct = None; instance_correct = None
        semantic_reason = 'not_applicable_no_gold_process_fields'
        if gold_expr:
            try:
                direction_sensitive = _direction_sensitive(gold_expr, gold_ev)
            except Exception:
                direction_sensitive = False
    elif task == 'lookup' or (gold_expr == '' and task != 'calculate'):
        # Lookup empty-expression target; single-variable/invalid are NOT silently accepted as lookup.
        aligned_exact = bool(expr_tag_present and expr_state == 'valid_empty')
        semantic_correct = bool(expr_tag_present and expr_state == 'valid_empty')
        instance_correct = None  # no arithmetic instance execution for lookup
        semantic_reason = 'lookup_empty_expression_target' if semantic_correct else (
            'lookup_requires_empty_expression' if expr_tag_present else 'missing_expression_tag')
        if expr_tag_present and expr_valid and expr_state == 'valid_arithmetic':
            try:
                tree = safe_parse_expression(expr_text, allowed_vars={e['var'] for e in pred_ev})
                abs_diff_variant = _is_abs_difference_tree(tree)
            except Exception:
                pass
    else:
        # Calculate task with gold arithmetic expression.
        try:
            direction_sensitive = _direction_sensitive(gold_expr, gold_ev)
        except Exception:
            direction_sensitive = False
        pred_tree = None
        if expr_tag_present and expr_valid and expr_text:
            try:
                pred_tree = safe_parse_expression(expr_text, allowed_vars={e['var'] for e in pred_ev})
                abs_diff_variant = _is_abs_difference_tree(pred_tree)
            except Exception:
                pred_tree = None
        if original_exact is True:
            semantic_reason = 'original_exact'
        if align['status'] == 'aligned' and pred_tree is not None and gold_expr:
            try:
                remapped, _ = remap_expression_safe(expr_text, align['mapping'], allowed_vars={e['var'] for e in pred_ev})
                aligned_exact = bool(norm_expr(remapped) == norm_expr(gold_expr))
                sem_pred = canonical_expression(remapped, allowed_vars={e['id'] for e in gold_ev})
                sem_gold = canonical_expression(gold_expr, allowed_vars={e['id'] for e in gold_ev})
                semantic_correct = bool(sem_pred == sem_gold)
            except Exception:
                aligned_exact = False; semantic_correct = False
        else:
            aligned_exact = False; semantic_correct = False
        # Instance execution correctness: evaluate predicted expression on its own declared evidence;
        # compare with gold expression evaluated on gold evidence.
        if pred_tree is not None:
            try:
                env_pred = {e['var']: float(e['value']) for e in pred_ev}
                inst_val = safe_evaluate_node(pred_tree, env_pred)
                instance_value = float(inst_val)
            except Exception as e:
                instance_error = f'{type(e).__name__}:{e}'
                instance_value = None
        try:
            env_gold = {e['id']: float(e['value']) for e in gold_ev}
            gold_tree = safe_parse_expression(gold_expr, allowed_vars=set(env_gold))
            gold_val = safe_evaluate_node(gold_tree, env_gold)
            gold_instance_value = float(gold_val)
        except Exception as e:
            gold_instance_value = None
            if instance_error is None:
                instance_error = f'gold:{type(e).__name__}:{e}'
        if instance_value is not None and gold_instance_value is not None:
            tol = max(display_tolerance(rec.get('answer', '')), INSTANCE_ABS_TOL * max(1.0, abs(gold_instance_value)))
            instance_correct = bool(abs(instance_value - gold_instance_value) <= tol)
        else:
            instance_correct = False
        if original_exact is True and semantic_correct is True:
            semantic_reason = 'original_exact'
        elif original_exact is True and semantic_correct is False and align['status'] != 'aligned':
            semantic_reason = 'original_exact_but_alignment_failed'
        elif aligned_exact is True and semantic_correct is True:
            semantic_reason = 'variable_alignment_exact'
        elif semantic_correct is True:
            semantic_reason = 'algebraic_equivalence_after_alignment'
        elif instance_correct is True:
            semantic_reason = 'instance_only_not_semantically_equivalent'
        elif align['status'] == 'ambiguous':
            semantic_reason = 'alignment_ambiguous'
        elif align['status'] == 'alignment_failed':
            semantic_reason = 'alignment_failed'
        elif pred_tree is None:
            semantic_reason = 'invalid_or_missing_expression'
        else:
            semantic_reason = 'not_semantically_equivalent'
    parseable_process = bool(base['coverage']['evidence_expression_answer'])
    raw_process = raw_info['raw_process_coverage']
    semantic_pf = None
    semantic_plan_aware = None
    if gold_ev and task in ('lookup', 'calculate'):
        if task == 'lookup':
            base_sem = bool(base.get('answer_correct') and base.get('evidence_correct') is True and expr_tag_present and expr_state == 'valid_empty' and base.get('strict_format_valid'))
        else:
            base_sem = bool(base.get('answer_correct') and base.get('evidence_correct') is True and semantic_correct is True and base.get('strict_format_valid'))
        semantic_pf = base_sem
        plan_match = bool(base.get('plan_valid') and base.get('plan_label') == task)
        semantic_plan_aware = bool(base_sem and plan_match)
    out = {
        **base,
        **raw_info,
        'parseable_process_coverage': parseable_process,
        'process_parse_failure_given_generated': bool(raw_process and not parseable_process),
        'variable_alignment_status': variable_alignment_status,
        'variable_mapping': variable_mapping,
        'variable_alignment_reason': align.get('reason'),
        'variable_alignment_details': align.get('details'),
        'original_expression_exact_correct': original_exact,
        'aligned_expression_exact_correct': aligned_exact,
        'expression_semantic_correct': semantic_correct,
        'expression_instance_correct': instance_correct,
        'expression_instance_value': instance_value,
        'gold_expression_instance_value': gold_instance_value,
        'expression_instance_error': instance_error,
        'semantic_recovery_reason': semantic_reason,
        'abs_difference_variant': bool(abs_diff_variant),
        'direction_sensitive': bool(direction_sensitive),
        'semantic_process_fidelity': semantic_pf,
        'semantic_plan_aware_fidelity': semantic_plan_aware,
        'raw_tag_order_anomaly': raw_info['raw_tag_order_anomaly'],
        'raw_tag_duplicate': raw_info['raw_tag_duplicate'],
    }
    return out


def ratio(num, den):
    return {'numerator': int(num), 'denominator': int(den), 'rate': (float(num) / den if den else None)}


def summarize_v2(items):
    items = list(items)
    n = len(items)
    def cnt(key): return sum(1 for x in items if x.get(key) is True)
    def r(key, den=None):
        d = n if den is None else den
        return ratio(cnt(key), d)
    gold = [x for x in items if x.get('original_process_fidelity') is not None]
    calc_items = [x for x in items if x.get('task_label') == 'calculate' and x.get('gold_expression_present', True)]
    lookup_items = [x for x in items if x.get('task_label') == 'lookup']
    ev_rows = [x for x in items if x.get('evidence_f1') is not None]
    raw_gen = cnt('raw_process_coverage')
    raw_parse_fail = sum(1 for x in items if x.get('raw_process_coverage') and not x.get('parseable_process_coverage'))
    return {
        'n': n, 'gold_process_n': len(gold), 'n_gold_process': len(gold), 'lookup_n': len(lookup_items), 'calculate_n': len(calc_items),
        'raw_evidence_coverage': r('raw_evidence_coverage'),
        'raw_expression_coverage': r('raw_expression_coverage'),
        'raw_answer_coverage': r('raw_answer_coverage'),
        'raw_process_coverage': r('raw_process_coverage'),
        'raw_plan_process_coverage': r('raw_plan_process_coverage'),
        'parseable_process_coverage': r('parseable_process_coverage'),
        'strict_format_rate': r('strict_format_valid'),
        'parse_failure_rate': r('parse_failure'),
        'evidence_f1': {'mean': (sum(x['evidence_f1'] for x in ev_rows) / len(ev_rows) if ev_rows else None), 'n': len(ev_rows)},
        'answer_accuracy': r('answer_correct'),
        'unit_accuracy': r('unit_correct'),
        'evidence_correct_rate': r('evidence_correct', len(gold)) if gold else None,
        'expression_valid_rate': r('expression_valid'),
        'original_expression_exact_accuracy': ratio(sum(1 for x in calc_items if x.get('original_expression_exact_correct') is True), len(calc_items)) if calc_items else None,
        'aligned_expression_exact_accuracy': ratio(sum(1 for x in calc_items if x.get('aligned_expression_exact_correct') is True), len(calc_items)) if calc_items else None,
        'expression_semantic_accuracy': ratio(sum(1 for x in calc_items if x.get('expression_semantic_correct') is True), len(calc_items)) if calc_items else None,
        'expression_instance_accuracy': ratio(sum(1 for x in calc_items if x.get('expression_instance_correct') is True), len(calc_items)) if calc_items else None,
        'lookup_empty_expression_accuracy': ratio(sum(1 for x in lookup_items if x.get('expression_semantic_correct') is True), len(lookup_items)) if lookup_items else None,
        'lookup_single_variable_count': sum(1 for x in lookup_items if x.get('expression_state') == 'valid_single_variable'),
        'lookup_nonempty_arithmetic_count': sum(1 for x in lookup_items if x.get('expression_state') == 'valid_arithmetic'),
        'original_process_fidelity': ratio(cnt('original_process_fidelity'), len(gold)) if gold else None,
        'plan_aware_process_fidelity': ratio(cnt('plan_aware_process_fidelity'), len(gold)) if gold else None,
        'semantic_process_fidelity': ratio(cnt('semantic_process_fidelity'), len(gold)) if gold else None,
        'semantic_plan_aware_fidelity': ratio(cnt('semantic_plan_aware_fidelity'), len(gold)) if gold else None,
        'process_parse_failure_given_generated': ratio(raw_parse_fail, raw_gen),
        'raw_tag_duplicate_count': cnt('raw_tag_duplicate'),
        'raw_tag_order_anomaly_count': cnt('raw_tag_order_anomaly'),
        'variable_alignment_status_counts': {k: sum(1 for x in items if x.get('variable_alignment_status') == k) for k in ['aligned', 'ambiguous', 'alignment_failed', 'not_applicable']},
        'expression_state_counts': {k: sum(1 for x in items if x.get('expression_state') == k) for k in ['valid_empty', 'valid_arithmetic', 'valid_single_variable', 'valid_other', 'invalid', 'missing']},
        'abs_difference_variant_count': cnt('abs_difference_variant'),
        'direction_sensitive_count': cnt('direction_sensitive'),
        'semantic_recovery_reason_counts': {k: sum(1 for x in items if x.get('semantic_recovery_reason') == k) for k in sorted({x.get('semantic_recovery_reason') for x in items if x.get('semantic_recovery_reason')})},
        '_counts': {
            'raw_process_generated': raw_gen,
            'raw_parse_fail': raw_parse_fail,
            'semantic_expr_correct': cnt('expression_semantic_correct'),
            'instance_expr_correct': cnt('expression_instance_correct'),
            'aligned_exact': cnt('aligned_expression_exact_correct'),
            'original_exact': cnt('original_expression_exact_correct'),
            'semantic_pf_correct': cnt('semantic_process_fidelity'),
            'semantic_plan_aware_correct': cnt('semantic_plan_aware_fidelity'),
        }
    }
