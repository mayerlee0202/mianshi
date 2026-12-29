#!/usr/bin/env python3
"""Audit S2 structural defects: nonempty lookup expressions, duplicate evidence tags, undeclared expression variables."""
import ast, csv, json, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v8/reports/e12_eval/schema2_intervention'
MODELS = ['E12_PAIRED', 'E12_CONTROL']
INSTS = ['heldout_structured_01', 'heldout_structured_02', 'heldout_structured_03', 'heldout_structured_04']
EV_OPEN = re.compile(r'<evidence\b[^>]*>', re.I)
EV_CLOSE = re.compile(r'</evidence\s*>', re.I)
EXPR_TAG = re.compile(r'<expression>(.*?)</expression>', re.I | re.S)
ASSIGN_START = re.compile(r'^\s*[A-Za-z_]\w*\s*=')
DECL_VAR = re.compile(r'(?:^|;)\s*([A-Za-z_]\w*)\s*=')


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def expr_from_raw(raw):
    ms = EXPR_TAG.findall(raw or '')
    return ms[0].strip() if ms else ''


def declared_vars(raw):
    # collect declarations from every evidence tag / entry; raw ABI text only
    vals = []
    for m in re.finditer(r'<evidence\b[^>]*>(.*?)</evidence>', raw or '', flags=re.I | re.S):
        vals.extend(DECL_VAR.findall(m.group(1)))
    return set(vals)


def expr_vars(expr):
    try:
        tree = ast.parse(expr, mode='eval')
    except Exception:
        return set()
    names = set()
    funcs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            funcs.add(node.func.id)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names - funcs - {'abs'}


def main():
    rows = []
    for model in MODELS:
        look = []; calc = []
        for iid in INSTS:
            for r in loadl(OUT / 'predictions' / model / f'{iid}.jsonl'):
                (look if r.get('task_type') == 'lookup' else calc).append(r)
        # lookup nonempty expression
        look_nonempty = [r for r in look if expr_from_raw(r['raw_output'])]
        look_assign = [r for r in look_nonempty if ASSIGN_START.search(expr_from_raw(r['raw_output']))]
        # duplicate evidence tags (calculate)
        calc_dup = [r for r in calc if len(EV_OPEN.findall(r['raw_output'])) > 1 or len(EV_CLOSE.findall(r['raw_output'])) > 1]
        calc_dup_open = [r for r in calc if len(EV_OPEN.findall(r['raw_output'])) > 1]
        # undeclared variable references in calculate
        calc_undecl = []; calc_undecl_raw = []
        for r in calc:
            expr = expr_from_raw(r['raw_output'])
            if not expr:
                continue
            decl = declared_vars(r['raw_output'])
            # broad raw-text declaration regex for definitions where entries may be newline/malformed separated
            ev_text = ' '.join(re.findall(r'<evidence\b[^>]*>(.*?)</evidence>', r['raw_output'], flags=re.I | re.S))
            decl_broad = set(re.findall(r'([A-Za-z_]\w*)\s*=', ev_text))
            try:
                tree = ast.parse(expr, mode='eval')
                names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
                funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                refs = names - funcs - {'abs'}
                if refs - decl:
                    calc_undecl.append((r, decl, refs - decl))
                refs_raw = refs
            except Exception:
                refs_raw = set(re.findall(r'\b[A-Za-z_]\w*\b', expr)) - {'abs'}
            if refs_raw - decl_broad:
                calc_undecl_raw.append((r, decl_broad, refs_raw - decl_broad))
        calc_dup_and_ev_invalid = [r for r in calc_dup if r.get('evidence_parse_valid') is not True]
        calc_undecl_and_ev_invalid = [x for x in calc_undecl if x[0].get('evidence_parse_valid') is not True]
        row = {
            'model': model,
            'lookup_n': len(look), 'lookup_nonempty_expression_count': len(look_nonempty), 'lookup_nonempty_expression_rate': len(look_nonempty) / len(look),
            'lookup_nonempty_expr_assignment_start_count': len(look_assign), 'lookup_nonempty_expr_assignment_start_rate_of_nonempty': len(look_assign) / len(look_nonempty) if look_nonempty else None,
            'calculate_n': len(calc), 'calculate_duplicate_evidence_tag_count': len(calc_dup), 'calculate_duplicate_evidence_tag_rate': len(calc_dup) / len(calc),
            'calculate_duplicate_evidence_open_count': len(calc_dup_open),
            'calculate_duplicate_evidence_and_evidence_parse_invalid_count': len(calc_dup_and_ev_invalid),
            'calculate_undeclared_variable_count': len(calc_undecl), 'calculate_undeclared_variable_rate': len(calc_undecl) / len(calc),
            'calculate_undeclared_variable_and_evidence_parse_invalid_count': len(calc_undecl_and_ev_invalid),
            'calculate_undeclared_variable_raw_fallback_count': len(calc_undecl_raw),
            'calculate_undeclared_variable_raw_fallback_rate': len(calc_undecl_raw) / len(calc),
        }
        rows.append(row)
    with open(OUT / 's2_structural_defects.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    md = ['# S2 structural defect audit (existing S2 raw outputs; no GPU)', '',
          'Verifies the three user-reported S2 structural issues from raw model output only; no ground truth required.', '',
          '| Model | Lookup N | Nonempty expression | Rate | Assignment-start among nonempty | Calc N | Duplicate evidence tags | Rate | Undeclared variable refs (strict AST) | Rate | Undeclared raw fallback | Rate |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        md.append(f"| {r['model']} | {r['lookup_n']} | {r['lookup_nonempty_expression_count']} | {r['lookup_nonempty_expression_rate']:.4f} | {r['lookup_nonempty_expr_assignment_start_count']} ({r['lookup_nonempty_expr_assignment_start_rate_of_nonempty']:.4f}) | {r['calculate_n']} | {r['calculate_duplicate_evidence_tag_count']} | {r['calculate_duplicate_evidence_tag_rate']:.4f} | {r['calculate_undeclared_variable_count']} | {r['calculate_undeclared_variable_rate']:.4f} | {r['calculate_undeclared_variable_raw_fallback_count']} | {r['calculate_undeclared_variable_raw_fallback_rate']:.4f} |")
    md += ['', '## Notes', '',
           '- Lookup nonempty expression = standard `<expression>` tag content nonempty on lookup items (900 per model = 4 instructions x 225 lookup).',
           '- Duplicate evidence = more than one `<evidence>` opening or closing tag in calculate output (300 per model = 4 instructions x 75 calculate).',
           '- Undeclared variable (strict AST) = parseable expression AST references a variable name not declared as `variable=` in any evidence tag; function names (`abs`) excluded. Raw fallback also scans expressions whose AST fails to parse; overlap with evidence parse failure is included in CSV.',
           '- These are protocol defects independent of answer correctness and are treated as unresolved structured-output generalization limitations, not new training motivation.', '',
           'Related: `v8/reports/e12_eval/schema2_intervention/schema2_report.md`, `scoring_supplement.md`.']
    (OUT / 's2_structural_defects_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == '__main__':
    main()
