#!/usr/bin/env python3
"""Phase-1 output protocol audit on existing 2,400 held-out structured outputs (+2,400 canonical structured reference).

Strict Accuracy and Recoverable Answer Accuracy use only explicit model-generated answer fields, never
the executor result and never gold-based field selection. Executable Accuracy is reported separately.
"""
import csv, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
OUT = E / 'protocol_audit'
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v7/scripts'))
from scoring import answer_correct as answer_value_correct
import metric_v2 as mv

MODELS = ['E12_PAIRED', 'E12_CONTROL']
HELDOUT_INSTS = ['heldout_structured_01', 'heldout_structured_02', 'heldout_structured_03', 'heldout_structured_04']
SCHEMA_TAGS_RE = re.compile(r'<[^>]+>')
STANDARD_RE = re.compile(r'^<evidence>(.*?)</evidence>\s*<expression>(.*?)</expression>\s*<answer>(.*?)</answer>$', re.S)
COMPATIBLE_PATTERNS = [
    ('answer', re.compile(r'<answer>(.*?)</answer>', re.I | re.S)),
    ('final_answer', re.compile(r'<final_answer>(.*?)</final_answer>', re.I | re.S)),
    ('final-answer', re.compile(r'<final-answer>(.*?)</final-answer>', re.I | re.S)),
    ('final answer', re.compile(r'<final\s+answer>(.*?)</final\s+answer>', re.I | re.S)),
    ('final', re.compile(r'<final>(.*?)</final>', re.I | re.S)),
    ('result', re.compile(r'<result>(.*?)</result>', re.I | re.S)),
    ('final_answer_attr', re.compile(r'<final\s+answer\s*=\s*(.*?)\s*(?:</final\s+answer>|</final>|(?=<)|$)', re.I | re.S)),
    ('answer_attr', re.compile(r'<answer\s*=\s*([^>\n]+?)\s*(?:</answer>|(?=<)|$)', re.I | re.S)),
]


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8'); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(rows)


def parse_standard(raw):
    s = str(raw or '').strip()
    m = STANDARD_RE.fullmatch(s)
    if not m:
        return None
    tags = SCHEMA_TAGS_RE.findall(s)
    if tags != ['<evidence>', '</evidence>', '<expression>', '</expression>', '<answer>', '</answer>']:
        return None
    return {'evidence': m.group(1), 'expression': m.group(2), 'answer': m.group(3)}


def recover_answer(raw):
    raws = str(raw or '')
    cand = []
    for name, pat in COMPATIBLE_PATTERNS:
        for m in pat.finditer(raws):
            v = re.sub(r'\s+', ' ', m.group(1)).strip()
            if v:
                cand.append((name, v))
    unique = sorted(set(v for _, v in cand))
    return {'recoverable_present': len(unique) == 1, 'recoverable_answer': unique[0] if len(unique) == 1 else None,
            'ambiguous': len(unique) > 1, 'candidates': unique, 'matched_tags': sorted(set(n for n, _ in cand))}


def executable_calc(item):
    if item.get('task_type') != 'calculate':
        return None
    ev = item.get('evidence_parsed') or []
    expr = item.get('expression') or ''
    if item.get('evidence_parse_valid') is not True or not ev or not expr or item.get('expression_valid') is not True:
        return False
    try:
        val = mv.safe_execute_expression(expr, ev)
        gold_val = item.get('gold_expression_instance_value')
        if gold_val is None:
            return False
        tol = max(mv.display_tolerance(str(item.get('gold_answer', ''))), mv.INSTANCE_ABS_TOL * max(1.0, abs(float(gold_val))))
        return bool(abs(val - float(gold_val)) <= tol)
    except Exception:
        return False


def classify(item):
    raw = item.get('raw_output') or ''
    gold = item.get('gold_answer')
    std = parse_standard(raw)
    rec = recover_answer(raw)
    strict_schema = std is not None
    strict_answer = std['answer'].strip() if std else ''
    strict_ok = bool(strict_schema and strict_answer and answer_value_correct(gold, strict_answer))
    rec_ok = bool(rec['recoverable_present'] and rec['recoverable_answer'] and answer_value_correct(gold, rec['recoverable_answer']))
    exe = executable_calc(item)
    ev_correct = item.get('evidence_correct')
    expr_sem_correct = item.get('expression_semantic_correct')
    expr_exec_correct = item.get('expression_instance_correct')
    parse_proc = item.get('parseable_process_coverage') is True
    return {
        'strict_schema': strict_schema, 'strict_answer': strict_answer, 'strict_ok': strict_ok,
        'recoverable': rec, 'recoverable_ok': rec_ok, 'executable': exe,
        'tag_error_answer_correct': bool((not strict_schema) and rec_ok),
        'evidence_expr_correct_answer_missing': bool(ev_correct is True and expr_sem_correct is True and not rec['recoverable_present']),
        'evidence_wrong': bool(ev_correct is False),
        'evidence_missing_or_invalid': bool(item.get('evidence_parse_valid') is not True),
        'expression_semantic_wrong_calculate': bool(item.get('task_type') == 'calculate' and expr_sem_correct is not True),
        'execution_wrong_calculate': bool(item.get('task_type') == 'calculate' and exe is not True),
        'operation_error_calculate': bool(item.get('task_type') == 'calculate' and (expr_sem_correct is not True or exe is not True)),
        'answer_present_no_complete_process': bool(rec['recoverable_present'] and not parse_proc),
        'answer_present_not_strict_schema': bool(rec['recoverable_present'] and not strict_schema),
        'executor_correct_model_answer_wrong': bool(exe is True and item.get('answer_correct') is not True),
        'executor_correct_answer_missing': bool(exe is True and not rec['recoverable_present']),
        'no_recoverable_answer': bool(not rec['recoverable_present'] and not rec['ambiguous']),
        'ambiguous_recoverable': bool(rec['ambiguous']),
    }


def rate(n, d):
    return n / d if d else None


def summarize(items):
    n = len(items); calc = [x for x in items if x.get('task_type') == 'calculate']
    cl = [classify(x) for x in items]
    n_strict = sum(1 for c in cl if c['strict_schema'])
    n_strict_ok = sum(1 for c in cl if c['strict_ok'])
    n_rec_present = sum(1 for c in cl if c['recoverable']['recoverable_present'])
    n_rec_ok = sum(1 for c in cl if c['recoverable_ok'])
    n_amb = sum(1 for c in cl if c['recoverable']['ambiguous'])
    calc_cl = [classify(x) for x in calc]
    n_exe_ok = sum(1 for c in calc_cl if c['executable'] is True)
    n_exe_attempt = sum(1 for c in calc_cl if c['executable'] is not None)
    return {
        'n': n, 'n_calculate': len(calc),
        'strict_schema_count': n_strict, 'strict_schema_rate': rate(n_strict, n),
        'strict_accuracy_count': n_strict_ok, 'strict_accuracy': rate(n_strict_ok, n),
        'recoverable_answer_present_count': n_rec_present, 'recoverable_answer_present_rate': rate(n_rec_present, n),
        'recoverable_answer_accuracy_count': n_rec_ok, 'recoverable_answer_accuracy': rate(n_rec_ok, n),
        'recoverable_ambiguous_count': n_amb, 'recoverable_ambiguous_rate': rate(n_amb, n),
        'executable_calculate_count': len(calc), 'executable_calculate_correct_count': n_exe_ok,
        'executable_accuracy_calculate': rate(n_exe_ok, len(calc)),
        'strict_chain_executable_accuracy_calculate': rate(n_exe_ok, len(calc)),
        'expression_instance_numeric_accuracy_calculate': rate(sum(1 for x in calc if x.get('expression_instance_correct') is True), len(calc)),
        'expression_instance_numeric_correct_count': sum(1 for x in calc if x.get('expression_instance_correct') is True),
        'evidence_parse_failure_calculate_count': sum(1 for x in calc if x.get('evidence_parse_valid') is not True),
        'evidence_parse_failure_expression_numeric_correct_count': sum(1 for x in calc if x.get('evidence_parse_valid') is not True and x.get('expression_instance_correct') is True),
        'evidence_parse_failure_expression_numeric_correct_rate_calculate': rate(sum(1 for x in calc if x.get('evidence_parse_valid') is not True and x.get('expression_instance_correct') is True), len(calc)),
        'calculation_answer_accuracy': rate(sum(1 for x in calc if x.get('answer_correct') is True), len(calc)),
        'executable_accuracy_given_executable': None,
        'evidence_f1_all_samples': (sum(float(x['evidence_f1']) for x in items if x.get('evidence_f1') is not None) / max(1, sum(1 for x in items if x.get('evidence_f1') is not None))),
        'semantic_process_fidelity': rate(sum(1 for x in items if x.get('semantic_process_fidelity') is True), sum(1 for x in items if x.get('semantic_process_fidelity') is not None)),
        'answer_accuracy_existing': rate(sum(1 for x in items if x.get('answer_correct') is True), n),
        'checks': {
            'strict_vs_existing_answer': sum(1 for c, x in zip(cl, items) if c['strict_schema'] and c['strict_ok'] != (x.get('answer_correct') is True)),
            'executable_vs_metric_v2_instance': sum(1 for c, x in zip(calc_cl, calc) if c['executable'] != x.get('expression_instance_correct')),
        },
    }


def taxonomy(items):
    cl = [classify(x) for x in items]; n = len(items); calc_n = sum(1 for x in items if x.get('task_type') == 'calculate')
    keys = ['tag_error_answer_correct', 'evidence_expr_correct_answer_missing', 'evidence_wrong', 'evidence_missing_or_invalid',
            'expression_semantic_wrong_calculate', 'execution_wrong_calculate', 'operation_error_calculate',
            'expression_numeric_correct_evidence_parse_failed_calculate',
            'evidence_parse_failed_calculate', 'answer_present_no_complete_process', 'answer_present_not_strict_schema',
            'executor_correct_model_answer_wrong', 'executor_correct_answer_missing', 'no_recoverable_answer', 'ambiguous_recoverable']
    out = {}
    calc_items = [x for x in items if x.get('task_type') == 'calculate']
    for k in keys:
        if k == 'expression_numeric_correct_evidence_parse_failed_calculate':
            c = sum(1 for x in calc_items if x.get('evidence_parse_valid') is not True and x.get('expression_instance_correct') is True)
        elif k == 'evidence_parse_failed_calculate':
            c = sum(1 for x in calc_items if x.get('evidence_parse_valid') is not True)
        else:
            c = sum(1 for x in cl if x[k])
        den = calc_n if 'calculate' in k else n
        out[k] = {'count': c, 'denominator': den, 'rate': rate(c, den)}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = {}
    # heldout 2 models x 4 instructions x 300 = 2400
    h_rows = []
    for model in MODELS:
        for iid in HELDOUT_INSTS:
            rows = loadl(E / 'heldout' / 'predictions' / model / f'{iid}.jsonl')
            for r in rows:
                r['_run'] = iid; r['_scope'] = 'heldout_structured_2400'; r['_model'] = model
            h_rows.extend(rows)
    if len(h_rows) != 2400:
        raise ValueError(len(h_rows))
    datasets['heldout_structured_2400'] = h_rows
    c_rows = []
    for model in MODELS:
        for run, filename in [('canonical_structured_750', 'canonical_structured_750.jsonl'), ('keyword_structured_450', 'keyword_structured_450.jsonl')]:
            rows = loadl(E / 'predictions' / model / filename)
            for r in rows:
                r['_run'] = run; r['_scope'] = 'canonical_structured_2400'; r['_model'] = model
            c_rows.extend(rows)
    if len(c_rows) != 2400:
        raise ValueError(len(c_rows))
    datasets['canonical_structured_2400'] = c_rows
    run_rows = []
    for scope, rows in datasets.items():
        groups = defaultdict(list)
        for r in rows:
            groups[(r['_model'], r['_run'])].append(r)
        for (model, run), items in sorted(groups.items()):
            s = summarize(items)
            run_rows.append({'scope': scope, 'model': model, 'run': run, **{k: v for k, v in s.items() if k not in ('checks',)},
                             'strict_vs_existing_mismatches': s['checks']['strict_vs_existing_answer'],
                             'executable_vs_metric_v2_mismatches': s['checks']['executable_vs_metric_v2_instance']})
    write_csv(OUT / 'protocol_metrics_by_run.csv', run_rows)
    summary_rows = []
    tax_rows = []
    for scope, rows in datasets.items():
        for model, sel in [('ALL', rows)] + [(m, [r for r in rows if r['_model'] == m]) for m in MODELS]:
            s = summarize(sel); tx = taxonomy(sel)
            summary_rows.append({'scope': scope, 'model': model, **{k: v for k, v in s.items() if k != 'checks'}})
            for k, v in tx.items():
                tax_rows.append({'scope': scope, 'model': model, 'category': k, **v})
    write_csv(OUT / 'protocol_metrics_summary.csv', summary_rows)
    write_csv(OUT / 'protocol_error_taxonomy.csv', tax_rows)
    # limited examples for taxonomy categories (heldout, capped)
    examples = []
    cap = Counter()
    for r in h_rows:
        c = classify(r)
        for k, ok in c.items():
            if k in ('strict_schema','strict_answer','strict_ok','recoverable','recoverable_ok','executable'): continue
            if ok and cap[(r['_model'], k)] < 3:
                cap[(r['_model'], k)] += 1
                examples.append({'scope': r['_scope'], 'model': r['_model'], 'run': r['_run'], 'eval_id': r.get('eval_id'),
                                 'category': k, 'gold_answer': r.get('gold_answer'), 'question': r.get('question'),
                                 'raw_output': r.get('raw_output')})
    with open(OUT / 'protocol_examples.jsonl', 'w', encoding='utf-8') as f:
        for x in examples:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    # report
    def fmt(v):
        if v is None: return '—'
        return f'{v:.4f}' if isinstance(v, float) else str(v)
    md = ['# E12 output protocol audit (Phase 1, no GPU)', '',
          '**Status:** `PROTOCOL_AUDIT_COMPLETE`; existing predictions only; no training/inference in this audit.', '',
          '- Primary scope: **2,400 held-out Structured outputs** (2 models × 4 unseen Structured instructions × 300 sentinel items).',
          '- Reference scope: **2,400 canonical Structured outputs** (2 models × canonical Structured 750 + keyword Structured 450).',
          '- **Strict Accuracy** = exact standard `<evidence>...</evidence><expression>...</expression><answer>...</answer>` tag sequence (one each, correct order, no extra tags/text) AND explicit standard-tag answer correct.',
          '- **Recoverable Answer Accuracy** = accuracy of a unique explicit answer extracted by a fixed, pre-defined compatible-tag list (`answer`, `final_answer`, `final-answer`, `final answer`, `final`, `result`, and `final answer=VALUE`/`answer=VALUE` attribute forms). Gold is never used to choose a field; multiple distinct candidates are marked ambiguous and not counted as recoverable.',
          '- **Executable Accuracy (strict chain)** = for calculate items only, require parseable model evidence + parseable model expression, execute them with safe arithmetic, then compare the executor result to the gold arithmetic reference value. Executor results are never counted as model-generated correct answers; they are reported as a separate diagnostic. Lookup items have no arithmetic execution (not applicable).',
          '- **Scoring supplement — Expression Instance Numeric Accuracy** = metric_v2 expression-instance check (predicted expression executed against its declared predicted variables; pure numeric expressions can execute even when evidence parsing fails). This measures numerical expression capability without requiring a complete verifiable evidence-expression chain and is distinct from strict-chain Executable Accuracy; neither is counted as a model-generated answer.', '',
          '## Key metrics (held-out Structured 2,400)', '',
          '| Model | N | Strict schema | Strict Accuracy | Recoverable answer present | Recoverable Accuracy | Executable Accuracy (calc) | Evidence F1 | Semantic PF |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        if row['scope'] != 'heldout_structured_2400':
            continue
        md.append(f"| {row['model']} | {row['n']} | {fmt(row['strict_schema_rate'])} | {fmt(row['strict_accuracy'])} | {fmt(row['recoverable_answer_present_rate'])} | {fmt(row['recoverable_answer_accuracy'])} | {fmt(row['executable_accuracy_calculate'])} | {fmt(row['evidence_f1_all_samples'])} | {fmt(row['semantic_process_fidelity'])} |")
    md += ['', '## Key metrics (canonical Structured reference 2,400)', '',
           '| Model | N | Strict schema | Strict Accuracy | Recoverable answer present | Recoverable Accuracy | Executable Accuracy (calc) | Evidence F1 | Semantic PF |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        if row['scope'] != 'canonical_structured_2400':
            continue
        md.append(f"| {row['model']} | {row['n']} | {fmt(row['strict_schema_rate'])} | {fmt(row['strict_accuracy'])} | {fmt(row['recoverable_answer_present_rate'])} | {fmt(row['recoverable_answer_accuracy'])} | {fmt(row['executable_accuracy_calculate'])} | {fmt(row['evidence_f1_all_samples'])} | {fmt(row['semantic_process_fidelity'])} |")
    md += ['', '## Held-out Structured breakdown by instruction', '',
           '| Model | Instruction | N | Strict schema | Strict Accuracy | Recoverable Accuracy | Executable Accuracy (calc) | Evidence F1 | Semantic PF |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in run_rows:
        if row['scope'] != 'heldout_structured_2400':
            continue
        md.append(f"| {row['model']} | {row['run']} | {row['n']} | {fmt(row['strict_schema_rate'])} | {fmt(row['strict_accuracy'])} | {fmt(row['recoverable_answer_accuracy'])} | {fmt(row['executable_accuracy_calculate'])} | {fmt(row['evidence_f1_all_samples'])} | {fmt(row['semantic_process_fidelity'])} |")
    md += ['', '## Scoring supplement: strict chain vs expression numerical execution', '',
           '| Scope | Model | N calc | Strict-chain Executable Accuracy | Expression Instance Numeric Accuracy | Evidence parse failures | Evidence parse fail but numeric expr correct | Final answer accuracy (calc) |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        md.append(f"| {row['scope']} | {row['model']} | {row['executable_calculate_count']} | {fmt(row['strict_chain_executable_accuracy_calculate'])} | {fmt(row['expression_instance_numeric_accuracy_calculate'])} | {row['evidence_parse_failure_calculate_count']} | {row['evidence_parse_failure_expression_numeric_correct_count']} | {fmt(row['calculation_answer_accuracy'])} |")
    md += ['', '## Error / distinction taxonomy (held-out Structured 2,400)', '',
           '| Model | Category | Count | Denominator | Rate |', '|---|---|---:|---:|---:|']
    for row in tax_rows:
        if row['scope'] != 'heldout_structured_2400':
            continue
        md.append(f"| {row['model']} | {row['category']} | {row['count']} | {row['denominator']} | {fmt(row['rate'])} |")
    md += ['', '## Notes and boundaries', '',
           '- `tag_error_answer_correct` = strict schema fails while a unique compatible-tag answer is correct.',
           '- `evidence_expr_correct_answer_missing` = evidence and expression are correct but no explicit recoverable answer tag/value is present.',
           '- `operation_error_calculate` = calculate item where the generated expression is not semantically correct or executing the generated evidence+expression fails/mismatches the gold arithmetic reference; evidence_wrong is reported separately (categories may overlap).',
           '- `answer_present_no_complete_process` = a compatible answer is present but parseable structured process coverage is false; `answer_present_not_strict_schema` uses strict schema failure instead of parseable coverage.',
           '- `executor_correct_model_answer_wrong` and `executor_correct_answer_missing` explicitly expose cases where the executor result is right but the model did not generate a correct answer; these are NEVER included in Strict or Recoverable Answer Accuracy.',
           '- `expression_numeric_correct_evidence_parse_failed_calculate` reports expression-instance numerical correctness when evidence parsing failed (e.g., pure numeric expression); it is a supplementary capability diagnostic, not strict-chain execution and not a model-generated answer.',
           '- Canonical Structured reference is aggregated from canonical structured 750 + keyword structured 450 per model (1,200/model); it is not the same distribution as held-out Structured and is for diagnostic comparison only.',
           '- No final Clean/Official Test or ChartQAPro Holdout access; no new training; no claim about internal reasoning.', '']
    (OUT / 'output_protocol_audit_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    manifest = {'schema': 'e12_output_protocol_audit_v1', 'status': 'PROTOCOL_AUDIT_COMPLETE',
                'scopes': {k: {'n': len(v), 'models': sorted(set(r['_model'] for r in v))} for k, v in datasets.items()},
                'definitions': {'strict_accuracy': 'standard schema exact + explicit answer correct (no executor, no gold-based extraction)',
                                'recoverable_answer_accuracy': 'unique explicit answer from predefined compatible tags; gold never used to select field; ambiguous excluded',
                                'executable_accuracy': 'calculate only: execute model-generated evidence and expression and compare to gold arithmetic reference; not counted as model-generated answer',
                                'compatible_tags': [n for n, _ in COMPATIBLE_PATTERNS]},
                'summary_rows': len(summary_rows), 'taxonomy_rows': len(tax_rows), 'run_rows': len(run_rows),
                'files': {p.name: p.stat().st_size for p in sorted(OUT.glob('*')) if p.is_file() and p.name != 'output_protocol_audit_manifest.json'}}
    (OUT / 'output_protocol_audit_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'status': manifest['status'], 'scopes': manifest['scopes'], 'rows': manifest['summary_rows']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
