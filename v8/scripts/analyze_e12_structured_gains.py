#!/usr/bin/env python3
"""Structured-reasoning gain analysis reusing frozen E12 core predictions (no new inference)."""
import csv, json, statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
OUT = E / 'gain_analysis'
MODELS = ['E12_PAIRED', 'E12_CONTROL']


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


def write_jsonl(p, rows):
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pct(x, n):
    return x / n if n else None


def pctl(xs, p):
    xs = sorted(float(x) for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo = int(k); hi = min(lo + 1, len(xs) - 1); frac = k - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scored = {}
    for model in MODELS:
        d = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'canonical_direct_1050.jsonl')}
        s = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'canonical_structured_750.jsonl')}
        if len(s) != 750 or not set(s) <= set(d):
            raise ValueError((model, len(s), len(d)))
        scored[model] = (d, s)
    # 1) Direct->Structured transitions by operation and dataset
    trans_rows = []; dataset_rows = []; overall_rows = []
    for model in MODELS:
        d, s = scored[model]
        items = [(d[i], s[i]) for i in s]
        def group_row(label_key, label, pairs):
            n = len(pairs)
            dc = sum(1 for dr, sr in pairs if dr.get('answer_correct') is True)
            sc = sum(1 for dr, sr in pairs if sr.get('answer_correct') is True)
            gain = sum(1 for dr, sr in pairs if dr.get('answer_correct') is not True and sr.get('answer_correct') is True)
            loss = sum(1 for dr, sr in pairs if dr.get('answer_correct') is True and sr.get('answer_correct') is not True)
            both = sum(1 for dr, sr in pairs if dr.get('answer_correct') is True and sr.get('answer_correct') is True)
            neither = n - gain - loss - both
            return {
                'model': model, label_key: label, 'n': n,
                'direct_answer_acc': pct(dc, n), 'structured_answer_acc': pct(sc, n),
                'answer_acc_delta_structured_minus_direct': (pct(sc, n) - pct(dc, n)) if n else None,
                'direct_only_correct': loss, 'structured_only_gain': gain, 'both_correct': both, 'both_wrong': neither,
                'direct_answer_correct_n': dc, 'structured_answer_correct_n': sc,
                'structured_evidence_f1': mean([sr.get('evidence_f1') for dr, sr in pairs if sr.get('evidence_f1') is not None]),
                'structured_process_coverage': pct(sum(1 for dr, sr in pairs if sr.get('parseable_process_coverage') is True), n),
                'structured_semantic_process_fidelity': pct(sum(1 for dr, sr in pairs if sr.get('semantic_process_fidelity') is True), sum(1 for dr, sr in pairs if sr.get('semantic_process_fidelity') is not None)),
                'direct_process_coverage': pct(sum(1 for dr, sr in pairs if dr.get('parseable_process_coverage') is True), n),
            }
        overall_rows.append(group_row('scope', 'overall_process_750', items))
        ops = sorted({(sr.get('task_type'), sr.get('operation') or 'lookup') for dr, sr in items})
        for task, op in ops:
            subset = [(dr, sr) for dr, sr in items if (sr.get('task_type'), sr.get('operation') or 'lookup') == (task, op)]
            trans_rows.append({'model': model, 'task_type': task, 'operation': op, **{k: v for k, v in group_row('scope', 'operation', subset).items() if k != 'model'}})
        for ds in sorted({sr.get('dataset_group') for dr, sr in items}):
            subset = [(dr, sr) for dr, sr in items if sr.get('dataset_group') == ds]
            dataset_rows.append(group_row('dataset_group', ds, subset))
    write_csv(OUT / 'overall_transition.csv', overall_rows)
    write_csv(OUT / 'direct_to_structured_by_operation.csv', trans_rows)
    write_csv(OUT / 'direct_to_structured_by_dataset.csv', dataset_rows)
    # 2) Evidence/expression correctness vs answer correctness (structured)
    rel_rows = []
    for model in MODELS:
        d, s = scored[model]
        items = list(s.values())
        for factor, field in [('evidence_correct', 'evidence_correct'), ('semantic_process_fidelity', 'semantic_process_fidelity'),
                              ('original_process_fidelity', 'original_process_fidelity'), ('expression_semantic_correct', 'expression_semantic_correct')]:
            vals = [(r.get(field), r.get('answer_correct')) for r in items if r.get(field) is not None and r.get('answer_correct') is not None]
            if not vals:
                continue
            n = len(vals)
            ok = [a for f, a in vals if f is True]
            bad = [a for f, a in vals if f is False]
            rel_rows.append({
                'model': model, 'factor': factor, 'n': n,
                'factor_true_n': len(ok), 'factor_false_n': len(bad),
                'answer_acc_given_factor_true': pct(sum(1 for a in ok if a is True), len(ok)),
                'answer_acc_given_factor_false': pct(sum(1 for a in bad if a is True), len(bad)),
                'both_true': sum(1 for f, a in vals if f is True and a is True),
                'factor_true_answer_false': sum(1 for f, a in vals if f is True and a is False),
                'factor_false_answer_true': sum(1 for f, a in vals if f is False and a is True),
                'both_false': sum(1 for f, a in vals if f is False and a is False),
            })
    write_csv(OUT / 'factor_answer_relationship.csv', rel_rows)
    # 3) Expression executes correctly but model final answer wrong (calculate; structured)
    expr_rows = []
    for model in MODELS:
        d, s = scored[model]
        for r in s.values():
            if r.get('task_type') != 'calculate':
                continue
            if r.get('expression_instance_correct') is True and r.get('answer_correct') is not True:
                expr_rows.append({'model': model, 'eval_id': r['eval_id'], 'dataset_group': r.get('dataset_group'),
                                  'operation': r.get('operation'), 'gold_answer': r.get('gold_answer'),
                                  'parsed_answer': r.get('strict_parsed_answer') or r.get('parsed_answer'),
                                  'gold_expression': r.get('gold_expression'), 'pred_expression': r.get('expression'),
                                  'expression_semantic_correct': r.get('expression_semantic_correct'),
                                  'expression_instance_correct': r.get('expression_instance_correct'),
                                  'evidence_correct': r.get('evidence_correct'), 'raw_output': r.get('raw_output')})
    write_csv(OUT / 'expression_instance_correct_answer_wrong.csv', expr_rows)
    write_jsonl(OUT / 'expression_instance_correct_answer_wrong.jsonl', expr_rows)
    # 4) output token and latency cost
    cost_rows = []
    for model in MODELS:
        d, s = scored[model]
        pairs = [(d[i], s[i]) for i in s]
        def metrics(sel, label, key):
            dt = [dr.get('output_tokens') for dr, sr in sel]; st = [sr.get('output_tokens') for dr, sr in sel]
            dl = [dr.get('latency_ms') for dr, sr in sel]; sl = [sr.get('latency_ms') for dr, sr in sel]
            tok_d = mean(dt); tok_s = mean(st); lat_d = mean(dl); lat_s = mean(sl)
            return {
                'model': model, 'scope': key, 'group': label, 'n': len(sel),
                'direct_output_tokens_mean': tok_d, 'direct_output_tokens_median': statistics.median([x for x in dt if x is not None]) if any(x is not None for x in dt) else None,
                'structured_output_tokens_mean': tok_s, 'structured_output_tokens_median': statistics.median([x for x in st if x is not None]) if any(x is not None for x in st) else None,
                'output_token_delta_structured_minus_direct': (tok_s - tok_d) if tok_s is not None and tok_d is not None else None,
                'output_token_ratio_structured_over_direct': (tok_s / tok_d) if tok_s is not None and tok_d else None,
                'direct_latency_ms_mean': lat_d, 'structured_latency_ms_mean': lat_s,
                'latency_ms_delta_structured_minus_direct': (lat_s - lat_d) if lat_s is not None and lat_d is not None else None,
                'direct_latency_ms_median': statistics.median([x for x in dl if x is not None]) if any(x is not None for x in dl) else None,
                'structured_latency_ms_median': statistics.median([x for x in sl if x is not None]) if any(x is not None for x in sl) else None,
                'direct_latency_ms_p90': pctl(dl, 0.9), 'structured_latency_ms_p90': pctl(sl, 0.9),
            }
        cost_rows.append(metrics(pairs, 'overall_process_750', 'overall'))
        for task in sorted({sr.get('task_type') for dr, sr in pairs}):
            cost_rows.append(metrics([(dr, sr) for dr, sr in pairs if sr.get('task_type') == task], task, 'task_type'))
        for op in sorted({sr.get('operation') or 'lookup' for dr, sr in pairs}):
            cost_rows.append(metrics([(dr, sr) for dr, sr in pairs if (sr.get('operation') or 'lookup') == op], op, 'operation'))
    write_csv(OUT / 'token_latency_cost.csv', cost_rows)
    # summary report
    md = ['# E12 structured-reasoning gain analysis (existing frozen predictions)', '',
          'Reuses scored E12 core predictions: Direct 1,050 and Structured 750 (Stage3 Original/Paraphrase, H-full, H-lookup). No new inference/training; no final test/holdout access.', '',
          '## Direct → Structured per-question transitions (process 750)', '']
    md += ['| Model | Direct acc | Structured acc | Delta | Structured-only gains | Direct-only losses | Both correct | Both wrong | Structured process coverage |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in overall_rows:
        md.append(f"| {r['model']} | {r['direct_answer_acc']:.4f} | {r['structured_answer_acc']:.4f} | {r['answer_acc_delta_structured_minus_direct']:+.4f} | {r['structured_only_gain']} | {r['direct_only_correct']} | {r['both_correct']} | {r['both_wrong']} | {r['structured_process_coverage']:.4f} |")
    md += ['', '## By operation', '', '| Model | Operation | N | Direct acc | Structured acc | Delta | Gains | Losses | Structured Evidence F1 | Structured process cov |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in trans_rows:
        md.append(f"| {r['model']} | {r['operation']} | {r['n']} | {r['direct_answer_acc']:.4f} | {r['structured_answer_acc']:.4f} | {r['answer_acc_delta_structured_minus_direct']:+.4f} | {r['structured_only_gain']} | {r['direct_only_correct']} | {r['structured_evidence_f1']:.4f} | {r['structured_process_coverage']:.4f} |")
    md += ['', '## Evidence / process correctness vs final answer correctness (Structured)', '', '| Model | Factor | N | P(answer correct | factor true) | P(answer correct | factor false) | factor true & answer false | factor false & answer true |', '|---|---|---:|---:|---:|---:|---:|']
    for r in rel_rows:
        f1 = '—' if r['answer_acc_given_factor_true'] is None else f"{r['answer_acc_given_factor_true']:.4f}"
        f2 = '—' if r['answer_acc_given_factor_false'] is None else f"{r['answer_acc_given_factor_false']:.4f}"
        md.append(f"| {r['model']} | {r['factor']} | {r['n']} | {f1} | {f2} | {r['factor_true_answer_false']} | {r['factor_false_answer_true']} |")
    md += ['', '## Expression executes correctly but final answer wrong (Structured calculate)', '']
    for model in MODELS:
        rows = [r for r in expr_rows if r['model'] == model]
        calc_n = sum(1 for r in scored[model][1].values() if r.get('task_type') == 'calculate')
        md.append(f"- {model}: **{len(rows)}/{calc_n}** calculate structured outputs have `expression_instance_correct=True` but `answer_correct=False` (see `expression_instance_correct_answer_wrong.jsonl`).")
    md += ['', '## Output-token and latency cost of Structured vs Direct (matched process 750)', '', '| Model | Scope | Group | N | Direct mean tokens | Structured mean tokens | Token delta | Token ratio | Direct mean latency ms | Structured mean latency ms | Latency delta ms |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in cost_rows:
        if r['scope'] in ('overall', 'task_type'):
            md.append(f"| {r['model']} | {r['scope']} | {r['group']} | {r['n']} | {r['direct_output_tokens_mean']:.1f} | {r['structured_output_tokens_mean']:.1f} | {r['output_token_delta_structured_minus_direct']:+.1f} | {r['output_token_ratio_structured_over_direct']:.2f}x | {r['direct_latency_ms_mean']:.0f} | {r['structured_latency_ms_mean']:.0f} | {r['latency_ms_delta_structured_minus_direct']:+.0f} |")
    md += ['', '## Interpretation boundaries', '',
           '- Direct and Structured scores come from distinct prompts for the same frozen items. This is a behavioral output-mode intervention, not proof about internal reasoning.',
           '- Latency was collected during concurrent evaluation on shared GPUs and is approximate; token counts are exact output-token counts from generation. Structured emits extra process tags/evidence/expression tokens and therefore has a larger token/latency cost.',
           '- Evidence/expression correctness relationships are associational and on seen diagnostic sets; single seed42; no final test/holdout access.', '']
    (OUT / 'gain_analysis_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    manifest = {'schema': 'e12_gain_analysis_v1', 'status': 'COMPLETE_REUSED_PREDICTIONS_NO_NEW_INFERENCE',
                'source_predictions': [f"v8/reports/e12_eval/predictions/{m}/canonical_{r}.jsonl" for m in MODELS for r in ('direct_1050', 'structured_750')],
                'rows': {'transition_overall': len(overall_rows), 'transition_operation': len(trans_rows), 'transition_dataset': len(dataset_rows),
                         'factor_answer_relationship': len(rel_rows), 'expression_correct_answer_wrong': len(expr_rows), 'cost': len(cost_rows)},
                'files': {p.name: p.stat().st_size for p in sorted(OUT.glob('*')) if p.is_file() and p.name != 'gain_analysis_manifest.json'}}
    (OUT / 'gain_analysis_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'status': manifest['status'], 'rows': manifest['rows']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
