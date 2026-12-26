#!/usr/bin/env python3
"""Phase B: rescore existing raw outputs (no inference) with Metric v2 and build audits."""
import csv, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v7/reports/metric_v2'
sys.path.insert(0, str(ROOT / 'v7/scripts'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'v6/scripts'))
sys.path.insert(0, str(ROOT / 'v5/d6'))
import metric_v2 as mv
from chart_eval import get_tag, parse_evidence

MODELS = ['E10_A', 'E10_B']
HIST_MODELS = ['E9', 'E10_A', 'E10_B']
DATASETS = ['h_full', 'h_lookup', 'dev300']
PROMPTS_STAGE1 = ['direct', 'p2', 'p3']
PROMPTS_STAGE2 = ['D3', 'D4']
BOOT_B = 10000
BOOT_SEED = 42
S3_GROUPS = ['Overall_150', 'Lookup_75', 'Calculate_75', 'Difference_19', 'Sum_19', 'Average_19', 'Ratio_18']


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def write_csv(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8'); return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k))) for k in fields})


def ratio_rate(v):
    return v.get('rate') if isinstance(v, dict) and 'rate' in v else v


def flatten_summary(s):
    out = {'n': s['n'], 'n_gold_process': s['n_gold_process'], 'lookup_n': s['lookup_n'], 'calculate_n': s['calculate_n']}
    for k, v in s.items():
        if k in ('n', 'n_gold_process', 'lookup_n', 'calculate_n', '_counts', 'evidence_f1'): continue
        if isinstance(v, dict):
            if 'rate' in v:
                out[k] = ratio_rate(v)
                out[k + '_num'] = v.get('numerator')
                out[k + '_den'] = v.get('denominator')
            elif 'mean' in v:
                out[k] = v.get('mean')
                out[k + '_n'] = v.get('n')
            else:
                out[k] = v
        else:
            out[k] = v
    ev = s.get('evidence_f1')
    if isinstance(ev, dict):
        out['evidence_f1'] = ev.get('mean'); out['evidence_f1_n'] = ev.get('n')
    for k, v in (s.get('_counts') or {}).items():
        out['count_' + k] = v
    for k in ['variable_alignment_status_counts', 'expression_state_counts', 'semantic_recovery_reason_counts']:
        if k in s:
            out[k] = s[k]
    return out


def truth_records():
    h_full = load_jsonl(ROOT / 'v4/data/h_full_300.jsonl')
    h_lookup = load_jsonl(ROOT / 'v6/manifests/h_lookup.jsonl')
    dev = load_jsonl(ROOT / 'data/processed/dev_300/dev_300.jsonl')
    out = {}
    for ds, rows, task in [('h_full', h_full, 'calculate'), ('h_lookup', h_lookup, 'lookup'), ('dev300', dev, None)]:
        d = {}
        for r in rows:
            rec = dict(r)
            rec['_task_label'] = task if task is not None else None
            if ds == 'h_full': rec['_task_label'] = 'calculate'
            if ds == 'h_lookup': rec['_task_label'] = 'lookup'
            d[r['id']] = rec
        out[ds] = d
    return out


def score_rows(raw_rows, truth_map, prompt):
    items = []
    for p in raw_rows:
        rid = p['id']
        t = truth_map[rid]
        rec = {'id': rid, 'question': t.get('question', p.get('question', '')), 'answer': t.get('answer', p.get('gold', '')),
               'evidence': t.get('evidence', []), 'expression': t.get('expression', '') if 'expression' in t else None,
               '_task_label': t.get('_task_label')}
        raw = p.get('raw_output') or ''
        item = mv.score_raw_v2(rec, raw, prompt)
        item.update({'id': rid, 'dataset': p.get('dataset', ''), 'prompt': p.get('prompt', prompt),
                     'question': rec['question'], 'gold': rec['answer'], 'raw_output': raw,
                     'source_file_hint': p.get('source_raw_file', '')})
        items.append(item)
    return items


def load_stage3():
    final = load_jsonl(ROOT / 'v6/data/e10_stage3/final/paired_eval_150.jsonl')
    final_by = {r['pair_id']: r for r in final}
    items = {}
    meta = {}
    for model in MODELS:
        for variant in ['original', 'paraphrase']:
            path = ROOT / f'v6/reports/e10_stage3/paired_eval/predictions/{model}_{variant}.jsonl'
            rows = load_jsonl(path)
            for r in rows:
                f = final_by[r['pair_id']]
                rec = {'id': f['pair_id'], 'question': r['question'], 'answer': f['gold_answer'], 'evidence': f['gold_evidence'],
                       'expression': f['gold_expression'], '_task_label': f['task_type']}
                it = mv.score_raw_v2(rec, r['raw_output'], 'D2_training_prompt')
                it.update({'pair_id': f['pair_id'], 'original_id': f['original_id'], 'parent_chart_id': f['parent_chart_id'],
                           'model': model, 'variant': variant, 'task_type': f['task_type'], 'operation': f['operation'],
                           'chart_type': f['chart_type'], 'question': r['question'], 'gold': f['gold_answer'],
                           'raw_output': r['raw_output'], 'review_status': f['review_status'], 'sensitivity_eligible': f['sensitivity_eligible']})
                items[(model, variant, f['pair_id'])] = it
                meta[f['pair_id']] = f
    return items, final, final_by


def paired_stats(orig_vals, para_vals, parents):
    d = np.array(para_vals, dtype=float) - np.array(orig_vals, dtype=float)
    cl = defaultdict(list)
    for i, p in enumerate(parents): cl[p].append(i)
    clusters = list(cl.values()); k = len(clusters)
    sums = np.array([d[idx].sum() for idx in clusters]); ns = np.array([len(idx) for idx in clusters])
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, k, size=(BOOT_B, k))
    vals = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
    a = np.asarray(orig_vals, dtype=bool); b = np.asarray(para_vals, dtype=bool)
    corr = int(np.sum((~a) & b)); deg = int(np.sum(a & (~b)))
    disc = corr + deg
    p = float(binomtest(corr, disc, 0.5, alternative='two-sided').pvalue) if disc else 1.0
    return {'n': len(d), 'original': float(np.mean(orig_vals)) if len(orig_vals) else None,
            'paraphrase': float(np.mean(para_vals)) if len(para_vals) else None,
            'delta_paraphrase_minus_original': float(np.mean(d)) if len(d) else None,
            'ci95_low': float(np.percentile(vals, 2.5)) if len(d) else None,
            'ci95_high': float(np.percentile(vals, 97.5)) if len(d) else None,
            'n_clusters': k, 'corrected': corr, 'degraded': deg, 'mcnemar_p_exact': p}


def stage3_group_ids(final, group):
    if group == 'Overall_150': return [r['pair_id'] for r in final]
    if group == 'Lookup_75': return [r['pair_id'] for r in final if r['task_type'] == 'lookup']
    if group == 'Calculate_75': return [r['pair_id'] for r in final if r['task_type'] == 'calculate']
    if group == 'Difference_19': return [r['pair_id'] for r in final if r['operation'] == 'difference']
    if group == 'Sum_19': return [r['pair_id'] for r in final if r['operation'] == 'sum']
    if group == 'Average_19': return [r['pair_id'] for r in final if r['operation'] == 'average']
    if group == 'Ratio_18': return [r['pair_id'] for r in final if r['operation'] == 'ratio']
    if group == 'Sensitivity_148': return [r['pair_id'] for r in final if r['sensitivity_eligible']]
    raise ValueError(group)


def item_metric_value(item, metric):
    if metric == 'raw_process_coverage': return float(bool(item.get('raw_process_coverage')))
    if metric == 'parseable_process_coverage': return float(bool(item.get('parseable_process_coverage')))
    if metric == 'raw_plan_process_coverage': return float(bool(item.get('raw_plan_process_coverage')))
    if metric == 'strict_format_rate': return float(bool(item.get('strict_format_valid')))
    if metric == 'evidence_f1': return float(item.get('evidence_f1') or 0.0)
    if metric == 'original_expression_exact_accuracy': return float(bool(item.get('original_expression_exact_correct')))
    if metric == 'aligned_expression_exact_accuracy': return float(bool(item.get('aligned_expression_exact_correct')))
    if metric == 'expression_semantic_accuracy': return float(bool(item.get('expression_semantic_correct')))
    if metric == 'expression_instance_accuracy': return float(bool(item.get('expression_instance_correct')))
    if metric == 'lookup_empty_expression_accuracy': return float(bool(item.get('expression_semantic_correct')))
    if metric == 'original_process_fidelity': return float(bool(item.get('original_process_fidelity')))
    if metric == 'plan_aware_process_fidelity': return float(bool(item.get('plan_aware_process_fidelity')))
    if metric == 'semantic_process_fidelity': return float(bool(item.get('semantic_process_fidelity')))
    if metric == 'semantic_plan_aware_fidelity': return float(bool(item.get('semantic_plan_aware_fidelity')))
    raise KeyError(metric)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = truth_records()
    # ---- historical Stage 1 + Stage 2 ----
    hist_items = []
    hist_meta = []
    for model in HIST_MODELS:
        for ds in DATASETS:
            tmap = truth[ds]
            for proto in PROMPTS_STAGE1:
                path = ROOT / f'v6/reports/e10_stage1_eval/predictions/{model}/{ds}_{proto}.jsonl'
                raw_rows = load_jsonl(path)
                if len(raw_rows) != len(tmap):
                    raise ValueError(f'count mismatch {path}: {len(raw_rows)} vs {len(tmap)}')
                prompt = 'D2_training_prompt' if proto == 'direct' else proto.upper()
                items = score_rows(raw_rows, tmap, prompt)
                for it in items: it.update({'source_family': 'stage1', 'model': model, 'dataset': ds, 'prompt': proto})
                hist_items += items
                hist_meta.append((f'stage1|{model}|{ds}|{proto}', items))
    for model in HIST_MODELS:
        for ds in DATASETS:
            tmap = truth[ds]
            for prompt in PROMPTS_STAGE2:
                path = ROOT / f'v6/reports/e10_stage3/metric_audit/raw_predictions/{model}/{ds}_{prompt}.jsonl'
                raw_rows = load_jsonl(path)
                if len(raw_rows) != len(tmap):
                    raise ValueError(f'count mismatch {path}: {len(raw_rows)} vs {len(tmap)}')
                items = score_rows(raw_rows, tmap, prompt)
                for it in items: it.update({'source_family': 'stage2', 'model': model, 'dataset': ds, 'prompt': prompt})
                hist_items += items
                hist_meta.append((f'stage2|{model}|{ds}|{prompt}', items))

    hist_rows = []
    for key, items in hist_meta:
        fam, model, ds, proto = key.split('|')
        s = flatten_summary(mv.summarize_v2(items))
        hist_rows.append({'source_family': fam, 'model': model, 'dataset': ds, 'prompt': proto,
                          'task_group': 'all', 'source_key': key, **s})
    write_csv(OUT / 'historical_metrics.csv', hist_rows)

    # ---- Stage 3 ----
    s3_items, final, final_by = load_stage3()
    stage3_rows = []
    for model in MODELS:
        for variant in ['original', 'paraphrase']:
            for group in S3_GROUPS:
                ids = stage3_group_ids(final, group)
                items = [s3_items[(model, variant, pid)] for pid in ids]
                s = flatten_summary(mv.summarize_v2(items))
                stage3_rows.append({'model': model, 'variant': variant, 'group': group, 'group_n': len(ids), **s})
    write_csv(OUT / 'stage3_metrics_v2.csv', stage3_rows)

    # paired changes field + groups incl sensitivity 148
    pair_rows = []
    paired_metrics = [
        ('raw_process_coverage', 'binary', 'all'), ('parseable_process_coverage', 'binary', 'all'),
        ('raw_plan_process_coverage', 'binary', 'all'), ('strict_format_rate', 'binary', 'all'),
        ('evidence_f1', 'continuous', 'gold_evidence'),
        ('original_expression_exact_accuracy', 'binary', 'calculate'), ('aligned_expression_exact_accuracy', 'binary', 'calculate'),
        ('expression_semantic_accuracy', 'binary', 'calculate'), ('expression_instance_accuracy', 'binary', 'calculate'),
        ('lookup_empty_expression_accuracy', 'binary', 'lookup'),
        ('original_process_fidelity', 'binary', 'gold_process'), ('plan_aware_process_fidelity', 'binary', 'gold_process'),
        ('semantic_process_fidelity', 'binary', 'gold_process'), ('semantic_plan_aware_fidelity', 'binary', 'gold_process'),
    ]
    groups = S3_GROUPS + ['Sensitivity_148']
    for model in MODELS:
        for group in groups:
            base_ids = stage3_group_ids(final, group)
            for metric, mtype, domain in paired_metrics:
                ids = []
                for pid in base_ids:
                    o = s3_items[(model, 'original', pid)]; p = s3_items[(model, 'paraphrase', pid)]
                    if domain == 'gold_evidence' and o.get('evidence_f1') is None: continue
                    if domain == 'calculate' and o.get('task_type') != 'calculate': continue
                    if domain == 'lookup' and o.get('task_type') != 'lookup': continue
                    if domain == 'gold_process' and o.get('original_process_fidelity') is None: continue
                    ids.append(pid)
                if not ids: continue
                ov = [item_metric_value(s3_items[(model, 'original', pid)], metric) for pid in ids]
                pv = [item_metric_value(s3_items[(model, 'paraphrase', pid)], metric) for pid in ids]
                parents = [final_by[pid]['parent_chart_id'] for pid in ids]
                st = paired_stats(ov, pv, parents)
                row = {'model': model, 'group': group, 'metric': metric, 'metric_type': mtype, 'domain': domain,
                       'n': st['n'], 'original_value': st['original'], 'paraphrase_value': st['paraphrase'],
                       'delta_paraphrase_minus_original': st['delta_paraphrase_minus_original'],
                       'ci95_low': st['ci95_low'], 'ci95_high': st['ci95_high'], 'bootstrap_B': BOOT_B, 'bootstrap_seed': BOOT_SEED,
                       'cluster_unit': 'parent_chart_id', 'n_clusters': st['n_clusters'],
                       'mcnemar_corrected': st['corrected'] if mtype == 'binary' else None,
                       'mcnemar_degraded': st['degraded'] if mtype == 'binary' else None,
                       'mcnemar_p_exact': st['mcnemar_p_exact'] if mtype == 'binary' else None}
                pair_rows.append(row)
    write_csv(OUT / 'stage3_paired_comparison_v2.csv', pair_rows)

    # expression alignment cases + semantic recovery cases
    align_rows = []
    rec_rows = []
    for model in MODELS:
        for variant in ['original', 'paraphrase']:
            for r in final:
                it = s3_items[(model, variant, r['pair_id'])]
                if it.get('task_type') != 'calculate': continue
                is_rec = bool(it.get('expression_semantic_correct') and not it.get('original_expression_exact_correct'))
                is_case = bool(it.get('variable_alignment_status') in ('ambiguous', 'alignment_failed') or
                               it.get('expression_semantic_correct') != it.get('original_expression_exact_correct') or
                               it.get('abs_difference_variant') or it.get('aligned_expression_exact_correct') != it.get('original_expression_exact_correct'))
                if is_rec:
                    rec_rows.append({
                        'model': model, 'variant': variant, 'pair_id': r['pair_id'], 'operation': r['operation'],
                        'question': it.get('question'), 'gold_expression': r['gold_expression'],
                        'pred_expression': (get_tag(it.get('raw_output') or '', 'expression') or '').strip(),
                        'pred_evidence_raw': (get_tag(it.get('raw_output') or '', 'evidence') or ''),
                        'gold_evidence': r['gold_evidence'], 'variable_alignment_status': it.get('variable_alignment_status'),
                        'alignment_reason': it.get('variable_alignment_reason'), 'variable_mapping': it.get('variable_mapping'),
                        'original_expression_exact_correct': it.get('original_expression_exact_correct'),
                        'aligned_expression_exact_correct': it.get('aligned_expression_exact_correct'),
                        'expression_semantic_correct': it.get('expression_semantic_correct'),
                        'expression_instance_correct': it.get('expression_instance_correct'),
                        'semantic_recovery_reason': it.get('semantic_recovery_reason'),
                        'raw_output': it.get('raw_output'),
                    })
                if is_case:
                    align_rows.append({
                        'model': model, 'variant': variant, 'pair_id': r['pair_id'], 'operation': r['operation'],
                        'question': it.get('question'), 'gold_expression': r['gold_expression'],
                        'pred_expression': (get_tag(it.get('raw_output') or '', 'expression') or '').strip(),
                        'pred_evidence_raw': (get_tag(it.get('raw_output') or '', 'evidence') or ''),
                        'variable_alignment_status': it.get('variable_alignment_status'), 'alignment_reason': it.get('variable_alignment_reason'),
                        'variable_mapping': it.get('variable_mapping'),
                        'original_expression_exact_correct': it.get('original_expression_exact_correct'),
                        'aligned_expression_exact_correct': it.get('aligned_expression_exact_correct'),
                        'expression_semantic_correct': it.get('expression_semantic_correct'),
                        'expression_instance_correct': it.get('expression_instance_correct'),
                        'abs_difference_variant': it.get('abs_difference_variant'),
                        'direction_sensitive': it.get('direction_sensitive'),
                        'semantic_recovery_reason': it.get('semantic_recovery_reason'),
                        'raw_output': it.get('raw_output'),
                    })
    write_csv(OUT / 'expression_alignment_cases.csv', align_rows)
    write_csv(OUT / 'semantic_recovery_cases.csv', rec_rows)

    # common subset analysis
    common_rows = []
    subset_defs = {
        'both_raw_process_generated': lambda o, p: bool(o.get('raw_process_coverage')) and bool(p.get('raw_process_coverage')),
        'both_parseable_evidence': lambda o, p: bool(o.get('evidence_parse_valid')) and bool(p.get('evidence_parse_valid')),
        'both_evidence_correct': lambda o, p: bool(o.get('evidence_correct')) and bool(p.get('evidence_correct')),
    }
    common_metrics = [('answer_accuracy', 'answer_correct', 'all'), ('evidence_f1', 'evidence_f1', 'gold_evidence'),
                      ('raw_process_coverage', 'raw_process_coverage', 'all'), ('parseable_process_coverage', 'parseable_process_coverage', 'all'),
                      ('original_expression_exact_accuracy', 'original_expression_exact_correct', 'calculate'),
                      ('aligned_expression_exact_accuracy', 'aligned_expression_exact_correct', 'calculate'),
                      ('expression_semantic_accuracy', 'expression_semantic_correct', 'calculate'),
                      ('expression_instance_accuracy', 'expression_instance_correct', 'calculate'),
                      ('original_process_fidelity', 'original_process_fidelity', 'gold_process'),
                      ('semantic_process_fidelity', 'semantic_process_fidelity', 'gold_process')]
    for model in MODELS:
        for sname, pred in subset_defs.items():
            ids = [r['pair_id'] for r in final if pred(s3_items[(model, 'original', r['pair_id'])], s3_items[(model, 'paraphrase', r['pair_id'])])]
            for mname, field, domain in common_metrics:
                def applicable(it):
                    if domain == 'calculate': return it.get('task_type') == 'calculate'
                    if domain == 'gold_process': return it.get('original_process_fidelity') is not None
                    if domain == 'gold_evidence': return it.get('evidence_f1') is not None
                    return True
                use = [pid for pid in ids if applicable(s3_items[(model, 'original', pid)]) and applicable(s3_items[(model, 'paraphrase', pid)])]
                if not use: continue
                if field == 'evidence_f1':
                    ovals = [float(s3_items[(model, 'original', pid)].get('evidence_f1') or 0.0) for pid in use]
                    pvals = [float(s3_items[(model, 'paraphrase', pid)].get('evidence_f1') or 0.0) for pid in use]
                else:
                    ovals = [float(bool(s3_items[(model, 'original', pid)].get(field))) for pid in use]
                    pvals = [float(bool(s3_items[(model, 'paraphrase', pid)].get(field))) for pid in use]
                common_rows.append({'model': model, 'common_subset': sname, 'n_subset_pairs': len(ids), 'metric': mname,
                                    'n_metric_applicable': len(use), 'original_value': float(np.mean(ovals)),
                                    'paraphrase_value': float(np.mean(pvals)),
                                    'delta_paraphrase_minus_original': float(np.mean(np.array(pvals) - np.array(ovals)))})
    write_csv(OUT / 'common_subset_analysis.csv', common_rows)

    # difference direction audit
    diff_rows = []
    dir_re = re.compile(r'\b(more|less|higher|lower|larger|smaller|greater|exceed|exceeds|above|below|increase|decrease|than)\b', flags=re.I)

    def diff_gold_stats(rows, source, model='', prompt='', row_type='gold_audit'):
        n = len(rows); gt = lt = eq = 0; g_ab = g_abs = g_other = 0; dir_exp = 0; dir_imp = 0
        for r in rows:
            ev = r.get('evidence') or []
            vals = []
            for e in ev:
                try: vals.append(float(e.get('value')))
                except Exception: pass
            if len(vals) >= 2:
                a, b = vals[0], vals[1]
                if abs(a - b) <= 1e-12: eq += 1
                elif a > b: gt += 1
                else: lt += 1
            expr = str(r.get('expression', '') or '')
            norm = expr.replace(' ', '').lower()
            if norm == 'a-b': g_ab += 1
            elif norm in ('abs(a-b)', 'abs(b-a)'): g_abs += 1
            elif norm: g_other += 1
            q = str(r.get('question', '') or '')
            if dir_re.search(q): dir_exp += 1
            else: dir_imp += 1
        diff_rows.append({'row_type': row_type, 'source': source, 'model': model, 'prompt': prompt, 'n_difference': n,
                          'a_gt_b': gt, 'a_lt_b': lt, 'a_eq_b': eq,
                          'gold_a_minus_b': g_ab, 'gold_abs_a_minus_b': g_abs, 'gold_other_expression': g_other,
                          'nl_direction_explicit': dir_exp, 'nl_direction_not_explicit': dir_imp,
                          'pred_abs_difference_count': '', 'pred_abs_difference_rate_all_difference': '',
                          'pred_valid_arithmetic_expression_count': '', 'pred_abs_difference_rate_valid_expression': '',
                          'note': ''})

    # training data gold difference
    train_idx = load_jsonl(ROOT / 'v6/manifests/e10_a_index.jsonl')
    train_data = load_jsonl(ROOT / 'v6/data/e10_a.jsonl')
    train_diff = []
    for i, idx in enumerate(train_idx):
        if idx.get('operation') != 'difference': continue
        tgt = train_data[i]['messages'][1]['content']
        ev_text = get_tag(tgt, 'evidence')
        try: ev = parse_evidence(ev_text, allow_empty=False)
        except Exception: ev = []
        train_diff.append({'id': idx['sample_id'], 'evidence': ev, 'expression': get_tag(tgt, 'expression') or '', 'question': idx.get('question', '')})
    diff_gold_stats(train_diff, 'E10-A training synthetic', row_type='gold_audit')
    # H-full gold difference
    h_diff = [r for r in truth['h_full'].values() if r.get('operation') == 'difference']
    diff_gold_stats(h_diff, 'H-full gold', row_type='gold_audit')
    # Stage3 gold difference (H-full subset)
    s3_diff_final = [r for r in final if r['operation'] == 'difference']
    diff_gold_stats([{'id': r['pair_id'], 'evidence': r['gold_evidence'], 'expression': r['gold_expression'], 'question': r['original_question']} for r in s3_diff_final], 'Stage3 difference (original question)', row_type='gold_audit')
    diff_gold_stats([{'id': r['pair_id'], 'evidence': r['gold_evidence'], 'expression': r['gold_expression'], 'question': r['final_paraphrase']} for r in s3_diff_final], 'Stage3 difference (paraphrase question)', row_type='gold_audit')
    # H-full historical predictions abs audit
    hist_by_combo = {key: items for key, items in hist_meta}
    diff_truth_ids = {r['id'] for r in h_diff}
    for key, items in hist_by_combo.items():
        fam, model, ds, proto = key.split('|')
        if ds != 'h_full': continue
        sub = [x for x in items if x['id'] in diff_truth_ids]
        valid = [x for x in sub if x.get('expression_state') == 'valid_arithmetic']
        abs_n = sum(1 for x in valid if x.get('abs_difference_variant'))
        diff_rows.append({'row_type': 'prediction_abs_audit', 'source': f'{fam}_h_full_predictions', 'model': model, 'prompt': proto,
                          'n_difference': len(sub), 'a_gt_b': '', 'a_lt_b': '', 'a_eq_b': '',
                          'gold_a_minus_b': '', 'gold_abs_a_minus_b': '', 'gold_other_expression': '',
                          'nl_direction_explicit': '', 'nl_direction_not_explicit': '',
                          'pred_abs_difference_count': abs_n,
                          'pred_abs_difference_rate_all_difference': (abs_n / len(sub) if sub else None),
                          'pred_valid_arithmetic_expression_count': len(valid),
                          'pred_abs_difference_rate_valid_expression': (abs_n / len(valid) if valid else None),
                          'note': 'predicted expressions parsed from existing raw_output; abs(a-b) variant counted only if valid arithmetic'})
    # Stage3 model abs audit
    for model in MODELS:
        for variant in ['original', 'paraphrase']:
            sub = [s3_items[(model, variant, r['pair_id'])] for r in s3_diff_final]
            valid = [x for x in sub if x.get('expression_state') == 'valid_arithmetic']
            abs_n = sum(1 for x in valid if x.get('abs_difference_variant'))
            diff_rows.append({'row_type': 'prediction_abs_audit', 'source': f'stage3_difference_{model}_{variant}', 'model': model, 'prompt': 'Direct', 'n_difference': len(sub),
                              'a_gt_b': '', 'a_lt_b': '', 'a_eq_b': '', 'gold_a_minus_b': '', 'gold_abs_a_minus_b': '', 'gold_other_expression': '',
                              'nl_direction_explicit': '', 'nl_direction_not_explicit': '',
                              'pred_abs_difference_count': abs_n,
                              'pred_abs_difference_rate_all_difference': (abs_n / len(sub) if sub else None),
                              'pred_valid_arithmetic_expression_count': len(valid),
                              'pred_abs_difference_rate_valid_expression': (abs_n / len(valid) if valid else None),
                              'note': 'Stage3 frozen difference subset (n=19); valid arithmetic expression denominator shown separately'})
    write_csv(OUT / 'difference_direction_audit.csv', diff_rows)

    # quick summaries for report
    def get_s3(model, variant, group, field):
        for r in stage3_rows:
            if r['model'] == model and r['variant'] == variant and r['group'] == group:
                return r.get(field)
        return None
    expected = {
        'E10_A|original': {'raw_process_coverage': 139, 'parseable_process_coverage': 139},
        'E10_A|paraphrase': {'raw_process_coverage': 54, 'parseable_process_coverage': 51},
        'E10_B|original': {'raw_process_coverage': 150, 'parseable_process_coverage': 150},
        'E10_B|paraphrase': {'raw_process_coverage': 65, 'parseable_process_coverage': 51},
    }
    raw_check = {}
    for key, exp in expected.items():
        model, variant = key.split('|')
        raw_check[key] = {k: {'value': get_s3(model, variant, 'Overall_150', k + '_num'), 'expected': v} for k, v in exp.items()}
    rec_counts = {}
    for model in MODELS:
        for variant in ['original', 'paraphrase']:
            rec_counts[f'{model}|{variant}'] = sum(1 for x in rec_rows if x['model'] == model and x['variant'] == variant)
    summary = {
        'schema': 'v7_metric_v2_audit_summary_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'raw_coverage_expected_check': raw_check,
        'semantic_recovery_counts': rec_counts,
        'semantic_recovery_expected_min': {'E10_A|original': 9, 'E10_A|paraphrase': 4, 'E10_B|original': 10, 'E10_B|paraphrase': 3},
        'n_historical_metric_rows': len(hist_rows),
        'n_stage3_metric_rows': len(stage3_rows),
        'n_paired_rows': len(pair_rows),
        'n_alignment_case_rows': len(align_rows),
        'n_recovery_case_rows': len(rec_rows),
        'n_common_subset_rows': len(common_rows),
        'difference_audit_rows': len(diff_rows),
        'unit_test_file': 'v7/reports/metric_v2/unit_test_results.txt',
        'inputs': {'stage3_predictions': {m: {v: sha(ROOT / f'v6/reports/e10_stage3/paired_eval/predictions/{m}_{v}.jsonl') for v in ['original', 'paraphrase']} for m in MODELS},
                   'stage1_prediction_files_count': 27, 'stage2_raw_recovered_files_count': 18},
    }
    (OUT / 'audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
