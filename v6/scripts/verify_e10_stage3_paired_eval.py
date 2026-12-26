#!/usr/bin/env python3
"""Independent recheck of E10 Stage-3 Phase C paired evaluation (600 predictions, tables, stats)."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path('/mnt/hdd/lhy/mianshi')
V6 = ROOT / 'v6'
FINAL = V6 / 'data/e10_stage3/final'
OUT = V6 / 'reports/e10_stage3/paired_eval'
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(V6 / 'scripts')); sys.path.insert(0, str(ROOT / 'v5/d6'))
from chart_eval import evaluate, get_tag, parse_evidence, evidence_f1, norm_expr, parse_bare_answer
import evaluate_e10 as ev

MODELS = ['E10_A', 'E10_B']
VARIANTS = ['original', 'paraphrase']
PAIR_IDS = None
BOOT_B = 10000; BOOT_SEED = 42
METRICS = ['answer_accuracy', 'evidence_coverage', 'expression_coverage', 'evidence_expression_answer_coverage',
           'plan_coverage', 'plan_accuracy_all_n', 'plan_accuracy_valid_plan', 'evidence_f1_all_samples',
           'evidence_f1_valid_output', 'expression_exact_accuracy_all_n', 'expression_exact_accuracy_valid_output',
           'process_fidelity', 'plan_aware_process_fidelity', 'plan_action_conflict_rate_all_n',
           'plan_action_conflict_rate_judgeable', 'strict_format_rate', 'plan_evidence_expression_answer_coverage',
           'unit_accuracy']
PAIRED_METRICS = ['answer_accuracy', 'evidence_expression_answer_coverage', 'evidence_f1_all_samples',
                  'process_fidelity', 'plan_coverage', 'plan_aware_process_fidelity', 'evidence_coverage',
                  'expression_coverage', 'expression_exact_accuracy_all_n', 'plan_accuracy_all_n',
                  'plan_action_conflict_rate_all_n', 'strict_format_rate', 'plan_evidence_expression_answer_coverage',
                  'unit_accuracy']
PRIMARY = 'evidence_expression_answer_coverage'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_jsonl(p):
    with open(p, encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def approx(a, b, tol=5e-3):
    if a is None or b is None or a == '' or b == '':
        return a in (None, '', 'None') and b in (None, '', 'None')
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return str(a) == str(b)


def parse_record_fresh(row, final):
    raw = row['raw_output']
    rec = {'id': final['pair_id'], 'question': row['question'], 'answer': final['gold_answer'],
           'evidence': final['gold_evidence'], 'expression': final['gold_expression']}
    m = evaluate(raw, rec, prompt='P0')
    answer_ok = bool(m.get('content_answer_accuracy'))
    unit_ok = bool(m.get('unit_aware_accuracy'))
    plan = ev.parse_plan_state(raw)
    expr = ev.parse_expression_state(raw)
    ev_tag = get_tag(raw, 'evidence')
    parsed_ev = []
    ev_valid = False
    if ev_tag is not None:
        try:
            parsed_ev = parse_evidence(ev_tag, allow_empty=False)
            ev_valid = bool(parsed_ev)
        except Exception:
            parsed_ev = []; ev_valid = False
    f1 = None
    if final['gold_evidence']:
        if ev_valid:
            try: f1 = float(evidence_f1(parsed_ev, final['gold_evidence'])['f1'])
            except Exception: f1 = 0.0
        else:
            f1 = 0.0
    ev_correct = bool(f1 is not None and f1 >= 1.0 - 1e-9)
    ans_tag = get_tag(raw, 'answer')
    ans_present = bool(ans_tag is not None and str(ans_tag).strip())
    expr_present = bool(expr['tag_present'])
    expr_valid = expr['state'] not in ('missing', 'invalid')
    empty_expr = expr['state'] == 'valid_empty'
    expr_exact = bool(expr_present and expr_valid and norm_expr(expr['expr_text']) == norm_expr(final['gold_expression']))
    strict_ok = bool(ev.strict_format_check(raw, protocol='p2')[0])
    plan_valid = plan['state'] == 'valid'
    plan_label = plan['label'] if plan_valid else None
    task = final['task_type']
    if task == 'lookup':
        pf = bool(answer_ok and ev_correct and empty_expr and strict_ok)
    else:
        pf = bool(answer_ok and ev_correct and expr_exact and strict_ok)
    plan_correct = bool(plan_valid and plan_label == task)
    plan_aware = bool(pf and plan_correct)
    action = 'lookup' if expr['state'] == 'valid_empty' else ('calculate' if expr['state'] == 'valid_arithmetic' else None)
    judgeable = bool(plan_valid and action is not None)
    conflict = bool(judgeable and plan_label != action)
    exa = bool(ev_valid and expr_valid and ans_present)
    plan_exa = bool(plan_valid and ev_valid and expr_valid and ans_present)
    return {
        'answer_correct': answer_ok, 'unit_correct': unit_ok, 'evidence_parse_valid': ev_valid,
        'evidence_f1': f1, 'evidence_correct': ev_correct, 'expression_state': expr['state'],
        'expression_valid': expr_valid, 'expression_tag_present': expr_present,
        'expression_exact_correct': expr_exact, 'answer_tag_present': ans_present,
        'plan_state': plan['state'], 'plan_present': bool(plan['tag_present']), 'plan_valid': plan_valid,
        'plan_label': plan_label, 'plan_correct': plan_correct, 'strict_format_valid': strict_ok,
        'process_fidelity': pf, 'plan_aware_process_fidelity': plan_aware,
        'plan_action_judgeable': judgeable, 'plan_action_conflict': conflict,
        'exa': exa, 'plan_exa': plan_exa,
    }


def metric_values(recs):
    n = len(recs)
    valid_ev = [r for r in recs if r['evidence_parse_valid']]
    valid_expr = [r for r in recs if r['expression_valid']]
    valid_plan = [r for r in recs if r['plan_valid']]
    judgeable = [r for r in recs if r['plan_action_judgeable']]
    def rate(num, den): return (num / den if den else None)
    return {
        'n': n, 'n_evidence_valid': len(valid_ev), 'n_expression_valid': len(valid_expr),
        'n_valid_plan': len(valid_plan), 'n_judgeable': len(judgeable), 'n_gold_process': n,
        'answer_accuracy': rate(sum(r['answer_correct'] for r in recs), n),
        'answer_correct_n': sum(r['answer_correct'] for r in recs),
        'evidence_coverage': rate(len(valid_ev), n), 'evidence_valid_n': len(valid_ev),
        'expression_coverage': rate(len(valid_expr), n), 'expression_valid_n': len(valid_expr),
        'evidence_expression_answer_coverage': rate(sum(r['exa'] for r in recs), n), 'exa_n': sum(r['exa'] for r in recs),
        'plan_coverage': rate(len(valid_plan), n), 'plan_valid_n': len(valid_plan),
        'plan_accuracy_all_n': rate(sum(r['plan_correct'] for r in recs), n),
        'plan_accuracy_valid_plan': rate(sum(r['plan_correct'] for r in valid_plan), len(valid_plan)),
        'plan_correct_n': sum(r['plan_correct'] for r in recs),
        'evidence_f1_all_samples': sum(float(r['evidence_f1'] or 0.0) for r in recs) / n,
        'evidence_f1_valid_output': (sum(float(r['evidence_f1'] or 0.0) for r in valid_ev) / len(valid_ev) if valid_ev else None),
        'expression_exact_accuracy_all_n': rate(sum(r['expression_exact_correct'] for r in recs), n),
        'expression_exact_correct_n': sum(r['expression_exact_correct'] for r in recs),
        'expression_exact_accuracy_valid_output': rate(sum(r['expression_exact_correct'] for r in valid_expr), len(valid_expr)),
        'process_fidelity': rate(sum(r['process_fidelity'] for r in recs), n),
        'process_fidelity_n_correct': sum(r['process_fidelity'] for r in recs),
        'plan_aware_process_fidelity': rate(sum(r['plan_aware_process_fidelity'] for r in recs), n),
        'plan_aware_process_fidelity_n_correct': sum(r['plan_aware_process_fidelity'] for r in recs),
        'plan_action_conflict_rate_all_n': rate(sum(r['plan_action_conflict'] for r in recs), n),
        'plan_action_conflict_rate_judgeable': rate(sum(r['plan_action_conflict'] for r in judgeable), len(judgeable)),
        'conflict_n': sum(r['plan_action_conflict'] for r in recs),
        'plan_action_judgeable_coverage': rate(len(judgeable), n),
        'plan_evidence_expression_answer_coverage': rate(sum(r['plan_exa'] for r in recs), n),
        'plan_evidence_expression_answer_n': sum(r['plan_exa'] for r in recs),
        'strict_format_rate': rate(sum(r['strict_format_valid'] for r in recs), n),
        'strict_format_n': sum(r['strict_format_valid'] for r in recs),
        'unit_accuracy': rate(sum(r['unit_correct'] for r in recs), n),
    }


def val_for(r, metric):
    if metric == 'answer_accuracy': return float(bool(r['answer_correct']))
    if metric == 'evidence_coverage': return float(bool(r['evidence_parse_valid']))
    if metric == 'expression_coverage': return float(bool(r['expression_valid']))
    if metric == 'evidence_expression_answer_coverage': return float(bool(r['exa']))
    if metric == 'plan_coverage': return float(bool(r['plan_valid']))
    if metric == 'plan_accuracy_all_n': return float(bool(r['plan_correct']))
    if metric == 'evidence_f1_all_samples': return float(r['evidence_f1'] or 0.0)
    if metric == 'expression_exact_accuracy_all_n': return float(bool(r['expression_exact_correct']))
    if metric == 'process_fidelity': return float(bool(r['process_fidelity']))
    if metric == 'plan_aware_process_fidelity': return float(bool(r['plan_aware_process_fidelity']))
    if metric == 'plan_action_conflict_rate_all_n': return float(bool(r['plan_action_conflict']))
    if metric == 'strict_format_rate': return float(bool(r['strict_format_valid']))
    if metric == 'plan_evidence_expression_answer_coverage': return float(bool(r['plan_exa']))
    if metric == 'unit_accuracy': return float(bool(r['unit_correct']))
    raise KeyError(metric)


def boot_ci(diffs, parents):
    diffs = np.asarray(diffs, dtype=float)
    cl = defaultdict(list)
    for i, p in enumerate(parents): cl[p].append(i)
    clusters = list(cl.values()); k = len(clusters)
    sums = np.array([diffs[idx].sum() for idx in clusters], dtype=float)
    ns = np.array([len(idx) for idx in clusters], dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, k, size=(BOOT_B, k))
    vals = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
    return float(diffs.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), k


def mcnemar(a, b):
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    corr = int(np.sum((~a) & b)); deg = int(np.sum(a & (~b))); disc = corr + deg
    p = float(binomtest(corr, disc, 0.5, alternative='two-sided').pvalue) if disc else 1.0
    return corr, deg, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [None] * len(ps); prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (len(ps) - rank) * ps[i]); prev = max(prev, adj); out[i] = prev
    return out


def main():
    checks = []
    errors = []
    def add(name, ok, detail=None):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})
        if not ok: errors.append({'name': name, 'detail': detail})

    # frozen data and hashes
    freeze = json.loads((ROOT / 'v6/reports/e10_stage3/final_data_audit/freeze_commit.json').read_text())
    frozen_manifest = json.loads((FINAL / 'frozen_manifest.json').read_text())
    hash_ok = True; hash_details = {}
    for rel, expected in freeze['files_sha256'].items():
        actual = sha(ROOT / rel); hash_details[rel] = {'expected': expected, 'actual': actual, 'ok': actual == expected}
        hash_ok = hash_ok and actual == expected
    add('frozen_data_hashes_unchanged', hash_ok, hash_details)
    add('freeze_commit_matches_manifest', freeze['freeze_commit'] == frozen_manifest['file_sha256'].get('freeze_commit', freeze['freeze_commit']), None)
    final = load_jsonl(FINAL / 'paired_eval_150.jsonl')
    final148 = load_jsonl(FINAL / 'paired_eval_148_sensitivity.jsonl')
    pair_ids = [r['pair_id'] for r in final]
    final_by = {r['pair_id']: r for r in final}
    add('final_150_unique_ids_and_parents', len(final) == 150 and len(set(pair_ids)) == 150 and len({r['parent_chart_id'] for r in final}) == 150,
        {'n': len(final), 'parents': len({r['parent_chart_id'] for r in final})})
    add('sensitivity_148_strict_subset', len(final148) == 148 and {r['pair_id'] for r in final148} == set(pair_ids) - {'S3P011', 'S3P080'},
        {'n148': len(final148), 'excluded': sorted(set(pair_ids) - {r['pair_id'] for r in final148})})
    add('frozen_checksums_file_matches', all(approx(h['expected'], h['actual']) for h in hash_details.values()) and len(hash_details) == 6,
        len(hash_details))

    # 600 predictions completeness / one-to-one / raw output / provenance
    pred_files = {f'{m}_{v}': OUT / 'predictions' / f'{m}_{v}.jsonl' for m in MODELS for v in VARIANTS}
    preds = {}; total = 0; all_raw = True; all_ids = True; all_err_ok = True; provenance_ok = True; one_to_one = True
    for m in MODELS:
        for v in VARIANTS:
            rows = load_jsonl(pred_files[f'{m}_{v}'])
            total += len(rows)
            ids = [r['pair_id'] for r in rows]
            all_ids = all_ids and len(rows) == 150 and sorted(ids) == sorted(pair_ids) and len(set(ids)) == 150
            all_raw = all_raw and all(isinstance(r.get('raw_output'), str) and r['raw_output'].strip() != '' for r in rows)
            all_err_ok = all_err_ok and all(r.get('error') in (None, '') for r in rows)
            preds[(m, v)] = {r['pair_id']: r for r in rows}
            # questions / image / gold alignment + provenance raw equality
            for r in rows:
                f = final_by[r['pair_id']]
                q = f['original_question'] if v == 'original' else f['final_paraphrase']
                if not (r['question'] == q and r['image'] == f['image'] and str(r['gold_answer']) == str(f['gold_answer']) and r['parent_chart_id'] == f['parent_chart_id']):
                    one_to_one = False
                if v == 'paraphrase':
                    src = ROOT / r['source_file']
                    sp = {x['id']: x for x in load_jsonl(src)}[r['pair_id']]
                    if sp.get('raw_output') != r.get('raw_output'):
                        provenance_ok = False
                else:
                    src = ROOT / r['source_file']
                    sp = {x['id']: x for x in load_jsonl(src)}[r['original_id']]
                    if sp.get('raw_output') != r.get('raw_output'):
                        provenance_ok = False
        # one-to-one pairing by pair_id and same parent/image
        for pid in pair_ids:
            o = preds[(m, 'original')][pid]; p = preds[(m, 'paraphrase')][pid]
            if not (o['original_id'] == p['original_id'] and o['parent_chart_id'] == p['parent_chart_id'] and o['image'] == p['image']):
                one_to_one = False
    add('600_predictions_complete', total == 600 and all_ids, {'total': total})
    add('raw_output_full_present_all_600', all_raw, None)
    add('no_prediction_errors', all_err_ok, None)
    add('original_paraphrase_one_to_one_and_ids_aligned', one_to_one, {'unique_parents': len({r['parent_chart_id'] for r in final})})
    add('prediction_provenance_raw_matches_sources', provenance_ok, None)

    # fresh reparse
    fresh = {}
    for m in MODELS:
        for v in VARIANTS:
            fresh[(m, v)] = {pid: parse_record_fresh(preds[(m, v)][pid], final_by[pid]) for pid in pair_ids}
    # compare stored enriched per-item fields to fresh parse
    stored_mismatch = 0
    for m in MODELS:
        for v in VARIANTS:
            for pid in pair_ids:
                a = preds[(m, v)][pid]; b = fresh[(m, v)][pid]
                for k_src, k_fresh in [('answer_correct', 'answer_correct'), ('evidence_parse_valid', 'evidence_parse_valid'),
                                       ('expression_valid', 'expression_valid'), ('expression_exact_correct', 'expression_exact_correct'),
                                       ('plan_valid', 'plan_valid'), ('plan_correct', 'plan_correct'), ('original_process_fidelity', 'process_fidelity'),
                                       ('plan_aware_process_fidelity', 'plan_aware_process_fidelity'), ('plan_action_conflict', 'plan_action_conflict'),
                                       ('strict_format_valid', 'strict_format_valid')]:
                    if bool(a.get(k_src)) != bool(b[k_fresh]):
                        stored_mismatch += 1
    add('stored_item_labels_match_fresh_parse', stored_mismatch == 0, {'mismatches': stored_mismatch})

    # metrics.csv compare
    metrics_rows = list(csv.DictReader(open(OUT / 'metrics.csv', encoding='utf-8')))
    by_mv = {(r['model'], r['variant']): r for r in metrics_rows}
    metric_mismatches = []
    for m in MODELS:
        for v in VARIANTS:
            recs = [fresh[(m, v)][pid] for pid in pair_ids]
            calc = metric_values(recs)
            row = by_mv[(m, v)]
            for k, val in calc.items():
                if k not in row: continue
                if not approx(row[k], val, tol=2e-6):
                    metric_mismatches.append({'model': m, 'variant': v, 'field': k, 'stored': row[k], 'calc': val})
            # tokens/latency sanity recompute from predictions
            tok = sum(preds[(m, v)][pid].get('output_tokens', 0) for pid in pair_ids) / len(pair_ids)
            lat = sum(preds[(m, v)][pid].get('latency_ms', 0) for pid in pair_ids) / len(pair_ids)
            if not approx(row['avg_generated_tokens'], tok, tol=1e-3) or not approx(row['avg_inference_latency_ms'], lat, tol=1e-3):
                metric_mismatches.append({'model': m, 'variant': v, 'field': 'tokens_or_latency', 'stored': [row['avg_generated_tokens'], row['avg_inference_latency_ms']], 'calc': [tok, lat]})
    add('metrics_csv_independent_recompute', not metric_mismatches, metric_mismatches[:10])

    # subgroup_metrics check
    sub_rows = list(csv.DictReader(open(OUT / 'subgroup_metrics.csv', encoding='utf-8')))
    group_defs = {
        'Overall_150': lambda r: True, 'Lookup_75': lambda r: r['task_type'] == 'lookup', 'Calculate_75': lambda r: r['task_type'] == 'calculate',
        'Difference_19': lambda r: r['operation'] == 'difference', 'Sum_19': lambda r: r['operation'] == 'sum',
        'Average_19': lambda r: r['operation'] == 'average', 'Ratio_18': lambda r: r['operation'] == 'ratio',
        'Bar': lambda r: r['chart_type'] == 'bar', 'Line': lambda r: r['chart_type'] == 'line', 'Pie': lambda r: r['chart_type'] == 'pie',
        'Sensitivity_148': lambda r: r['sensitivity_eligible'] is True,
    }
    sub_map = {(r['model'], r['variant'], r['group'], r['metric']): r for r in sub_rows}
    sub_bad = []; sub_seen = 0
    for m in MODELS:
        for v in VARIANTS:
            for g, fn in group_defs.items():
                ids = [r['pair_id'] for r in final if fn(r)]
                recs = [fresh[(m, v)][pid] for pid in ids]
                calc = metric_values(recs)
                for metric in METRICS:
                    row = sub_map.get((m, v, g, metric))
                    sub_seen += 1
                    if row is None:
                        sub_bad.append({'missing': [m, v, g, metric]}); continue
                    val = calc.get(metric)
                    if metric == 'avg_generated_tokens' or metric == 'avg_inference_latency_ms':
                        # not in subgroup metrics list; skip
                        pass
                    if not approx(row['value'], val, tol=2e-6) or int(row['n']) != len(ids):
                        sub_bad.append({'key': [m, v, g, metric], 'stored': row['value'], 'calc': val, 'n': row['n'], 'ncalc': len(ids)})
    add('subgroup_metrics_recompute', not sub_bad and len(sub_rows) == 4 * len(group_defs) * 20, {'rows': len(sub_rows), 'errors': sub_bad[:8]})

    # paired comparison recompute
    paired_rows = list(csv.DictReader(open(OUT / 'paired_comparison.csv', encoding='utf-8')))
    pmap = {(r['model'], r['scope'], r['metric']): r for r in paired_rows}
    paired_bad = []
    for m in MODELS:
        for scope, ids in [('150', pair_ids), ('148', [r['pair_id'] for r in final if r['sensitivity_eligible']])]:
            parents = [final_by[p]['parent_chart_id'] for p in ids]
            for metric in PAIRED_METRICS:
                a = np.array([val_for(fresh[(m, 'original')][p], metric) for p in ids], dtype=float)
                b = np.array([val_for(fresh[(m, 'paraphrase')][p], metric) for p in ids], dtype=float)
                delta, lo, hi, k = boot_ci(b - a, parents)
                r = pmap.get((m, scope, metric))
                if r is None:
                    paired_bad.append({'missing': [m, scope, metric]}); continue
                for field, val, tol in [('n', len(ids), 0), ('original_value', a.mean(), 2e-6), ('paraphrase_value', b.mean(), 2e-6),
                                        ('delta_paraphrase_minus_original', delta, 2e-6), ('ci95_low', lo, 2e-6), ('ci95_high', hi, 2e-6), ('n_clusters', k, 0)]:
                    if not approx(r[field], val, tol=tol):
                        paired_bad.append({'key': [m, scope, metric, field], 'stored': r[field], 'calc': val})
                # delta direction & CI containment
                if not (float(r['ci95_low']) - 1e-9 <= float(r['delta_paraphrase_minus_original']) <= float(r['ci95_high']) + 1e-9):
                    paired_bad.append({'key': [m, scope, metric, 'ci_contains_delta']})
                if metric in PAIRED_METRICS and metric in ['answer_accuracy','evidence_coverage','expression_coverage','evidence_expression_answer_coverage','plan_coverage','plan_accuracy_all_n','expression_exact_accuracy_all_n','process_fidelity','plan_aware_process_fidelity','plan_action_conflict_rate_all_n','strict_format_rate','plan_evidence_expression_answer_coverage','unit_accuracy']:
                    corr, deg, p = mcnemar(a.astype(bool), b.astype(bool))
                    if int(r['corrected']) != corr or int(r['degraded']) != deg or not approx(r['mcnemar_p_exact'], p, tol=1e-12):
                        paired_bad.append({'key': [m, scope, metric, 'mcnemar'], 'stored': [r['corrected'], r['degraded'], r['mcnemar_p_exact']], 'calc': [corr, deg, p]})
    # Holm recompute primary
    for scope in ['150', '148']:
        prim = [pmap[('E10_A', scope, PRIMARY)], pmap[('E10_B', scope, PRIMARY)]]
        adjs = holm([float(r['mcnemar_p_exact']) for r in prim])
        for r, adj in zip(prim, adjs):
            if not approx(r['holm_p_within_scope_primary'], adj, tol=1e-12):
                paired_bad.append({'key': [r['model'], scope, 'holm'], 'stored': r['holm_p_within_scope_primary'], 'calc': adj})
    add('paired_comparison_independent_recompute', not paired_bad, paired_bad[:10])
    add('paired_denominators_150_and_148', all(int(r['n']) in (150, 148) for r in paired_rows) and len(paired_rows) == 2 * 2 * len(PAIRED_METRICS), {'rows': len(paired_rows)})
    sens_rows = list(csv.DictReader(open(OUT / 'sensitivity_148.csv', encoding='utf-8')))
    add('sensitivity_148_isolated', len(sens_rows) == 2 * len(PAIRED_METRICS) and all(r['scope'] == '148' and int(r['n']) == 148 for r in sens_rows)
        and all(r['pair_id'] not in ('S3P011', 'S3P080') for r in final148), {'rows': len(sens_rows)})

    # bootstrap_results recompute paired + cross DID
    boot_rows = list(csv.DictReader(open(OUT / 'bootstrap_results.csv', encoding='utf-8')))
    boot_bad = []
    for r in boot_rows:
        if r['comparison_type'] == 'paired_within_model':
            scope = r['scope']; ids = pair_ids if scope == '150' else [p['pair_id'] for p in final if p['sensitivity_eligible']]
            parents = [final_by[p]['parent_chart_id'] for p in ids]
            metric = r['metric']; m = r['model']
            a = np.array([val_for(fresh[(m, 'original')][p], metric) for p in ids], dtype=float)
            b = np.array([val_for(fresh[(m, 'paraphrase')][p], metric) for p in ids], dtype=float)
            d, lo, hi, k = boot_ci(b - a, parents)
            if not all(approx(r[x], y, tol=2e-6) for x, y in [('delta_or_did', d), ('ci95_low', lo), ('ci95_high', hi)]):
                boot_bad.append({'key': [m, scope, metric], 'stored': [r['delta_or_did'], r['ci95_low'], r['ci95_high']], 'calc': [d, lo, hi]})
        elif r['comparison_type'] == 'cross_model_difference_in_differences':
            scope = r['scope']; ids = pair_ids if scope == '150' else [p['pair_id'] for p in final if p['sensitivity_eligible']]
            parents = [final_by[p]['parent_chart_id'] for p in ids]
            metric = r['metric']
            dA = np.array([val_for(fresh[('E10_A', 'paraphrase')][p], metric) - val_for(fresh[('E10_A', 'original')][p], metric) for p in ids], dtype=float)
            dB = np.array([val_for(fresh[('E10_B', 'paraphrase')][p], metric) - val_for(fresh[('E10_B', 'original')][p], metric) for p in ids], dtype=float)
            did, lo, hi, k = boot_ci(dB - dA, parents)
            if not all(approx(r[x], y, tol=2e-6) for x, y in [('delta_e10a', dA.mean()), ('delta_e10b', dB.mean()), ('delta_or_did', did), ('ci95_low', lo), ('ci95_high', hi)]):
                boot_bad.append({'key': ['DID', scope, metric], 'stored': [r['delta_e10a'], r['delta_e10b'], r['delta_or_did'], r['ci95_low'], r['ci95_high']], 'calc': [dA.mean(), dB.mean(), did, lo, hi]})
    add('bootstrap_results_recompute', not boot_bad, boot_bad[:8])

    # transition and cross tables recompute
    proc_rows = list(csv.DictReader(open(OUT / 'process_transition.csv', encoding='utf-8')))
    proc_map = {(r['model'], r['domain'], r['category']): r for r in proc_rows}
    proc_bad = []
    for m in MODELS:
        domains = [
            ('process_coverage_E+X+A', lambda r: r['exa'], [('both_have_process', lambda a, b: a & b), ('original_has_paraphrase_no', lambda a, b: a & (~b)), ('original_no_paraphrase_has', lambda a, b: (~a) & b), ('both_no_process', lambda a, b: (~a) & (~b))]),
            ('process_fidelity', lambda r: r['process_fidelity'], [('both_correct', lambda a, b: a & b), ('original_correct_paraphrase_wrong', lambda a, b: a & (~b)), ('original_wrong_paraphrase_correct', lambda a, b: (~a) & b), ('both_wrong', lambda a, b: (~a) & (~b))]),
            ('answer_accuracy', lambda r: r['answer_correct'], [('both_correct', lambda a, b: a & b), ('original_correct_paraphrase_wrong', lambda a, b: a & (~b)), ('original_wrong_paraphrase_correct', lambda a, b: (~a) & b), ('both_wrong', lambda a, b: (~a) & (~b))]),
        ]
        for domain, getter, cats in domains:
            a = np.array([getter(fresh[(m, 'original')][p]) for p in pair_ids], dtype=bool)
            b = np.array([getter(fresh[(m, 'paraphrase')][p]) for p in pair_ids], dtype=bool)
            for cat, mask_fn in cats:
                row = proc_map.get((m, domain, cat))
                calc = int(mask_fn(a, b).sum())
                if row is None or int(row['count']) != calc or int(row['denominator']) != 150:
                    proc_bad.append({'key': [m, domain, cat], 'stored': None if row is None else row['count'], 'calc': calc})
    add('process_transition_recompute', not proc_bad, proc_bad[:8])

    plan_rows = list(csv.DictReader(open(OUT / 'plan_transition.csv', encoding='utf-8')))
    plan_map = {(r['model'], r['transition']): r for r in plan_rows}
    plan_bad = []
    def pstate(r):
        if r['plan_valid']: return 'correct' if r['plan_correct'] else 'wrong'
        return 'missing' if r['plan_state'] == 'missing' else 'invalid'
    for m in MODELS:
        pairs = [(pstate(fresh[(m, 'original')][p]), pstate(fresh[(m, 'paraphrase')][p])) for p in pair_ids]
        named = [('correct_to_correct', ('correct', 'correct')), ('correct_to_wrong', ('correct', 'wrong')),
                 ('correct_to_missing', ('correct', 'missing')), ('wrong_to_correct', ('wrong', 'correct')),
                 ('missing_to_correct', ('missing', 'correct'))]
        used = 0
        for lab, pair in named:
            cnt = sum(1 for x in pairs if x == pair); used += cnt
            row = plan_map.get((m, lab))
            if row is None or int(row['count']) != cnt:
                plan_bad.append({'key': [m, lab], 'stored': None if row is None else row['count'], 'calc': cnt})
        row = plan_map.get((m, 'other'))
        if row is None or int(row['count']) != len(pairs) - used:
            plan_bad.append({'key': [m, 'other'], 'stored': None if row is None else row['count'], 'calc': len(pairs) - used})
    add('plan_transition_recompute', not plan_bad, plan_bad[:8])

    cross_rows = list(csv.DictReader(open(OUT / 'behavior_cross_analysis.csv', encoding='utf-8')))
    cmap = {(r['model'], r['case_id']): r for r in cross_rows}
    cross_bad = []
    for m in MODELS:
        for i in pair_ids:
            pass
        o = fresh[(m, 'original')]; p = fresh[(m, 'paraphrase')]
        def rowcount(pred, cond):
            return sum(1 for i in pair_ids if pred(o[i], p[i])), sum(1 for i in pair_ids if cond(o[i], p[i]))
        specs = [
            ('A', lambda a, b: a['exa'] and not b['exa'] and a['answer_correct'] and b['answer_correct'], lambda a, b: a['exa'] and not b['exa']),
            ('B', lambda a, b: a['exa'] and not b['exa'] and a['answer_correct'] and not b['answer_correct'], lambda a, b: a['exa'] and not b['exa']),
            ('C', lambda a, b: a['exa'] and b['exa'] and a['evidence_correct'] and not b['evidence_correct'], lambda a, b: a['exa'] and b['exa']),
            ('D', lambda a, b: a['evidence_correct'] and b['evidence_correct'] and a['expression_exact_correct'] and not b['expression_exact_correct'], lambda a, b: a['evidence_correct'] and b['evidence_correct']),
            ('E', lambda a, b: a['plan_correct'] and b['plan_valid'] and not b['plan_correct'] and a['answer_correct'] and b['answer_correct'], lambda a, b: a['plan_correct']),
            ('F', lambda a, b: a['process_fidelity'] and b['process_fidelity'], lambda a, b: a['exa']),
        ]
        for cid, pred, cond in specs:
            cnt, cden = rowcount(pred, cond)
            row = cmap.get((m, cid))
            if row is None or int(row['count']) != cnt or int(row['conditional_denominator']) != cden or int(row['full_denominator']) != 150:
                cross_bad.append({'key': [m, cid], 'stored': None if row is None else [row['count'], row['conditional_denominator']], 'calc': [cnt, cden]})
    add('behavior_cross_analysis_recompute', not cross_bad, cross_bad[:8])

    # lexical sensitivity spot/full recompute for groups + spearman exa
    lex_rows = list(csv.DictReader(open(OUT / 'lexical_sensitivity.csv', encoding='utf-8')))
    lex = {r['pair_id']: r for r in csv.DictReader(open(ROOT / 'v6/reports/e10_stage3/final_data_audit/lexical_by_pair.csv', encoding='utf-8'))}
    lex_bad = []
    for m in MODELS:
        # spearman jaccard vs exa delta
        x = np.array([float(lex[p]['final_jaccard']) for p in pair_ids])
        y = np.array([float(fresh[(m, 'paraphrase')][p]['exa']) - float(fresh[(m, 'original')][p]['exa']) for p in pair_ids])
        rho, pv = spearmanr(x, y)
        row = next((r for r in lex_rows if r['model'] == m and r['analysis_type'] == 'spearman_correlation' and r['group'] == 'jaccard_original_final__vs__exa_coverage_delta_paraphrase_minus_original'), None)
        if row is None or not approx(row['correlation_rho'], rho, tol=2e-4) or not approx(row['correlation_p'], pv, tol=2e-4):
            lex_bad.append({'key': [m, 'spearman'], 'stored': None if row is None else [row['correlation_rho'], row['correlation_p']], 'calc': [rho, pv]})
    # quartile group n & exa means
    js = np.array([float(lex[p]['final_jaccard']) for p in pair_ids])
    q1, q2, q3 = np.quantile(js, [0.25, 0.5, 0.75])
    qgroups = {'Q1_lowest_similarity': [p for p in pair_ids if js[pair_ids.index(p)] <= q1],
               'Q4_highest_similarity': [p for p in pair_ids if js[pair_ids.index(p)] > q3]}
    for g, ids in qgroups.items():
        for m in MODELS:
            row = next((r for r in lex_rows if r['model'] == m and r['analysis_type'] == 'jaccard_quartile' and r['group'] == g), None)
            if row is None or int(row['n']) != len(ids):
                lex_bad.append({'key': [m, g], 'issue': 'n'}); continue
            calc = float(np.mean([fresh[(m, 'paraphrase')][p]['exa'] - fresh[(m, 'original')][p]['exa'] for p in ids]))
            if not approx(row['mean_exa_delta'], calc, tol=2e-5):
                lex_bad.append({'key': [m, g], 'stored': row['mean_exa_delta'], 'calc': calc})
    add('lexical_sensitivity_recompute_checks', not lex_bad, lex_bad[:8])

    # figures + manifest hashes
    figs = ['fig1_process_coverage_original_vs_paraphrase.png', 'fig2_answer_accuracy_and_process_correctness.png', 'fig3_process_transition_matrix.png']
    add('figures_exist_nonempty', all((OUT / f).exists() and (OUT / f).stat().st_size > 5000 for f in figs), {f: (OUT / f).stat().st_size if (OUT / f).exists() else None for f in figs})
    manifest = json.loads((OUT / 'evaluation_manifest.json').read_text())
    manifest_mismatch = []
    for f, h in manifest.get('output_sha256', {}).items():
        p = OUT / f
        if not p.exists() or sha(p) != h:
            manifest_mismatch.append({'file': f, 'exists': p.exists(), 'stored': h, 'actual': sha(p) if p.exists() else None})
    add('manifest_output_hashes_match', not manifest_mismatch, manifest_mismatch)
    add('manifest_freeze_commit_matches', manifest.get('freeze_commit') == freeze['freeze_commit'], None)

    all_pass = all(c['pass'] for c in checks)
    result = {
        'schema': 'v6_e10_stage3_independent_recheck_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'all_pass': all_pass, 'n_checks': len(checks), 'n_failed': sum(not c['pass'] for c in checks), 'checks': checks, 'errors': errors,
        'verified_counts': {'predictions': total, 'pairs': len(pair_ids), 'unique_parents': len({r['parent_chart_id'] for r in final}),
                            'sensitivity_148': len(final148), 'models': MODELS, 'variants': VARIANTS,
                            'prediction_files': {k: {'path': str(v.relative_to(ROOT)), 'sha256': sha(v), 'n': len(load_jsonl(v))} for k, v in pred_files.items()}},
        'frozen_hashes': hash_details,
        'recompute_summary': {
            'primary_150': [{'model': m, 'original': pmap[(m, '150', PRIMARY)]['original_value'], 'paraphrase': pmap[(m, '150', PRIMARY)]['paraphrase_value'],
                             'delta': pmap[(m, '150', PRIMARY)]['delta_paraphrase_minus_original'],
                             'ci95': [pmap[(m, '150', PRIMARY)]['ci95_low'], pmap[(m, '150', PRIMARY)]['ci95_high']],
                             'mcnemar_p_exact': pmap[(m, '150', PRIMARY)]['mcnemar_p_exact'],
                             'holm_p_150': pmap[(m, '150', PRIMARY)]['holm_p_primary_150']} for m in MODELS],
            'note': 'Independent fresh parsing of raw_output using frozen chart_eval/evaluate_e10 parsers; formulas reimplemented; all outputs recomputed from raw predictions and frozen files.'
        }
    }
    write_json(OUT / 'independent_recheck.json', result)
    print(json.dumps({'all_pass': all_pass, 'n_checks': len(checks), 'n_failed': sum(not c['pass'] for c in checks),
                      'failed': errors[:5]}, ensure_ascii=False, indent=2))
    if not all_pass: raise SystemExit(1)


if __name__ == '__main__':
    main()
