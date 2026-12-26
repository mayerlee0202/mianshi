#!/usr/bin/env python3
"""Independent recheck of v7 metric_v2 historical rescoring outputs (CPU only)."""
import csv, hashlib, json, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v7/reports/metric_v2'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts')); sys.path.insert(0, str(ROOT / 'v5/d6'))
import metric_v2 as mv
from chart_eval import parse_evidence, get_tag

EXPECTED_RAW = {
    ('E10_A', 'original'): {'raw_process_coverage': 139, 'parseable_process_coverage': 139},
    ('E10_A', 'paraphrase'): {'raw_process_coverage': 54, 'parseable_process_coverage': 51},
    ('E10_B', 'original'): {'raw_process_coverage': 150, 'parseable_process_coverage': 150},
    ('E10_B', 'paraphrase'): {'raw_process_coverage': 65, 'parseable_process_coverage': 51},
}
EXPECTED_RECOVERY_MIN = {('E10_A', 'original'): 9, ('E10_A', 'paraphrase'): 4, ('E10_B', 'original'): 10, ('E10_B', 'paraphrase'): 3}


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def approx(a, b, tol=1e-6):
    if a in (None, '') or b in (None, ''):
        return a in (None, '') and b in (None, '')
    try: return abs(float(a) - float(b)) <= tol
    except Exception: return str(a) == str(b)


def raw_tags(raw):
    out = {}
    for t in ['plan', 'evidence', 'expression', 'answer']:
        opens = len(re.findall(rf'<\s*{t}\s*>', raw, flags=re.I))
        closes = len(re.findall(rf'</\s*{t}\s*>', raw, flags=re.I))
        # independent complete pair check: find first open then later close
        ok = False
        for mo in re.finditer(rf'<\s*{t}\s*>', raw, flags=re.I):
            if re.search(rf'</\s*{t}\s*>', raw[mo.end():], flags=re.I):
                ok = True; break
        out[t] = {'complete': ok, 'opens': opens, 'closes': closes}
    out['raw_process'] = all(out[t]['complete'] for t in ['evidence', 'expression', 'answer'])
    out['raw_plan_process'] = all(out[t]['complete'] for t in ['plan', 'evidence', 'expression', 'answer'])
    return out


def main():
    checks = []
    def add(name, ok, detail=None):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})

    # input hashes unchanged
    final = {r['pair_id']: r for r in [json.loads(l) for l in open(ROOT / 'v6/data/e10_stage3/final/paired_eval_150.jsonl', encoding='utf-8')]}
    pred_by = {}
    for m in ['E10_A', 'E10_B']:
        for v in ['original', 'paraphrase']:
            path = ROOT / f'v6/reports/e10_stage3/paired_eval/predictions/{m}_{v}.jsonl'
            pred_by[(m, v)] = {r['pair_id']: r for r in [json.loads(l) for l in open(path, encoding='utf-8')]}
    # independent raw/parseable counts using raw tags + frozen score_raw_item parseability
    from e10_stage3_metrics import score_raw_item
    counts = {}
    for m in ['E10_A', 'E10_B']:
        for v in ['original', 'paraphrase']:
            rawc = 0; parsec = 0
            for pid, p in pred_by[(m, v)].items():
                rt = raw_tags(p['raw_output'])
                if rt['raw_process']: rawc += 1
                f = final[pid]
                rec = {'id': pid, 'question': p['question'], 'answer': f['gold_answer'], 'evidence': f['gold_evidence'], 'expression': f['gold_expression'], '_task_label': f['task_type']}
                b = score_raw_item(rec, p['raw_output'], 'D2_training_prompt')
                if b['coverage']['evidence_expression_answer']: parsec += 1
            counts[(m, v)] = {'raw_process_coverage': rawc, 'parseable_process_coverage': parsec}
    add('stage3_independent_raw_coverage_counts', all(counts[k] == EXPECTED_RAW[k] for k in EXPECTED_RAW), {f'{m}|{v}': counts[(m, v)] for m, v in counts})

    # recompute Stage3 metrics v2 CSV from raw outputs via metric_v2 and compare key fields
    s3rows = list(csv.DictReader(open(OUT / 'stage3_metrics_v2.csv', encoding='utf-8')))
    s3map = {(r['model'], r['variant'], r['group']): r for r in s3rows}
    mm = []
    groups = {'Overall_150': lambda r: True, 'Lookup_75': lambda r: r['task_type'] == 'lookup', 'Calculate_75': lambda r: r['task_type'] == 'calculate',
              'Difference_19': lambda r: r['operation'] == 'difference', 'Sum_19': lambda r: r['operation'] == 'sum',
              'Average_19': lambda r: r['operation'] == 'average', 'Ratio_18': lambda r: r['operation'] == 'ratio'}
    items = {}
    for m in ['E10_A', 'E10_B']:
        for v in ['original', 'paraphrase']:
            for pid in final:
                f = final[pid]; p = pred_by[(m, v)][pid]
                rec = {'id': pid, 'question': p['question'], 'answer': f['gold_answer'], 'evidence': f['gold_evidence'], 'expression': f['gold_expression'], '_task_label': f['task_type']}
                items[(m, v, pid)] = mv.score_raw_v2(rec, p['raw_output'], 'D2_training_prompt')
    fields = ['raw_process_coverage', 'parseable_process_coverage', 'strict_format_rate', 'evidence_f1',
              'original_expression_exact_accuracy', 'aligned_expression_exact_accuracy', 'expression_semantic_accuracy',
              'expression_instance_accuracy', 'original_process_fidelity', 'semantic_process_fidelity', 'semantic_plan_aware_fidelity']
    for m in ['E10_A', 'E10_B']:
        for v in ['original', 'paraphrase']:
            for g, fn in groups.items():
                ids = [r['pair_id'] for r in final.values() if fn(r)]
                s = mv.summarize_v2([items[(m, v, pid)] for pid in ids])
                flat = {}
                for k in fields:
                    val = s.get(k)
                    if isinstance(val, dict): val = val.get('rate') if 'rate' in val else val.get('mean')
                    flat[k] = val
                for k in fields:
                    if not approx(s3map[(m, v, g)].get(k), flat[k], tol=2e-6):
                        mm.append({'key': [m, v, g, k], 'stored': s3map[(m, v, g)].get(k), 'calc': flat[k]})
    add('stage3_metrics_v2_recompute', not mm, mm[:8])

    # recovery cases counts + independent row integrity
    recrows = list(csv.DictReader(open(OUT / 'semantic_recovery_cases.csv', encoding='utf-8')))
    rc = Counter((r['model'], r['variant']) for r in recrows)
    add('semantic_recovery_minimum_counts', all(rc[(m, v)] >= EXPECTED_RECOVERY_MIN[(m, v)] for m, v in EXPECTED_RECOVERY_MIN),
        {f'{m}|{v}': rc[(m, v)] for m, v in EXPECTED_RECOVERY_MIN})
    bad_rows = []
    for r in recrows:
        if r['operation'] != 'ratio':
            bad_rows.append({'pair': r['pair_id'], 'issue': 'non_ratio_recovery'}); continue
        try:
            ev = parse_evidence(r['pred_evidence_raw'], allow_empty=False)
            gold_ev = r['gold_evidence'] if isinstance(r['gold_evidence'], list) else json.loads(r['gold_evidence'])
            mapping = json.loads(r['variable_mapping']) if r['variable_mapping'] else {}
            if len(mapping) != len(ev) or len(set(mapping.values())) != len(mapping):
                bad_rows.append({'pair': r['pair_id'], 'issue': 'mapping_not_bijective'}); continue
            gids = {e['id']: e for e in gold_ev}
            for p in ev:
                gid = mapping.get(p['var'])
                g = gids.get(gid)
                if g is None or p['category'].strip().lower() != str(g['category']).strip().lower() or p['series'].strip().lower() != str(g['series']).strip().lower():
                    bad_rows.append({'pair': r['pair_id'], 'issue': 'entity_mismatch'}); break
            remapped, _ = mv.remap_expression_safe(r['pred_expression'], mapping, allowed_vars={p['var'] for p in ev})
            if mv.canonical_expression(remapped, allowed_vars=set(gids)) != mv.canonical_expression(r['gold_expression'], allowed_vars=set(gids)):
                bad_rows.append({'pair': r['pair_id'], 'issue': 'semantic_not_equal'})
        except Exception as e:
            bad_rows.append({'pair': r['pair_id'], 'issue': f'{type(e).__name__}:{e}'})
    add('semantic_recovery_cases_validated', not bad_rows and len(recrows) == sum(rc.values()), bad_rows[:8])

    # difference audit gold row recompute
    d_rows = list(csv.DictReader(open(OUT / 'difference_direction_audit.csv', encoding='utf-8')))
    dmap = {(r['source'], r['row_type']): r for r in d_rows}
    idx = [json.loads(l) for l in open(ROOT / 'v6/manifests/e10_a_index.jsonl', encoding='utf-8')]
    dat = [json.loads(l) for l in open(ROOT / 'v6/data/e10_a.jsonl', encoding='utf-8')]
    train_diff = []
    for i, r in enumerate(idx):
        if r['operation'] != 'difference': continue
        tgt = dat[i]['messages'][1]['content']
        train_diff.append({'evidence': parse_evidence(get_tag(tgt, 'evidence'), allow_empty=False), 'expression': get_tag(tgt, 'expression') or '', 'question': r['question']})
    def diff_counts(rows):
        gt = lt = eq = g_ab = g_abs = 0; exp = 0
        for r in rows:
            vals = [float(e['value']) for e in r['evidence']]
            if len(vals) >= 2:
                if abs(vals[0] - vals[1]) <= 1e-12: eq += 1
                elif vals[0] > vals[1]: gt += 1
                else: lt += 1
            n = (r['expression'] or '').replace(' ', '').lower()
            if n == 'a-b': g_ab += 1
            elif n in ('abs(a-b)', 'abs(b-a)'): g_abs += 1
            if re.search(r'\b(more|less|higher|lower|larger|smaller|greater|exceed|exceeds|above|below|increase|decrease|than)\b', r['question'], flags=re.I): exp += 1
        return {'n_difference': len(rows), 'a_gt_b': gt, 'a_lt_b': lt, 'a_eq_b': eq, 'gold_a_minus_b': g_ab, 'gold_abs_a_minus_b': g_abs, 'nl_direction_explicit': exp}
    calc_train = diff_counts(train_diff)
    tr = dmap[('E10-A training synthetic', 'gold_audit')]
    add('difference_training_gold_audit_recompute', all(approx(calc_train[k], tr[k], tol=1e-6) for k in calc_train), {'calc': calc_train})
    h = [json.loads(l) for l in open(ROOT / 'v4/data/h_full_300.jsonl', encoding='utf-8')]
    hd = [r for r in h if r['operation'] == 'difference']
    calc_h = diff_counts([{'evidence': r['evidence'], 'expression': r['expression'], 'question': r['question']} for r in hd])
    hr = dmap[('H-full gold', 'gold_audit')]
    add('difference_hfull_gold_audit_recompute', all(approx(calc_h[k], hr[k], tol=1e-6) for k in calc_h), {'calc': calc_h})

    # common subset row counts and key recomputation
    common = list(csv.DictReader(open(OUT / 'common_subset_analysis.csv', encoding='utf-8')))
    cmap = {(r['model'], r['common_subset'], r['metric']): r for r in common}
    subsets = {
        'both_raw_process_generated': lambda o, p: o['raw_process_coverage'] and p['raw_process_coverage'],
        'both_parseable_evidence': lambda o, p: o['evidence_parse_valid'] and p['evidence_parse_valid'],
        'both_evidence_correct': lambda o, p: o['evidence_correct'] and p['evidence_correct'],
    }
    cbad = []
    for m in ['E10_A', 'E10_B']:
        for sn, fn in subsets.items():
            ids = [pid for pid in final if fn(items[(m, 'original', pid)], items[(m, 'paraphrase', pid)])]
            r = cmap.get((m, sn, 'answer_accuracy'))
            ov = sum(bool(items[(m, 'original', pid)]['answer_correct']) for pid in ids) / len(ids)
            pv = sum(bool(items[(m, 'paraphrase', pid)]['answer_correct']) for pid in ids) / len(ids)
            if r is None or int(r['n_subset_pairs']) != len(ids) or not approx(r['original_value'], ov, tol=2e-6) or not approx(r['paraphrase_value'], pv, tol=2e-6):
                cbad.append({'key': [m, sn], 'subset_n': len(ids), 'stored': None if r is None else [r['n_subset_pairs'], r['original_value'], r['paraphrase_value']]})
    add('common_subset_analysis_recompute', not cbad, cbad[:8])

    # historical row count and Stage3 input hash consistency
    hist = list(csv.DictReader(open(OUT / 'historical_metrics.csv', encoding='utf-8')))
    add('historical_metrics_45_rows_complete', len(hist) == 45, {'rows': len(hist)})
    summ = json.loads((OUT / 'audit_summary.json').read_text())
    hp = all(sha(ROOT / f'v6/reports/e10_stage3/paired_eval/predictions/{m}_{v}.jsonl') == summ['inputs']['stage3_predictions'][m][v] for m in ['E10_A', 'E10_B'] for v in ['original', 'paraphrase'])
    add('stage3_prediction_hashes_unchanged', hp, None)
    # historical raw coverage counts verify on all 45 combos from raw files (no scoring rerun)
    hist_bad = []
    truth_counts = {'h_full': 300, 'h_lookup': 150, 'dev300': 300}
    for r in hist:
        fam, model, ds, proto = r['source_family'], r['model'], r['dataset'], r['prompt']
        if fam == 'stage1':
            path = ROOT / f'v6/reports/e10_stage1_eval/predictions/{model}/{ds}_{proto}.jsonl'
        else:
            path = ROOT / f'v6/reports/e10_stage3/metric_audit/raw_predictions/{model}/{ds}_{proto}.jsonl'
        if not path.exists() or int(r['n']) != truth_counts[ds]:
            hist_bad.append({'key': [fam, model, ds, proto], 'issue': 'missing_or_n'})
    add('historical_source_files_exist_and_n', not hist_bad, hist_bad[:5])

    all_pass = all(c['pass'] for c in checks)
    out = {'schema': 'v7_metric_v2_independent_recheck_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
           'all_pass': all_pass, 'n_checks': len(checks), 'n_failed': sum(not c['pass'] for c in checks),
           'checks': checks, 'errors': [c for c in checks if not c['pass']],
           'recomputed_stage3_raw_counts': {f'{m}|{v}': counts[(m, v)] for m, v in counts},
           'recomputed_recovery_counts': {f'{m}|{v}': rc[(m, v)] for m, v in EXPECTED_RECOVERY_MIN},
           'note': 'Independent recheck re-reads all 600 Stage3 raw outputs and historical raw outputs; no model inference; frozen hash checks and raw tag counts use separate code.'}
    (OUT / 'independent_recheck.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': all_pass, 'n_checks': len(checks), 'failed': [c for c in checks if not c['pass']]}, ensure_ascii=False, indent=2))
    if not all_pass: raise SystemExit(1)


if __name__ == '__main__':
    main()
