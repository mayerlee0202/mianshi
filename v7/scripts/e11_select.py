#!/usr/bin/env python3
"""C2: freeze E11 rewrite selection (487 lookup + 487 calculate) and pilot 100."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
from chart_eval import get_tag, parse_evidence, norm_unit

OUT = ROOT / 'v7/data/e11'
SEED = 42


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def hsort(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:16], 16)


def word_len(s):
    return len(re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", str(s)))


def numeric_kind_from_values(vals):
    vals = [float(v) for v in vals]
    if all(abs(v - round(v)) <= 1e-9 for v in vals):
        return 'integer'
    return 'decimal'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = [json.loads(l) for l in open(ROOT / 'v6/manifests/e10_a_index.jsonl', encoding='utf-8')]
    dat = [json.loads(l) for l in open(ROOT / 'v6/data/e10_a.jsonl', encoding='utf-8')]
    if len(idx) != 3448 or len(dat) != 3448:
        raise ValueError((len(idx), len(dat)))
    synth = [(i, r) for i, r in enumerate(idx) if r['task_type'] in ('lookup', 'calculate')]
    by_parent = defaultdict(dict)
    for i, r in synth:
        by_parent[r['parent_chart_id']].setdefault(r['task_type'], []).append(i)
    parents = sorted(by_parent)
    if len(parents) != 974 or any(set(by_parent[p]) != {'lookup', 'calculate'} for p in parents):
        raise ValueError('expected 974 parents each with lookup+calculate')
    # per-parent features
    parent_info = {}
    for p in parents:
        li = by_parent[p]['lookup'][0]; ci = by_parent[p]['calculate'][0]
        lr, cr = idx[li], idx[ci]
        # parse target values to derive numeric kinds
        def ev_of(i):
            t = dat[i]['messages'][1]['content']
            evt = get_tag(t, 'evidence')
            return parse_evidence(evt, allow_empty=False) if evt else []
        lev = ev_of(li); cev = ev_of(ci)
        lvals = [e['value'] for e in lev]; cvals = [e['value'] for e in cev]
        parent_info[p] = {
            'parent_chart_id': p,
            'lookup_index': li, 'calc_index': ci,
            'lookup_sample_id': lr['sample_id'], 'calc_sample_id': cr['sample_id'],
            'lookup_template_family': lr['template_family'], 'calc_template_family': cr['template_family'],
            'operation': cr['operation'], 'chart_type': cr['chart_type'],
            'lookup_unit': str(lr.get('unit', '')), 'calc_unit': str(cr.get('unit', '')),
            'lookup_numeric_kind': numeric_kind_from_values(lvals), 'calc_numeric_kind': numeric_kind_from_values(cvals),
            'lookup_question': lr['question'], 'calc_question': cr['question'],
            'lookup_question_len': word_len(lr['question']), 'calc_question_len': word_len(cr['question']),
        }
    # length quartile bins per task
    def assign_bins(values):
        vals = sorted(values); q = np.quantile(vals, [0.25, 0.5, 0.75])
        def b(x):
            if x <= q[0]: return 'Q1'
            if x <= q[1]: return 'Q2'
            if x <= q[2]: return 'Q3'
            return 'Q4'
        return {v: b(v) for v in set(values)}, [float(x) for x in q]
    lmaps, lq = assign_bins([parent_info[p]['lookup_question_len'] for p in parents])
    cmaps, cq = assign_bins([parent_info[p]['calc_question_len'] for p in parents])
    for p in parents:
        parent_info[p]['lookup_length_bin'] = lmaps[parent_info[p]['lookup_question_len']]
        parent_info[p]['calc_length_bin'] = cmaps[parent_info[p]['calc_question_len']]

    # variables: x_p = 1 if lookup rewritten (calc retained original); x=0 if calc rewritten (lookup retained)
    n = len(parents)
    rows = []; lbs = []; ubs = []
    def add_constraint(indices, lo, hi):
        rows.append(indices); lbs.append(int(lo)); ubs.append(int(hi))
    add_constraint({j: 1 for j in range(n)}, 487, 487)
    constraint_specs = []
    def add_half_group(name, selector):
        ids = [j for j, p in enumerate(parents) if selector(parent_info[p])]
        cnt = len(ids)
        if cnt == 0: return
        # tolerate +/-1 for small odd/even groups; exact floor/ceil when possible
        lo = max(0, cnt // 2 - (0 if cnt < 8 else 0)); hi = min(cnt, (cnt + 1) // 2 + (0 if cnt < 8 else 0))
        if cnt % 2 == 1:
            lo = cnt // 2; hi = cnt // 2 + 1
        else:
            lo = hi = cnt // 2
        # widen by 1 for larger groups to ease feasibility, still balanced
        if cnt >= 10:
            lo = max(0, lo - 1); hi = min(cnt, hi + 1)
        add_constraint({j: 1 for j in ids}, lo, hi)
        constraint_specs.append({'name': name, 'total': cnt, 'target_x_range': [lo, hi]})
    # lookup attributes when rewritten lookup = x=1; target half of lookup group
    for attr, fn in [('lookup_template_family', lambda I: I['lookup_template_family']),
                     ('chart_type', lambda I: I['chart_type']),
                     ('lookup_unit', lambda I: I['lookup_unit'] or '(blank)'),
                     ('lookup_numeric_kind', lambda I: I['lookup_numeric_kind']),
                     ('lookup_length_bin', lambda I: I['lookup_length_bin'])]:
        vals = sorted({fn(I) for I in parent_info.values()})
        for v in vals:
            add_half_group(f'{attr}={v}', lambda I, a=attr, vv=v, f=fn: f(I) == vv)
    # calc attributes when rewritten calculate = x=0; rewritten count target half -> x count = total - half ~ half
    for attr, fn in [('operation', lambda I: I['operation']),
                     ('calc_template_family', lambda I: I['calc_template_family']),
                     ('chart_type', lambda I: I['chart_type']),
                     ('calc_unit', lambda I: I['calc_unit'] or '(blank)'),
                     ('calc_numeric_kind', lambda I: I['calc_numeric_kind']),
                     ('calc_length_bin', lambda I: I['calc_length_bin'])]:
        vals = sorted({fn(I) for I in parent_info.values()})
        for v in vals:
            # sum x over parents with calc attr v should make x=0 count ~ half => x count ~ half
            add_half_group(f'calc_{attr}={v}', lambda I, a=attr, vv=v, f=fn: f(I) == vv)
    A = lil_matrix((len(rows), n))
    for r, d in enumerate(rows):
        for j, val in d.items(): A[r, j] = val
    rng = np.random.default_rng(SEED)
    c = rng.random(n)
    res = milp(c=c, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=LinearConstraint(A.tocsr(), np.array(lbs), np.array(ubs)))
    if not res.success:
        # relax tolerance by 2 for groups (keep total exact)
        lbs2 = []; ubs2 = []
        for k, (d, lo, hi) in enumerate(zip(rows, lbs, ubs)):
            if k == 0: lbs2.append(lo); ubs2.append(hi)
            else:
                total = len(d)
                lbs2.append(max(0, lo - 2)); ubs2.append(min(total, hi + 2))
        res = milp(c=c, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=LinearConstraint(A.tocsr(), np.array(lbs2), np.array(ubs2)))
        if not res.success:
            raise RuntimeError(f'selection MILP failed: {res.message}')
        lbs, ubs = lbs2, ubs2
    x = np.round(res.x).astype(int)
    selected_rows = []
    for j, p in enumerate(parents):
        I = parent_info[p]
        rewrite_task = 'lookup' if x[j] == 1 else 'calculate'
        si = I['lookup_index'] if rewrite_task == 'lookup' else I['calc_index']
        r = idx[si]
        selected_rows.append({
            'selection_seq': len(selected_rows) + 1,
            'sample_id': r['sample_id'], 'parent_chart_id': p, 'rewrite_task_type': rewrite_task,
            'counterpart_sample_id': I['calc_sample_id'] if rewrite_task == 'lookup' else I['lookup_sample_id'],
            'counterpart_task_type': 'calculate' if rewrite_task == 'lookup' else 'lookup',
            'counterpart_kept_original': True,
            'operation': I['operation'] if rewrite_task == 'calculate' else 'lookup',
            'chart_type': r['chart_type'], 'template_family': r['template_family'],
            'unit': r.get('unit', ''), 'numeric_kind': I['lookup_numeric_kind'] if rewrite_task == 'lookup' else I['calc_numeric_kind'],
            'length_bin': I['lookup_length_bin'] if rewrite_task == 'lookup' else I['calc_length_bin'],
            'question_length_words': word_len(r['question']),
            'image': r['image'], 'table_path': r.get('table_path', ''), 'table_sha256': r.get('table_sha256', ''),
            'original_question': r['question'], 'line_no': r['line_no'],
        })
    if len(selected_rows) != 974 or Counter(r['rewrite_task_type'] for r in selected_rows) != {'lookup': 487, 'calculate': 487}:
        raise ValueError('selection count mismatch')
    if len({r['parent_chart_id'] for r in selected_rows}) != 974:
        raise ValueError('parent coverage mismatch')
    # ensure every parent has exactly one selected and counterpart
    if len({r['sample_id'] for r in selected_rows}) != 974:
        raise ValueError('sample id duplicate')

    # pilot 100: 50 lookup, 50 calculate via balance MILP over selected rows
    m = len(selected_rows)
    pr = []; plb = []; pub = []
    def padd(indices, lo, hi):
        pr.append(indices); plb.append(int(lo)); pub.append(int(hi))
    def psel(pred): return {j: 1 for j, r in enumerate(selected_rows) if pred(r)}
    padd(psel(lambda r: r['rewrite_task_type'] == 'lookup'), 50, 50)
    padd(psel(lambda r: r['rewrite_task_type'] == 'calculate'), 50, 50)
    # calc operations quotas near proportional (50/487)
    for op in ['difference', 'sum', 'average', 'ratio']:
        genes = [r for r in selected_rows if r['rewrite_task_type'] == 'calculate' and r['operation'] == op]
        target = round(50 * len(genes) / 487)
        padd(psel(lambda r, o=op: r['rewrite_task_type'] == 'calculate' and r['operation'] == o), max(1, target - 1), target + 1)
    # lookup template family quota near proportional
    for tf in sorted({r['template_family'] for r in selected_rows if r['rewrite_task_type'] == 'lookup'}):
        genes = [r for r in selected_rows if r['rewrite_task_type'] == 'lookup' and r['template_family'] == tf]
        target = round(50 * len(genes) / 487)
        padd(psel(lambda r, t=tf: r['rewrite_task_type'] == 'lookup' and r['template_family'] == t), max(1, target - 1), target + 1)
    # chart types across pilot balanced near selected distribution
    for ct in ['bar', 'line', 'pie']:
        tot = sum(1 for r in selected_rows if r['chart_type'] == ct)
        target = round(100 * tot / 974)
        padd(psel(lambda r, c=ct: r['chart_type'] == c), max(0, target - 2), target + 2)
    # unit representation, length bins, numeric kinds balanced loosely
    for attr in ['unit', 'length_bin', 'numeric_kind']:
        vals = sorted({str(r[attr]) for r in selected_rows})
        for v in vals:
            tot = sum(1 for r in selected_rows if str(r[attr]) == v)
            target = round(100 * tot / 974)
            if tot >= 10:
                padd(psel(lambda r, a=attr, vv=v: str(r[a]) == vv), max(0, target - 2), min(tot, target + 2))
    PA = lil_matrix((len(pr), m))
    for k, d in enumerate(pr):
        for j in d: PA[k, j] = 1
    prng = np.random.default_rng(SEED)
    pc = prng.random(m)
    pres = milp(c=pc, integrality=np.ones(m), bounds=Bounds(0, 1), constraints=LinearConstraint(PA.tocsr(), np.array(plb), np.array(pub)))
    if not pres.success:
        # relax non-fixed constraints by 3
        plb2 = []; pub2 = []
        for k, (d, lo, hi) in enumerate(zip(pr, plb, pub)):
            if k < 2: plb2.append(lo); pub2.append(hi)
            else:
                plb2.append(max(0, lo - 3)); pub2.append(min(len(d), hi + 3))
        pres = milp(c=pc, integrality=np.ones(m), bounds=Bounds(0, 1), constraints=LinearConstraint(PA.tocsr(), np.array(plb2), np.array(pub2)))
        if not pres.success:
            raise RuntimeError(f'pilot MILP failed: {pres.message}')
    px = np.round(pres.x).astype(int)
    pilot_ids = [selected_rows[j]['sample_id'] for j in range(m) if px[j] == 1]
    if len(pilot_ids) != 100:
        raise ValueError('pilot count mismatch')

    # write selection files
    with open(OUT / 'rewrite_selection.jsonl', 'w', encoding='utf-8') as f:
        for r in selected_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(OUT / 'rewrite_selection_config.json', 'w', encoding='utf-8') as f:
        json.dump({
            'schema': 'v7_e11_rewrite_selection_config_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
            'seed': SEED, 'method': 'binary MILP over 974 lookup/calculate parent pairs; each parent exactly one rewritten side; total 487 lookup + 487 calculate; stratum half-balance constraints',
            'constraints': constraint_specs, 'lookup_length_quartiles': lq, 'calculate_length_quartiles': cq,
            'counts': {'parents': 974, 'rewrite_lookup': 487, 'rewrite_calculate': 487, 'retained_original': 974, 'total_process_rows': 1948},
            'selected_distributions': {
                'rewrite_task_type': dict(Counter(r['rewrite_task_type'] for r in selected_rows)),
                'operation': dict(Counter(r['operation'] for r in selected_rows)),
                'chart_type': dict(Counter(r['chart_type'] for r in selected_rows)),
                'template_family': dict(Counter(r['template_family'] for r in selected_rows)),
                'unit': dict(Counter(str(r['unit']) for r in selected_rows)),
                'numeric_kind': dict(Counter(r['numeric_kind'] for r in selected_rows)),
                'length_bin': dict(Counter(r['length_bin'] for r in selected_rows)),
            },
            'all_parents_contact_both_styles': True,
            'selection_independent_of_model_predictions': True, 'model_predictions_used_for_selection': False,
            'source_hashes': {'e10_a': sha(ROOT / 'v6/data/e10_a.jsonl'), 'e10_a_index': sha(ROOT / 'v6/manifests/e10_a_index.jsonl')},
            'pilot_ids_count': len(pilot_ids), 'pilot_ids': pilot_ids,
            'pilot_distribution': {
                'task_type': dict(Counter(selected_rows[j]['rewrite_task_type'] for j in range(m) if px[j] == 1)),
                'operation': dict(Counter(selected_rows[j]['operation'] for j in range(m) if px[j] == 1)),
                'chart_type': dict(Counter(selected_rows[j]['chart_type'] for j in range(m) if px[j] == 1)),
                'template_family': dict(Counter(selected_rows[j]['template_family'] for j in range(m) if px[j] == 1)),
                'unit': dict(Counter(str(selected_rows[j]['unit']) for j in range(m) if px[j] == 1)),
            }
        }, f, ensure_ascii=False, indent=2)
    print(json.dumps({'selected': len(selected_rows), 'task_counts': dict(Counter(r['rewrite_task_type'] for r in selected_rows)),
                      'operation': dict(Counter(r['operation'] for r in selected_rows)), 'pilot': len(pilot_ids),
                      'pilot_task': dict(Counter(selected_rows[j]['rewrite_task_type'] for j in range(m) if px[j] == 1)),
                      'pilot_op': dict(Counter(selected_rows[j]['operation'] for j in range(m) if px[j] == 1)),
                      'pilot_chart': dict(Counter(selected_rows[j]['chart_type'] for j in range(m) if px[j] == 1))}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
