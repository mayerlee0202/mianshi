#!/usr/bin/env python3
"""Build frozen E12 paired-instruction data, equal-budget unpaired control, and metadata."""
import hashlib, itertools, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'v7/scripts'))
sys.path.insert(0, str(ROOT / 'v8/scripts'))

from chart_eval import get_tag
from e11_rewrite_lib import extract_slots, stable_hash
from e12_question_templates import build_four, delete_series
from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np
from scipy.sparse import lil_matrix

E10_INDEX = ROOT / 'v6/manifests/e10_a_index.jsonl'
E10_DATA = ROOT / 'v6/data/e10_a.jsonl'
OUT = ROOT / 'v8/data/e12'
SEED = 42
EXPECTED_PAIRED_TRAIN_SHA256 = 'fdc5c257a8f83e1a7c5c5d45131e50276db1ad636a0ca5e1b9c7b078d4e57385'
EXPECTED_PAIRED_INDEX_SHA256 = 'edf7ecab625d60cdb1992a679526ee7f7e8f0bd895c9cc8303786f633354c145'
EXPECTED_PAIRED_FILES = {
    'e12_train_3448.jsonl': EXPECTED_PAIRED_TRAIN_SHA256,
    'e12_train_index_3448.jsonl': EXPECTED_PAIRED_INDEX_SHA256,
}
N_LOOKUP = 122
N_CALC = 122
N_BASES = N_LOOKUP + N_CALC
N_NATURAL_AUX = 1496
DIRECT_INSTRUCTION = 'Return only the final answer.'
STRUCTURED_INSTRUCTION = 'Provide the supporting evidence, expression and answer.'
LEGACY_STANDARD_SUFFIX = 'Answer the question using the chart.'
HELDOUT_DIRECT = [
    'Answer with only the final answer.',
    'Give the final answer and nothing else.',
    'Output only the final answer.',
    'Respond with just the final answer.',
]
HELDOUT_STRUCTURED = [
    'Show the supporting evidence and expression, then give the answer.',
    'Provide the evidence, expression, and final answer.',
    'Give supporting evidence and a calculation expression before the final answer.',
    'State the evidence and expression along with the answer.',
]
MODES = ('direct', 'structured')
STYLE_ORDER = ('synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw')


def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def dump_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def text_hash(s):
    return hashlib.sha256(str(s).encode('utf-8')).hexdigest()


def has_word_series(*vals):
    return any(re.search(r'\bseries\b', str(v or ''), flags=re.I) for v in vals)


def slot_labels(slots):
    vals = []
    for e in slots['evidence']:
        vals.extend([e.get('category', ''), e.get('series', '')])
    vals.extend(slots.get('operands', []))
    vals.extend([slots.get('category', ''), slots.get('series', ''), slots.get('context', '')])
    return [str(v) for v in vals if v is not None and str(v) != '']


def load_e10():
    idx = load_jsonl(E10_INDEX)
    dat = load_jsonl(E10_DATA)
    if len(idx) != len(dat):
        raise ValueError((len(idx), len(dat)))
    return idx, dat


def build_candidates(idx, dat):
    synth = []
    for i, r in enumerate(idx):
        if r['task_type'] in ('lookup', 'calculate'):
            slots = extract_slots(r, dat[i]['messages'][1]['content'])
            synth.append({'idx': i, 'index': r, 'data': dat[i], 'slots': slots})
    by_parent = defaultdict(dict)
    for rec in synth:
        by_parent[rec['index']['parent_chart_id']][rec['index']['task_type']] = rec
    eligible_parents = []
    excluded_series_parents = []
    for parent, d in sorted(by_parent.items()):
        if set(d) != {'lookup', 'calculate'}:
            continue
        labels = []
        for rec in d.values():
            labels.extend(slot_labels(rec['slots']))
        if has_word_series(*labels):
            excluded_series_parents.append(parent)
        else:
            eligible_parents.append((parent, d))
    return synth, eligible_parents, excluded_series_parents


def target_distribution(rows, key, task, fraction):
    counts = Counter(r[key] if task is None else r['index'][key] for r in rows if task is None or r['index']['task_type'] == task)
    return {k: v * fraction for k, v in sorted(counts.items())}


def select_bases(eligible_parents):
    candidates = []
    for parent, d in eligible_parents:
        for task in ('lookup', 'calculate'):
            rec = d[task]
            candidates.append(rec)
    candidates.sort(key=lambda r: (r['index']['task_type'], r['index']['sample_id']))
    n = len(candidates)
    parent_ids = sorted({c['index']['parent_chart_id'] for c in candidates})
    parent_to_idx = {p: j for j, p in enumerate(parent_ids)}
    total_per_task = Counter(c['index']['task_type'] for c in candidates)
    fraction_lookup = N_LOOKUP / total_per_task['lookup']
    fraction_calc = N_CALC / total_per_task['calculate']

    rows_a = []
    lbs = []
    ubs = []
    parent_rows = defaultdict(list)
    for j, c in enumerate(candidates):
        parent_rows[c['index']['parent_chart_id']].append(j)
    for parent, js in parent_rows.items():
        row = [0.0] * n
        for j in js:
            row[j] = 1.0
        rows_a.append(row); lbs.append(-np.inf); ubs.append(1.0)
    for task, req in [('lookup', N_LOOKUP), ('calculate', N_CALC)]:
        row = [1.0 if c['index']['task_type'] == task else 0.0 for c in candidates]
        rows_a.append(row); lbs.append(float(req)); ubs.append(float(req))
    calc_ops = {'difference': 37, 'average': 31, 'sum': 30, 'ratio': 24}
    for op, req in calc_ops.items():
        row = [1.0 if c['index']['task_type'] == 'calculate' and c['index']['operation'] == op else 0.0 for c in candidates]
        rows_a.append(row); lbs.append(float(req)); ubs.append(float(req))
    lookup_templates = {'lk_train_a': 41, 'lk_train_b': 41, 'lk_train_c': 40}
    for fam, req in lookup_templates.items():
        row = [1.0 if c['index']['task_type'] == 'lookup' and c['index']['template_family'] == fam else 0.0 for c in candidates]
        rows_a.append(row); lbs.append(float(req)); ubs.append(float(req))
    calc_templates = {
        'diff_s1': 19, 'diff_s2': 18, 'sum_s1': 16, 'sum_s2': 14,
        'avg_s1': 18, 'avg_s2': 13, 'ratio_s1': 10, 'ratio_s2': 14,
    }
    for fam, req in calc_templates.items():
        row = [1.0 if c['index']['task_type'] == 'calculate' and c['index']['template_family'] == fam else 0.0 for c in candidates]
        rows_a.append(row); lbs.append(float(req)); ubs.append(float(req))
    for task, counts in [('lookup', {'bar': 110, 'line': 10, 'pie': 2}), ('calculate', {'bar': 110, 'line': 10, 'pie': 2})]:
        for chart, req in counts.items():
            row = [1.0 if c['index']['task_type'] == task and c['index']['chart_type'] == chart else 0.0 for c in candidates]
            rows_a.append(row); lbs.append(float(req)); ubs.append(float(req))

    unit_groups = {}
    for task, frac in [('lookup', fraction_lookup), ('calculate', fraction_calc)]:
        task_rows = [c for c in candidates if c['index']['task_type'] == task]
        full_counts = Counter(c['index']['unit'] for c in task_rows)
        for unit in sorted(full_counts):
            unit_groups[(task, unit)] = full_counts[unit] * frac
    slack_start = n
    num_slacks = 2 * len(unit_groups)
    nvars = n + num_slacks
    rows_a = [row + [0.0] * num_slacks for row in rows_a]
    c_obj = np.zeros(nvars)
    for j, c in enumerate(candidates):
        c_obj[j] = (stable_hash('e12-select-tie', c['index']['sample_id']) % 1000) / 1e9
    unit_list = sorted(unit_groups.items())
    for k, ((task, unit), goal) in enumerate(unit_list):
        sp = slack_start + 2 * k
        sm = sp + 1
        row = [0.0] * nvars
        for j, c in enumerate(candidates):
            if c['index']['task_type'] == task and c['index']['unit'] == unit:
                row[j] = 1.0
        row[sp] = -1.0
        row[sm] = 1.0
        rows_a.append(row); lbs.append(goal); ubs.append(goal)
        c_obj[sp] = 1.0
        c_obj[sm] = 1.0
    A = lil_matrix((len(rows_a), nvars))
    for i, row in enumerate(rows_a):
        if any(row):
            A[i, :] = row
    integrality = np.zeros(nvars)
    integrality[:n] = 1
    bounds = Bounds(np.zeros(nvars), np.concatenate([np.ones(n), np.full(num_slacks, np.inf)]))
    res = milp(c=c_obj, integrality=integrality, bounds=bounds,
               constraints=LinearConstraint(A.tocsr(), np.array(lbs), np.array(ubs)),
               options={'time_limit': 120, 'presolve': True, 'mip_rel_gap': 0.0})
    if res.x is None or not res.success:
        raise RuntimeError(f'E12 selection MILP failed: {res.status} {res.message}')
    chosen = [candidates[j] for j in range(n) if res.x[j] > 0.5]
    if len(chosen) != N_BASES:
        raise RuntimeError(f'selected {len(chosen)}')
    chosen.sort(key=lambda c: (c['index']['task_type'], c['index']['sample_id']))
    if len({c['index']['parent_chart_id'] for c in chosen}) != N_BASES:
        raise RuntimeError('duplicate parent selected')
    meta = {
        'candidate_rows': n,
        'eligible_parents': len(eligible_parents),
        'solve_success': bool(res.success),
        'milp_objective': float(res.fun),
        'unit_targets': {f'{t}:{u}': round(goal, 6) for (t, u), goal in unit_list},
    }
    return chosen, meta


def assign_balanced_control_pairs(bases):
    from scipy.sparse import lil_matrix
    pairs = list(itertools.combinations(STYLE_ORDER, 2))
    base_ids = [b['base_id'] for b in bases]
    base_by_id = {b['base_id']: b for b in bases}
    n = len(base_ids); P = len(pairs)
    nvars = n * P

    def var(bi, pi):
        return bi * P + pi

    rows = []; lbs = []; ubs = []

    def add(coefs, lb, ub):
        row = [0.0] * nvars
        for j, c in coefs:
            row[j] += c
        rows.append(row); lbs.append(float(lb)); ubs.append(float(ub))

    for bi, bid in enumerate(base_ids):
        add([(var(bi, pi), 1.0) for pi in range(P)], 1, 1)

    def group_bases(kind, key):
        out = []
        for bi, bid in enumerate(base_ids):
            b = base_by_id[bid]
            if kind == 'task':
                ok = b['task_type'] == key
            elif kind == 'op':
                op = b['operation'] or 'lookup'
                ok = op == key
            else:
                ok = True
            if ok:
                out.append(bi)
        return out

    def add_style_target(group, style, lb, ub):
        coefs = []
        for bi in group:
            for pi, pair in enumerate(pairs):
                if style in pair:
                    coefs.append((var(bi, pi), 1.0))
        add(coefs, lb, ub)

    def add_pair_target(group, pi, lb, ub):
        add([(var(bi, pi), 1.0) for bi in group], lb, ub)

    all_groups = {'all': list(range(n))}
    task_groups = {f'task:{t}': group_bases('task', t) for t in ('lookup', 'calculate')}
    op_groups = {f'op:{op}': group_bases('op', op) for op in ('lookup', 'difference', 'average', 'sum', 'ratio')}

    for style in STYLE_ORDER:
        add_style_target(all_groups['all'], style, 122, 122)
    for g in task_groups.values():
        for style in STYLE_ORDER:
            add_style_target(g, style, 61, 61)
    for g in op_groups.values():
        n_g = len(g)
        for style in STYLE_ORDER:
            add_style_target(g, style, math.floor(n_g / 2), math.ceil(n_g / 2))
    for pi in range(P):
        add_pair_target(all_groups['all'], pi, math.floor(n / P), math.ceil(n / P))
    for g in task_groups.values():
        n_g = len(g)
        for pi in range(P):
            add_pair_target(g, pi, math.floor(n_g / P), math.ceil(n_g / P))
    for g in op_groups.values():
        n_g = len(g)
        for pi in range(P):
            add_pair_target(g, pi, math.floor(n_g / P), math.ceil(n_g / P))

    c = np.zeros(nvars)
    for bi, bid in enumerate(base_ids):
        for pi, pair in enumerate(pairs):
            c[var(bi, pi)] = (stable_hash('e12-control-v2-assign', bid, '+'.join(pair)) % 10000) / 10000.0
    A = lil_matrix((len(rows), nvars))
    for i, row in enumerate(rows):
        if any(row):
            A[i, :] = row
    integrality = np.ones(nvars)
    bounds = Bounds(np.zeros(nvars), np.ones(nvars))
    res = milp(c=c, integrality=integrality, bounds=bounds,
               constraints=LinearConstraint(A.tocsr(), np.array(lbs), np.array(ubs)),
               options={'time_limit': 180, 'presolve': True, 'mip_rel_gap': 0.0})
    if res.x is None or not res.success:
        raise RuntimeError(f'E12 control balance assignment MILP failed: {res.status} {res.message}')
    mode = {}
    assignment = {}
    pair_counts = Counter()
    for bi, bid in enumerate(base_ids):
        chosen = [pi for pi in range(P) if res.x[var(bi, pi)] > 0.5]
        if len(chosen) != 1:
            raise RuntimeError(f'base {bid} assigned {len(chosen)} pairs')
        pair = pairs[chosen[0]]
        pair_key = '+'.join(pair)
        pair_counts[pair_key] += 1
        assignment[bid] = {
            'direct_styles': list(pair),
            'structured_styles': [x for x in STYLE_ORDER if x not in pair],
            'pair_scheme': pair_key,
        }
        for style in STYLE_ORDER:
            mode[(bid, style)] = 'direct' if style in pair else 'structured'
    for (bid, style), m in mode.items():
        b = base_by_id[bid]
    return mode, {
        'schema': 'e12_control_pair_assignment_v2',
        'seed': SEED,
        'method': 'MILP balanced randomization of six unordered two-of-four style pairs as Direct-only per base; selected styles duplicated x2 Direct, complement duplicated x2 Structured; same cells/natural rows/positions as E12_PAIRED',
        'style_order': list(STYLE_ORDER),
        'pairs_all': ['+'.join(p) for p in pairs],
        'constraints': {
            'per_base_direct_rows': 4, 'per_base_structured_rows': 4,
            'per_base_keyword_present_rows': 4, 'per_base_keyword_absent_rows': 4,
            'per_base_total_rows': 8,
            'global_style_direct_base_count_each': 122,
            'per_task_style_direct_base_count_each': 61,
            'per_op_style_direct_base_count': 'floor/ceil half of operation base count',
            'per_pair_scheme_base_counts': 'floor/ceil(total/6) globally, within task and operation groups',
            'global_style_direct_rows_each': 244, 'global_style_structured_rows_each': 244,
        },
        'pair_scheme_counts': dict(sorted(pair_counts.items())),
        'assignment': dict(sorted(assignment.items())),
    }


def make_row(image_abs, question, instruction, target):
    return {
        'images': [image_abs],
        'messages': [
            {'role': 'user', 'content': f'<image>\n{question}\n\n{instruction}'},
            {'role': 'assistant', 'content': target},
        ],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx, dat = load_e10()
    synth, eligible_parents, excluded_series_parents = build_candidates(idx, dat)
    chosen, selection_meta = select_bases(eligible_parents)

    selections = []
    bases = []
    for k, rec in enumerate(chosen, 1):
        ir = rec['index']
        slots = rec['slots']
        target_structured = rec['data']['messages'][1]['content']
        ans = get_tag(target_structured, 'answer')
        if ans is None:
            raise ValueError(f'missing answer {ir["sample_id"]}')
        target_direct = f'<answer>{ans}</answer>'
        base_id = f'e12b{k:03d}'
        image_abs = rec['data']['images'][0]
        if not Path(image_abs).exists():
            raise FileNotFoundError(image_abs)
        base = {
            'base_id': base_id, 'rank': k, 'source_sample_id': ir['sample_id'],
            'parent_chart_id': ir['parent_chart_id'], 'task_type': ir['task_type'],
            'operation': ir.get('operation', ''), 'chart_type': ir['chart_type'],
            'template_family': ir.get('template_family', ''), 'unit': ir.get('unit', ''),
            'image': image_abs, 'display_image': ir['image'],
            'original_question': ir['question'], 'gold_answer': ans,
            'gold_evidence_text': get_tag(target_structured, 'evidence') or '',
            'gold_expression': get_tag(target_structured, 'expression') or '',
            'target_direct': target_direct, 'target_structured': target_structured,
            'slots': {
                'task_type': slots['task_type'], 'operation': slots.get('operation', ''),
                'operands': slots.get('operands', []), 'context': slots.get('context', ''),
                'context_style': slots.get('context_style', ''),
                'category': slots.get('category', ''), 'series': slots.get('series', ''),
                'evidence': slots['evidence'],
            },
        }
        bases.append(base)
        selections.append({**{kk: vv for kk, vv in base.items() if kk != 'slots'}, 'slots': base['slots']})

    cells = []
    style_rows = []
    for base in bases:
        variants = build_four(base['slots'], base['source_sample_id'])
        for vkey, style, kw_present, question, template_id in variants:
            cell_id = f"{base['base_id']}__{vkey}"
            cell = {
                'cell_id': cell_id, 'base_id': base['base_id'], 'variant_key': vkey,
                'source_sample_id': base['source_sample_id'], 'parent_chart_id': base['parent_chart_id'],
                'task_type': base['task_type'], 'operation': base['operation'],
                'chart_type': base['chart_type'], 'template_family': base['template_family'],
                'unit': base['unit'], 'image': base['image'], 'style': vkey, 'style_family': style,
                'keyword_present': kw_present, 'question': question,
                'question_sha256': text_hash(question), 'template_id': template_id,
                'source_question': base['original_question'],
                'target_direct': base['target_direct'], 'target_structured': base['target_structured'],
                'gold_answer': base['gold_answer'],
            }
            cells.append(cell)
            style_rows.append({
                'cell_id': cell_id, 'base_id': cell['base_id'], 'variant_key': vkey,
                'style': vkey, 'style_family': style, 'keyword_present': kw_present, 'question': question,
                'question_sha256': cell['question_sha256'], 'template_id': template_id,
                'task_type': cell['task_type'], 'operation': cell['operation'],
                'parent_chart_id': cell['parent_chart_id'], 'source_sample_id': cell['source_sample_id'],
                'gold_answer': cell['gold_answer'],
            })
    if len(cells) != len(bases) * 4:
        raise ValueError((len(cells), len(bases)))

    nat_idxs = [i for i, r in enumerate(idx) if r['task_type'] == 'natural']
    if len(nat_idxs) != 1500:
        raise ValueError(len(nat_idxs))
    nat_keep_sorted = sorted(nat_idxs, key=lambda i: (stable_hash('e12-natural-keep', idx[i]['sample_id']), idx[i]['sample_id']))[:N_NATURAL_AUX]
    nat_keep = sorted(nat_keep_sorted)
    nat_dropped = sorted(set(nat_idxs) - set(nat_keep))
    nat_records = []
    for i in nat_keep:
        ir = idx[i]
        dat_row = dat[i]
        nat_records.append({
            'sample_key': ir['sample_id'], 'source_sample_id': ir['sample_id'],
            'parent_chart_id': ir['parent_chart_id'], 'task_type': 'natural',
            'chart_type': ir['chart_type'], 'image': dat_row['images'][0],
            'question': ir['question'], 'gold_answer': ir['answer'],
            'row': {'images': list(dat_row['images']), 'messages': [dict(m) for m in dat_row['messages']]},
        })

    instructions = {
        'schema': 'e12_instruction_catalog_v1',
        'canonical': {
            'direct': {'id': 'direct_canonical', 'instruction': DIRECT_INSTRUCTION},
            'structured': {'id': 'structured_canonical', 'instruction': STRUCTURED_INSTRUCTION},
        },
        'heldout_unseen': {
            'direct': [{'id': f'heldout_direct_{i + 1:02d}', 'instruction': s} for i, s in enumerate(HELDOUT_DIRECT)],
            'structured': [{'id': f'heldout_structured_{i + 1:02d}', 'instruction': s} for i, s in enumerate(HELDOUT_STRUCTURED)],
        },
        'auxiliary_legacy_standard_suffix': {
            'id': 'legacy_standard_suffix', 'instruction': LEGACY_STANDARD_SUFFIX,
            'note': 'E10-A natural answer supervision is retained unchanged with this legacy prompt; it is not one of the two E12 controlled instruction modes.'
        },
    }
    train_instructions = {DIRECT_INSTRUCTION, STRUCTURED_INSTRUCTION, LEGACY_STANDARD_SUFFIX}
    all_heldout = HELDOUT_DIRECT + HELDOUT_STRUCTURED
    if len(set(all_heldout)) != len(all_heldout):
        raise ValueError('duplicate heldout')
    if any(s in train_instructions for s in all_heldout):
        raise ValueError('heldout overlaps training instruction')
    if any(DIRECT_INSTRUCTION == s or STRUCTURED_INSTRUCTION == s for s in all_heldout):
        raise ValueError('heldout canonical collision')

    unpaired_mode, control_assignment = assign_balanced_control_pairs(bases)

    positions = []
    for cell in cells:
        for slot in (0, 1):
            positions.append((f"cell:{cell['cell_id']}:slot{slot}", 'cell', cell, slot))
    for nr in nat_records:
        positions.append((f"natural:{nr['sample_key']}", 'natural', nr, None))
    positions.sort(key=lambda t: (stable_hash('e12-order-v1', t[0]), t[0]))
    if len(positions) != 3448:
        raise ValueError(len(positions))

    paired_rows, paired_index = [], []
    ctrl_rows, ctrl_index = [], []
    for pos_i, (pkey, ptype, obj, slot) in enumerate(positions):
        if ptype == 'natural':
            nr = obj
            pq = {'images': list(nr['row']['images']), 'messages': [dict(m) for m in nr['row']['messages']]}
            paired_rows.append(pq)
            ctrl_rows.append({'images': list(pq['images']), 'messages': [dict(m) for m in pq['messages']]})
            common = {
                'dataset_row': pos_i, 'position_key': pkey, 'arm_position': pos_i,
                'task_type': 'natural', 'style': 'natural_auxiliary', 'mode': 'standard_auxiliary',
                'instruction_id': 'legacy_standard_suffix', 'instruction': LEGACY_STANDARD_SUFFIX,
                'keyword_present': None, 'base_id': None, 'cell_id': None, 'variant_key': None,
                'chart_type': nr['chart_type'], 'operation': '', 'template_family': '', 'unit': '',
                'source_sample_id': nr['source_sample_id'], 'parent_chart_id': nr['parent_chart_id'],
                'image': nr['image'], 'question': nr['question'], 'gold_answer': nr['gold_answer'],
                'prompt_strategy': 'legacy_e10_a_natural_answer_only_unchanged',
            }
            paired_index.append({'sample_id': f'e12_pair_{pos_i + 1:04d}', **common})
            ctrl_index.append({'sample_id': f'e12_ctrl_{pos_i + 1:04d}', **common})
            continue
        cell = obj
        for arm_name, rows_out, index_out, prefix in [
            ('paired', paired_rows, paired_index, 'e12_pair'),
            ('control', ctrl_rows, ctrl_index, 'e12_ctrl'),
        ]:
            if arm_name == 'paired':
                mode = 'direct' if slot == 0 else 'structured'
            else:
                mode = unpaired_mode[(cell['base_id'], cell['style'])]
            instr = DIRECT_INSTRUCTION if mode == 'direct' else STRUCTURED_INSTRUCTION
            target = cell['target_direct'] if mode == 'direct' else cell['target_structured']
            row = make_row(cell['image'], cell['question'], instr, target)
            rows_out.append(row)
            entry = {
                'sample_id': f'{prefix}_{pos_i + 1:04d}',
                'dataset_row': pos_i, 'position_key': pkey, 'arm_position': pos_i,
                'base_id': cell['base_id'], 'cell_id': cell['cell_id'],
                'variant_key': cell['variant_key'], 'source_sample_id': cell['source_sample_id'],
                'parent_chart_id': cell['parent_chart_id'], 'task_type': cell['task_type'],
                'operation': cell['operation'], 'chart_type': cell['chart_type'],
                'template_family': cell['template_family'], 'unit': cell['unit'],
                'style': cell['style'], 'style_family': cell['style_family'], 'keyword_present': cell['keyword_present'],
                'mode': mode, 'instruction_id': 'direct_canonical' if mode == 'direct' else 'structured_canonical',
                'instruction': instr, 'question': cell['question'], 'image': cell['image'],
                'gold_answer': cell['gold_answer'], 'pair_slot': slot,
                'prompt_strategy': 'paired_direct_structured_per_question' if arm_name == 'paired' else 'unpaired_single_mode_cell_replicated',
                'unpaired_assigned_mode': unpaired_mode.get((cell['base_id'], cell['style'])) if arm_name == 'control' else None,
            }
            if arm_name == 'control':
                entry.update({
                    'control_pair_scheme': control_assignment['assignment'][cell['base_id']]['pair_scheme'],
                    'control_direct_styles': control_assignment['assignment'][cell['base_id']]['direct_styles'],
                    'control_structured_styles': control_assignment['assignment'][cell['base_id']]['structured_styles'],
                })
            index_out.append(entry)
    if len(paired_rows) != len(ctrl_rows) or len(paired_rows) != 3448:
        raise ValueError((len(paired_rows), len(ctrl_rows)))

    dump_jsonl(OUT / 'base_selection_244.jsonl', selections)
    dump_jsonl(OUT / 'question_styles_976.jsonl', style_rows)
    dump_jsonl(OUT / 'e12_train_3448.jsonl', paired_rows)
    dump_jsonl(OUT / 'e12_train_index_3448.jsonl', paired_index)
    dump_jsonl(OUT / 'control_unpaired_train_3448.jsonl', ctrl_rows)
    dump_jsonl(OUT / 'control_unpaired_index_3448.jsonl', ctrl_index)
    (OUT / 'instructions.json').write_text(json.dumps(instructions, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    (OUT / 'control_pair_assignment.json').write_text(json.dumps(control_assignment, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    def dist(chosen_list, keyfn):
        return dict(sorted(Counter(keyfn(c) for c in chosen_list).items()))

    selection_manifest = {
        'schema': 'e12_base_selection_manifest_v1',
        'seed': SEED,
        'selection_source': 'v6/manifests/e10_a_index.jsonl + v6/data/e10_a.jsonl',
        'eligibility': 'synthetic lookup/calculate rows, one task per unique parent chart, 244 distinct parents; parents whose evidence labels contain the standalone word series excluded',
        'excluded_label_series_parents': sorted(excluded_series_parents),
        'requested_counts': {'lookup': N_LOOKUP, 'calculate': N_CALC, 'unique_parents': N_BASES},
        'candidate_meta': selection_meta,
        'selected_counts': {
            'total': len(bases),
            'task_type': dist(bases, lambda b: b['task_type']),
            'operation': dist(bases, lambda b: b['operation'] or 'lookup'),
            'chart_type': dist(bases, lambda b: b['chart_type']),
            'template_family': dist(bases, lambda b: b['template_family']),
            'unit': dist(bases, lambda b: b['unit']),
            'unique_parents': len({b['parent_chart_id'] for b in bases}),
            'unique_images': len({b['image'] for b in bases}),
        },
    }
    (OUT / 'selection_manifest.json').write_text(json.dumps(selection_manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    arms_budget = {
        'schema': 'e12_arms_and_budget_v2',
        'status': 'CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED',
        'reference_equal_step_budget': {
            'arms': ['E10_A', 'E11'],
            'rows_per_epoch': 3448, 'epochs': 2, 'per_device_batch_size': 2,
            'gradient_accumulation_steps': 8, 'effective_batch_size': 16,
            'microbatches_per_epoch': 1724, 'total_microbatches_over_2_epochs': 3448,
            'optimizer_steps_per_epoch': 216, 'total_optimizer_steps': 432,
            'tail_accum_microbatches_per_epoch': 4, 'tail_accum_steps': [216, 432],
        },
        'E12_PAIRED': {
            'role': 'paired instruction supervision treatment; same question/style trained under both canonical direct and structured instructions',
            'dataset': 'v8/data/e12/e12_train_3448.jsonl',
            'index': 'v8/data/e12/e12_train_index_3448.jsonl',
            'counts': {
                'total_rows': 3448, 'synthetic_mode_rows': 1952, 'natural_auxiliary_rows': 1496,
                'direct_synthetic_rows': 976, 'structured_synthetic_rows': 976,
                'direct_cells': 976, 'structured_cells': 976, 'paired_base_style_cells': 976,
                'style_kw_present_rows_each': 488, 'style_kw_absent_rows_each': 488,
            },
            'budget': {'epochs': 2, 'per_device_batch_size': 2, 'gradient_accumulation_steps': 8,
                       'effective_batch_size': 16, 'microbatches_per_epoch': 1724,
                       'microbatches_total': 3448, 'optimizer_steps_per_epoch': 216,
                       'optimizer_steps_total': 432, 'tail_accum_microbatches_per_epoch': 4,
                       'tail_accum_steps': [216, 432]},
            'paired_cell_definition': 'each base_id x style cell has exactly one canonical direct row and one canonical structured row for the identical question/image/gold',
            'natural_auxiliary': '1496 unchanged E10-A natural answer-only rows with legacy prompt; same rows/order in both arms; not part of controlled new-instruction modes',
        },
        'CONTROL_UNPAIRED': {
            'role': 'corrected equal-budget unpaired-modes control: same rows, styles, mode marginals, per-base supervision, targets, natural rows and position schedule as E12_PAIRED, but every base gets 2 Direct-only styles (each duplicated x2) and 2 Structured-only styles (each duplicated x2); no base has zero direct or zero structured supervision and no base-style cell has both modes',
            'dataset': 'v8/data/e12/control_unpaired_train_3448.jsonl',
            'index': 'v8/data/e12/control_unpaired_index_3448.jsonl',
            'assignment_file': 'v8/data/e12/control_pair_assignment.json',
            'counts': {
                'total_rows': 3448, 'synthetic_mode_rows': 1952, 'natural_auxiliary_rows': 1496,
                'direct_synthetic_rows': 976, 'structured_synthetic_rows': 976,
                'direct_cells': 488, 'structured_cells': 488, 'paired_cells_with_both_modes': 0,
                'style_kw_present_rows_each': 488, 'style_kw_absent_rows_each': 488,
                'direct_rows_per_base': 4, 'structured_rows_per_base': 4,
                'keyword_present_rows_per_base': 4, 'keyword_absent_rows_per_base': 4,
                'total_rows_per_base': 8,
                'bases_with_zero_direct': 0, 'bases_with_zero_structured': 0,
                'bases_matching_paired_direct_and_structured_counts_4_4': 244,
                'pair_schemes': 6, 'pair_scheme_counts': control_assignment['pair_scheme_counts'],
                'per_style_direct_rows_each': 244, 'per_style_structured_rows_each': 244,
                'per_task_direct_rows_lookup_calculate': [488, 488],
                'per_task_structured_rows_lookup_calculate': [488, 488],
                'per_style_direct_bases_per_task': 61,
                'assistant_target_multiset_equal_to_paired_per_base_and_global': True,
                'supervised_target_token_totals_equal_to_paired': True,
            },
            'budget': {'epochs': 2, 'per_device_batch_size': 2, 'gradient_accumulation_steps': 8,
                       'effective_batch_size': 16, 'microbatches_per_epoch': 1724,
                       'microbatches_total': 3448, 'optimizer_steps_per_epoch': 216,
                       'optimizer_steps_total': 432, 'tail_accum_microbatches_per_epoch': 4,
                       'tail_accum_steps': [216, 432]},
            'assignment': 'per base, MILP balanced randomization seed42 over the six unordered two-of-four style pairs as Direct-only; chosen two styles duplicated x2 Direct, complementary two styles duplicated x2 Structured; balanced globally/task/operation across pair schemes, each style 122 Direct bases globally and 61 Direct bases per task; per-operation style counts floor/ceil half because odd base totals (37/31) cannot split exactly; global and per-operation Direct/Structured row totals remain exact and per-base targets/tokens exact',
            'order_control': 'same fixed position schedule keys and slot positions as E12_PAIRED; natural rows same positions; order deterministic seed42 hash',
        },
        'naturally_dropped_auxiliary_rows': sorted(idx[i]['sample_id'] for i in nat_dropped),
        'natural_aux_rows_total_source': len(nat_idxs),
        'natural_aux_rows_kept': len(nat_records),
        'why_1496_natural': '244 bases x 4 styles x 2 modes = 1952 synthetic rows; keeping 1496 of 1500 natural aux rows gives exactly 3448 total rows, 2 epochs, 1724 microbatches/epoch, 432 optimizer steps and tail-4 exactly matching E10-A/E11; four natural auxiliary rows dropped deterministically to preserve exact equal-budget.',
        'limitations': [
            'E12 reduces unique synthetic base parent charts to 244 (from 974 in E10-A/E11) to fit paired instruction crossing at the exact E10-A/E11 optimizer-step budget; generalization from fewer unique charts is a design tradeoff.',
            'The 1496 natural rows are auxiliary legacy-prompt answer-only supervision and are not part of the direct-vs-structured instruction treatment.',
            'Natural-1500 was trimmed by 4 rows solely for exact row/step/tail budget matching; IDs are recorded.',
            'For odd operation groups (difference 37, average 31), style-level Direct base counts can differ by at most one base (2 rows) because integer half is impossible; per-operation Direct/Structured totals and all per-base balances are exact.',
            'This file records refrozen design/data only; smoke training authorized separately; formal training is not authorized; no formal model/adapter/run/weights exist for E12 yet.'
        ],
    }
    (OUT / 'arms_and_budget.json').write_text(json.dumps(arms_budget, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    files = [
        'base_selection_244.jsonl', 'question_styles_976.jsonl', 'e12_train_3448.jsonl',
        'e12_train_index_3448.jsonl', 'control_unpaired_train_3448.jsonl',
        'control_unpaired_index_3448.jsonl', 'instructions.json', 'selection_manifest.json',
        'arms_and_budget.json', 'control_pair_assignment.json',
    ]
    hashes = {name: sha256_file(OUT / name) for name in files}
    for name, expected in EXPECTED_PAIRED_FILES.items():
        if hashes[name] != expected:
            raise RuntimeError(f'E12_PAIRED file changed during control refreeze: {name} {hashes[name]} != {expected}')
    freeze = {
        'schema': 'e12_data_manifest_freeze_v2',
        'seed': SEED,
        'refrozen_at': '2026-12-27',
        'refreeze_reason': 'Corrected CONTROL_UNPAIRED allocation to per-base balanced direct/structured supervision (4/4 rows per base; balanced six pair-scheme randomization) and added target/token equality evidence; E12_PAIRED data is byte-unchanged from v1 commit 8ac15ec.',
        'e12_paired_unchanged': True,
        'e12_paired_expected_sha256': EXPECTED_PAIRED_FILES,
        'previous_freeze_commit': '8ac15ecc00a37139d8df1a385d5454670bdf221d',
        'files': hashes,
        'counts': {
            'base_selections': len(selections), 'style_questions': len(style_rows),
            'paired_rows': len(paired_rows), 'control_rows': len(ctrl_rows),
            'natural_rows': len(nat_records), 'dropped_natural_rows': len(nat_dropped),
        },
        'budget': {
            'rows': 3448, 'epochs': 2, 'per_device_batch_size': 2,
            'gradient_accumulation_steps': 8, 'microbatches_per_epoch': 1724,
            'optimizer_steps_per_epoch': 216, 'total_optimizer_steps': 432,
            'tail_accum_microbatches_per_epoch': 4,
        },
        'status': 'CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED',
    }
    (OUT / 'manifest_freeze.json').write_text(json.dumps(freeze, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    checksum_lines = []
    for name in sorted(files + ['manifest_freeze.json']):
        checksum_lines.append(f'{sha256_file(OUT / name)}  {name}')
    (OUT / 'checksums.sha256').write_text('\n'.join(checksum_lines) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'ok', 'base_selections': len(selections), 'rows': len(paired_rows),
                      'control_rows': len(ctrl_rows), 'selected': selection_manifest['selected_counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
