#!/usr/bin/env python3
"""Audit and document frozen E12 data preparation and equal-budget controls."""
import hashlib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'v7/scripts'))
from chart_eval import get_tag
from e11_rewrite_lib import stable_hash, token_jaccard
from e12_question_templates import delete_series

D = ROOT / 'v8/data/e12'
REP = ROOT / 'v8/reports/e12_data_audit'
E10_IDX = ROOT / 'v6/manifests/e10_a_index.jsonl'
E10_DAT = ROOT / 'v6/data/e10_a.jsonl'
KW_Q = ROOT / 'v7/reports/e11_keyword_experiment/questions_300.jsonl'
KW_MIN_Q = ROOT / 'v7/reports/e11_keyword_minimal/questions_150.jsonl'
E11_GOLD = ROOT / 'v7/reports/e11_eval/gold_eval_1050.jsonl'
CANON_D = 'Return only the final answer.'
CANON_S = 'Provide the supporting evidence, expression and answer.'
LEGACY = 'Answer the question using the chart.'


def loadl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    checks = {}

    def rec(name, ok, detail=None):
        checks[name] = {'pass': bool(ok), 'detail': detail}

    idx = loadl(E10_IDX); dat = loadl(E10_DAT)
    e10_by_id = {r['sample_id']: (i, r, dat[i]) for i, r in enumerate(idx)}
    bases = loadl(D / 'base_selection_244.jsonl')
    styles = loadl(D / 'question_styles_976.jsonl')
    p_rows = loadl(D / 'e12_train_3448.jsonl')
    p_idx = loadl(D / 'e12_train_index_3448.jsonl')
    c_rows = loadl(D / 'control_unpaired_train_3448.jsonl')
    c_idx = loadl(D / 'control_unpaired_index_3448.jsonl')
    instr = json.loads((D / 'instructions.json').read_text())
    arms = json.loads((D / 'arms_and_budget.json').read_text())
    sel_man = json.loads((D / 'selection_manifest.json').read_text())
    freeze = json.loads((D / 'manifest_freeze.json').read_text())

    files = [
        'base_selection_244.jsonl', 'question_styles_976.jsonl', 'e12_train_3448.jsonl',
        'e12_train_index_3448.jsonl', 'control_unpaired_train_3448.jsonl',
        'control_unpaired_index_3448.jsonl', 'instructions.json', 'selection_manifest.json',
        'arms_and_budget.json',
    ]
    rec('freeze_hashes_match', all(sha(D / n) == freeze['files'][n] for n in files), {'files': len(files)})
    sums = {}
    for line in (D / 'checksums.sha256').read_text().splitlines():
        h, name = line.split('  ', 1); sums[name] = h
    rec('checksums_sha256_match', all(sha(D / n) == sums.get(n) for n in files + ['manifest_freeze.json']),
        {'entries': len(sums)})
    rec('freeze_v2_control_refrozen_and_paired_unchanged',
        freeze.get('schema') == 'e12_data_manifest_freeze_v2' and freeze.get('e12_paired_unchanged') is True and
        all(freeze.get('e12_paired_expected_sha256', {}).get(n) == sha(D / n) for n in ('e12_train_3448.jsonl', 'e12_train_index_3448.jsonl')),
        freeze.get('refreeze_reason'))

    rec('base_selection_count', len(bases) == 244, len(bases))
    rec('base_selection_122_lookup_122_calculate',
        Counter(b['task_type'] for b in bases) == {'lookup': 122, 'calculate': 122},
        dict(Counter(b['task_type'] for b in bases)))
    rec('base_unique_parents_244', len({b['parent_chart_id'] for b in bases}) == 244)
    rec('base_unique_images_244', len({b['image'] for b in bases}) == 244)
    rec('base_images_exist', all(Path(b['image']).exists() for b in bases))
    rec('base_labels_no_standalone_series_word',
        not any(re.search(r'\bseries\b', str(e.get(k, '') or ''), re.I)
                for b in bases for e in b['slots']['evidence'] for k in ('category', 'series')))
    rec('base_selected_parents_in_excluded',
        not any(b['parent_chart_id'] == p for b in bases for p in sel_man.get('excluded_label_series_parents', [])))

    rec('style_questions_count_976', len(styles) == 976, len(styles))
    rec('style_four_each_244',
        Counter(r['variant_key'] for r in styles) == {'synth_kw': 244, 'synth_nokw': 244, 'natural_kw': 244, 'natural_nokw': 244},
        dict(Counter(r['variant_key'] for r in styles)))
    rec('style_keyword_true_false_balanced',
        Counter(r['keyword_present'] for r in styles) == {True: 488, False: 488},
        dict(Counter(r['keyword_present'] for r in styles)))
    by_base_style = defaultdict(dict)
    for r in styles:
        by_base_style[r['base_id']][r['variant_key']] = r
    deletion_ok = kw_counts_ok = label_ok = num_ok = natural_diff_ok = True
    jac = []
    base_by_id = {b['base_id']: b for b in bases}
    from e11_rewrite_lib import numeric_tokens
    for bid, d in by_base_style.items():
        if set(d) != {'synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw'}:
            deletion_ok = False; continue
        for family in ('synth', 'natural'):
            kw = d[f'{family}_kw']['question']; no = d[f'{family}_nokw']['question']
            if delete_series(kw) != no:
                deletion_ok = False
            if len(re.findall(r'\bseries\b', kw, re.I)) != 1 or re.search(r'\bseries\b', no, re.I):
                kw_counts_ok = False
            if re.search(r'\bcolumn\b', kw, re.I) or re.search(r'\bcolumn\b', no, re.I):
                kw_counts_ok = False
        if d['natural_kw']['question'] == d['synth_kw']['question']:
            natural_diff_ok = False
        jac.append(token_jaccard(d['synth_kw']['question'], d['natural_kw']['question']))
        b = base_by_id[bid]
        for qr in d.values():
            for e in b['slots']['evidence']:
                for k in ('category', 'series'):
                    v = str(e.get(k, '') or '')
                    if v and v not in qr['question']:
                        label_ok = False
            if Counter(numeric_tokens(qr['question'])) != Counter(numeric_tokens(b['original_question'])):
                num_ok = False
    rec('keyword_pairs_exact_series_deletion', deletion_ok)
    rec('keyword_presence_one_vs_zero_no_column', kw_counts_ok)
    rec('all_evidence_labels_preserved', label_ok)
    rec('all_numeric_tokens_preserved_vs_original', num_ok)
    rec('naturalized_differs_from_synthetic_all_bases', natural_diff_ok,
        {'token_jaccard_mean': round(sum(jac) / len(jac), 4), 'min': round(min(jac), 4), 'max': round(max(jac), 4)})

    rec('paired_and_control_row_counts_3448', len(p_rows) == len(p_idx) == len(c_rows) == len(c_idx) == 3448,
        [len(p_rows), len(p_idx), len(c_rows), len(c_idx)])
    rec('paired_control_counts',
        Counter(r['task_type'] for r in p_idx) == {'natural': 1496, 'lookup': 976, 'calculate': 976} ==
        Counter(r['task_type'] for r in c_idx),
        dict(Counter(r['task_type'] for r in p_idx)))
    rec('paired_style_x_mode_counts',
        Counter((r['style'], r['mode']) for r in p_idx if r['task_type'] != 'natural') ==
        {(s, m): 244 for s in ('synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw') for m in ('direct', 'structured')})
    rec('control_style_x_mode_counts',
        Counter((r['style'], r['mode']) for r in c_idx if r['task_type'] != 'natural') ==
        {(s, m): 244 for s in ('synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw') for m in ('direct', 'structured')})

    paired_cell_modes = defaultdict(list)
    ctrl_cell_modes = defaultdict(list)
    for r in p_idx:
        if r['task_type'] != 'natural':
            paired_cell_modes[(r['base_id'], r['style'])].append(r['mode'])
    for r in c_idx:
        if r['task_type'] != 'natural':
            ctrl_cell_modes[(r['base_id'], r['style'])].append(r['mode'])
    rec('paired_cells_complete_both_modes',
        len(paired_cell_modes) == 976 and all(sorted(v) == ['direct', 'structured'] for v in paired_cell_modes.values()))
    rec('control_cells_single_mode_repeated',
        len(ctrl_cell_modes) == 976 and all(len(v) == 2 and v[0] == v[1] for v in ctrl_cell_modes.values()) and
        all(len({r['mode'] for r in c_idx if r['task_type'] != 'natural' and (r['base_id'], r['style']) == k}) == 1 for k in ctrl_cell_modes))
    rec('control_cells_direct488_structured488',
        Counter(v[0] for v in ctrl_cell_modes.values()) == {'direct': 488, 'structured': 488},
        dict(Counter(v[0] for v in ctrl_cell_modes.values())))

    control_assignment = json.loads((D / 'control_pair_assignment.json').read_text())
    style_list = ['synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw']
    pair_combo_keys = []
    import itertools as _it
    for _pair in _it.combinations(style_list, 2):
        pair_combo_keys.append('+'.join(_pair))
    assigns = control_assignment['assignment']
    rec('control_assignment_file_244_bases_six_pairs', len(assigns) == 244 and len(set(assigns)) == 244,
        {'bases': len(assigns), 'pairs_all': control_assignment.get('pairs_all')})
    scheme_counts = Counter(v['pair_scheme'] for v in assigns.values())
    rec('control_pair_schemes_balanced_global',
        set(scheme_counts) == set(pair_combo_keys) and min(scheme_counts.values()) >= 40 and max(scheme_counts.values()) <= 41,
        dict(scheme_counts))
    assign_ok = True
    for bid, v in assigns.items():
        if len(v['direct_styles']) != 2 or len(v['structured_styles']) != 2:
            assign_ok = False
        if set(v['direct_styles']) | set(v['structured_styles']) != set(style_list) or set(v['direct_styles']) & set(v['structured_styles']):
            assign_ok = False
        if v['pair_scheme'] != '+'.join(v['direct_styles']):
            assign_ok = False
    rec('control_assignment_each_base_two_direct_two_structured_disjoint', assign_ok)

    def base_mode_counts(rows):
        d = defaultdict(Counter)
        for r in rows:
            if r['task_type'] == 'natural':
                continue
            x = d[r['base_id']]
            x['total'] += 1; x[r['mode']] += 1; x['kwT' if r['keyword_present'] else 'kwF'] += 1
        return d
    bm_p = base_mode_counts(p_idx); bm_c = base_mode_counts(c_idx)
    tuple_ok = lambda d: len(d) == 244 and all(x['direct'] == 4 and x['structured'] == 4 and x['kwT'] == 4 and x['kwF'] == 4 and x['total'] == 8 for x in d.values())
    rec('per_base_4_direct_4_structured_4_kw_4_nokw_both_arms', tuple_ok(bm_p) and tuple_ok(bm_c),
        {'paired_dist': {str(list(k)): v for k, v in Counter((x['direct'], x['structured'], x['kwT'], x['kwF']) for x in bm_p.values()).items()},
         'control_dist': {str(list(k)): v for k, v in Counter((x['direct'], x['structured'], x['kwT'], x['kwF']) for x in bm_c.values()).items()}})
    rec('zero_bases_missing_direct_or_structured_both_arms',
        all(x['direct'] > 0 and x['structured'] > 0 for x in list(bm_p.values()) + list(bm_c.values())))
    rec('control_has_244_bases_matching_paired_4_4',
        sum(1 for bid in bm_p if bm_p[bid]['direct'] == bm_c[bid]['direct'] == 4 and bm_p[bid]['structured'] == bm_c[bid]['structured'] == 4) == 244)
    mode_map_ok = True
    for r in c_idx:
        if r['task_type'] == 'natural':
            continue
        want = 'direct' if r['style'] in assigns[r['base_id']]['direct_styles'] else 'structured'
        if r['mode'] != want or r.get('control_pair_scheme') != assigns[r['base_id']]['pair_scheme']:
            mode_map_ok = False
        if r['mode'] == 'direct' and r['style'] not in assigns[r['base_id']]['direct_styles']:
            mode_map_ok = False
        if r['mode'] == 'structured' and r['style'] not in assigns[r['base_id']]['structured_styles']:
            mode_map_ok = False
    rec('control_cell_modes_match_pair_assignment', mode_map_ok)

    def marginals(rows):
        c = Counter()
        for r in rows:
            if r['task_type'] == 'natural':
                continue
            op = r['operation'] or 'lookup'
            k = 'present' if r['keyword_present'] else 'absent'
            c[('style_mode', r['style'], r['mode'])] += 1
            c[('task_style_mode', r['task_type'], r['style'], r['mode'])] += 1
            c[('op_mode', op, r['mode'])] += 1
            c[('op_style_mode', op, r['style'], r['mode'])] += 1
            c[('kw_mode', k, r['mode'])] += 1
            c[('task_kw_mode', r['task_type'], k, r['mode'])] += 1
        return c
    pm = marginals(p_idx); cm = marginals(c_idx)
    rec('style_mode_marginals_equal_between_arms',
        all(pm[k] == cm[k] for k in list(pm) + list(cm) if k[0] == 'style_mode'))
    rec('task_style_mode_marginals_equal_between_arms',
        all(pm[k] == cm[k] for k in list(pm) + list(cm) if k[0] == 'task_style_mode'))
    rec('operation_mode_totals_equal_between_arms_exact',
        all(pm[k] == cm[k] for k in list(pm) + list(cm) if k[0] == 'op_mode'),
        {str(k): [pm[k], cm[k]] for k in sorted(k for k in set(pm) | set(cm) if k[0] == 'op_mode')})
    rec('keyword_mode_marginals_equal_between_arms',
        all(pm[k] == cm[k] for k in list(pm) + list(cm) if k[0] in ('kw_mode', 'task_kw_mode')))
    diffs = {str(k): abs(pm[k] - cm[k]) for k in set(pm) | set(cm) if k[0] == 'op_style_mode'}
    rec('operation_style_direct_rows_within_one_of_paired', all(v <= 1 for v in diffs.values()),
        {'max_abs_diff_rows': max(diffs.values()) if diffs else None, 'odd_group_note': 'difference=37 and average=31 have odd base counts; style-level rows differ by at most 1 because 2 rows per assigned base'})

    task_pair_ok = True; op_pair_ok = True
    group_defs_task = {'lookup': [b for b in bases if b['task_type'] == 'lookup'], 'calculate': [b for b in bases if b['task_type'] == 'calculate']}
    group_defs_op = {op: [b for b in bases if (b['operation'] or 'lookup') == op] for op in ('lookup', 'difference', 'average', 'sum', 'ratio')}
    for gname, g in list(group_defs_task.items()) + list(group_defs_op.items()):
        counts = Counter(assigns[b['base_id']]['pair_scheme'] for b in g)
        n_g = len(g)
        if set(counts) != set(pair_combo_keys) or any(not (math.floor(n_g / 6) <= counts[p] <= math.ceil(n_g / 6)) for p in pair_combo_keys):
            if gname in group_defs_task:
                task_pair_ok = False
            else:
                op_pair_ok = False
    rec('control_pair_schemes_balanced_within_task', task_pair_ok)
    rec('control_pair_schemes_balanced_within_operation', op_pair_ok)

    rec('same_fixed_position_schedule',
        [r['position_key'] for r in p_idx] == [r['position_key'] for r in c_idx],
        {'first_pos': p_idx[0]['position_key'], 'last_pos': p_idx[-1]['position_key']})
    order_cell_match = True
    for pr, cr, pi, ci in zip(p_rows, c_rows, p_idx, c_idx):
        if pi['position_key'] != ci['position_key']:
            order_cell_match = False; break
        if pi['task_type'] == 'natural':
            if pr != cr or pi['question'] != ci['question']:
                order_cell_match = False; break
        else:
            if pi['cell_id'] != ci['cell_id'] or pi['base_id'] != ci['base_id'] or pi['style'] != ci['style'] or pi['pair_slot'] != ci['pair_slot']:
                order_cell_match = False; break
    rec('same_cell_natural_schedule_positions', order_cell_match)

    direct_ok = struct_ok = plan_ok = target_gold_ok = prompt_ok = True
    for row, pi in zip(p_rows, p_idx):
        u = row['messages'][0]['content']; t = row['messages'][1]['content']
        if pi['task_type'] == 'natural':
            if pi['instruction'] != LEGACY or not u.endswith('\n' + LEGACY):
                prompt_ok = False
            if not (t.startswith('<answer>') and t.endswith('</answer>') and len(re.findall(r'</?answer>', t)) == 2):
                direct_ok = False
            if '<evidence>' in t or '<expression>' in t or '<plan>' in t:
                plan_ok = False
            continue
        exp_instr = CANON_D if pi['mode'] == 'direct' else CANON_S
        if pi['instruction'] != exp_instr:
            prompt_ok = False
        pieces = u.split('\n\n')
        if len(pieces) != 2 or not pieces[0].startswith('<image>\n') or pieces[1] != exp_instr:
            prompt_ok = False
        if pieces[0] != '<image>\n' + pi['question']:
            prompt_ok = False
        b = base_by_id[pi['base_id']]
        if pi['mode'] == 'direct':
            want = f"<answer>{b['gold_answer']}</answer>"
            if t != want or re.search(r'<(?:evidence|expression|plan)>', t):
                direct_ok = False
            if get_tag(t, 'answer') != b['gold_answer']:
                target_gold_ok = False
        else:
            if t != b['target_structured'] or '<plan>' in t:
                struct_ok = False
            for tag in ('evidence', 'expression', 'answer'):
                if f'<{tag}>' not in t or f'</{tag}>' not in t:
                    struct_ok = False
            if get_tag(t, 'answer') != b['gold_answer'] or get_tag(t, 'evidence') != b['gold_evidence_text']:
                target_gold_ok = False
    rec('prompts_canonical_or_legacy_exact', prompt_ok)
    rec('direct_targets_answer_only_exact_gold', direct_ok and target_gold_ok)
    rec('structured_targets_e10a_exact_no_plan', struct_ok and plan_ok)
    rec('structured_targets_not_used_in_control_direct_wrong', all(
        (cr['messages'][1]['content'] == (base_by_id[ci['base_id']]['target_direct'] if ci['mode'] == 'direct' else base_by_id[ci['base_id']]['target_structured']))
        for cr, ci in zip(c_rows, c_idx) if ci['task_type'] != 'natural'))

    # natural rows exact E10-A and dropped four
    nat_idx_map = {r['sample_id']: (r, dat[i]) for i, r in enumerate(idx) if r['task_type'] == 'natural'}
    kept_nat = {r['source_sample_id'] for r in p_idx if r['task_type'] == 'natural'}
    dropped = set(arms['naturally_dropped_auxiliary_rows'])
    rec('natural_kept_1496_and_dropped_4', len(kept_nat) == 1496 and len(dropped) == 4 and kept_nat | dropped == set(nat_idx_map) and not (kept_nat & dropped))
    nat_same = True
    for row, pi in zip(p_rows, p_idx):
        if pi['task_type'] != 'natural':
            continue
        ir, dr = nat_idx_map[pi['source_sample_id']]
        if row != dr or row['messages'][1]['content'] != dr['messages'][1]['content']:
            nat_same = False
    rec('natural_aux_rows_unchanged_from_e10a', nat_same)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / 'qwen/Qwen3-VL-2B-Instruct'), trust_remote_code=True)
    tok_cache = {}
    def tok_len(t):
        if t not in tok_cache:
            tok_cache[t] = len(tokenizer(t, add_special_tokens=False)['input_ids'])
        return tok_cache[t]

    def collect_targets(rows, index_rows):
        gc = Counter(); bc = defaultdict(Counter); bt = defaultdict(int); total_tok = 0
        for row, ix in zip(rows, index_rows):
            t = row['messages'][1]['content']
            w = tok_len(t)
            gc[t] += 1; total_tok += w
            if ix['task_type'] != 'natural':
                bc[ix['base_id']][t] += 1; bt[ix['base_id']] += w
        return gc, bc, bt, total_tok
    pgc, pbc, pbt, p_total_tok = collect_targets(p_rows, p_idx)
    cgc, cbc, cbt, c_total_tok = collect_targets(c_rows, c_idx)
    target_per_base_ok = (len(pbc) == len(cbc) == 244 and
                          all(pbc[k] == cbc[k] for k in pbc) and
                          all(pbc[b['base_id']][b['target_direct']] == 4 and pbc[b['base_id']][b['target_structured']] == 4 for b in bases) and
                          all(cbc[b['base_id']][b['target_direct']] == 4 and cbc[b['base_id']][b['target_structured']] == 4 for b in bases))
    rec('assistant_target_multiset_equal_per_base_and_global', target_per_base_ok and pgc == cgc,
        {'bases_equal': sum(1 for k in pbc if pbc[k] == cbc[k]), 'global_unique_targets_paired': len(pgc),
         'global_unique_targets_control': len(cgc), 'natural_rows_included_global': True})
    rec('supervised_target_token_totals_equal',
        p_total_tok == c_total_tok and all(pbt[k] == cbt[k] for k in pbt) and len(pbt) == len(cbt) == 244,
        {'paired_total': p_total_tok, 'control_total': c_total_tok,
         'per_base_tokens_equal': sum(1 for k in pbt if pbt[k] == cbt[k]),
         'tokenizer': 'qwen/Qwen3-VL-2B-Instruct local; assistant target only; add_special_tokens=false'})

    # instruction catalog
    held = instr['heldout_unseen']
    all_held = [x['instruction'] for x in held['direct']] + [x['instruction'] for x in held['structured']]
    train_strings = {CANON_D, CANON_S, LEGACY}
    rec('heldout_catalog_4_plus_4_unique',
        len(held['direct']) == 4 and len(held['structured']) == 4 and len(all_held) == len(set(all_held)))
    rec('heldout_disjoint_from_train_and_canonical',
        not (set(all_held) & train_strings) and all(x not in train_strings for x in all_held))
    train_prompt_text = '\n'.join(r['messages'][0]['content'] for r in p_rows) + '\n' + '\n'.join(r['messages'][0]['content'] for r in c_rows)
    rec('no_heldout_instruction_in_training_prompts', all(x not in train_prompt_text for x in all_held))

    # budget
    rows = 3448; per_epoch = rows // 2; steps_epoch = math.ceil(per_epoch / 8); tail = per_epoch - (steps_epoch - 1) * 8
    ref = arms['reference_equal_step_budget']
    budget_match = (
        ref['rows_per_epoch'] == rows and ref['epochs'] == 2 and ref['per_device_batch_size'] == 2 and
        ref['gradient_accumulation_steps'] == 8 and ref['microbatches_per_epoch'] == per_epoch == 1724 and
        ref['optimizer_steps_per_epoch'] == steps_epoch == 216 and ref['total_optimizer_steps'] == steps_epoch * 2 == 432 and
        ref['tail_accum_microbatches_per_epoch'] == tail == 4 and
        arms['E12_PAIRED']['budget']['microbatches_per_epoch'] == 1724 and
        arms['E12_PAIRED']['budget']['optimizer_steps_total'] == 432 and
        arms['CONTROL_UNPAIRED']['budget']['microbatches_per_epoch'] == 1724 and
        arms['CONTROL_UNPAIRED']['budget']['optimizer_steps_total'] == 432)
    rec('exact_equal_budget_3448_rows_432_steps_tail4', budget_match,
        {'rows': rows, 'microbatches_per_epoch': per_epoch, 'steps_per_epoch': steps_epoch,
         'total_steps': steps_epoch * 2, 'tail_microbatches': tail})

    # leakage
    kw_parents = {r['parent_chart_id'] for r in loadl(KW_Q)}
    kwm_parents = {r['parent_chart_id'] for r in loadl(KW_MIN_Q)}
    eval_parents = {r['parent_chart_id'] for r in loadl(E11_GOLD)}
    selected_parents = {b['parent_chart_id'] for b in bases}
    nat_parents = {r['parent_chart_id'] for r in p_idx if r['task_type'] == 'natural'}
    rec('base_parents_disjoint_keyword_eval_and_minimal',
        len(selected_parents & kw_parents) == 0 and len(selected_parents & kwm_parents) == 0,
        {'keyword_parents': len(kw_parents), 'overlap': len(selected_parents & kw_parents)})
    rec('all_e12_parents_disjoint_keyword_probes',
        len((selected_parents | nat_parents) & (kw_parents | kwm_parents)) == 0,
        {'overlap': len((selected_parents | nat_parents) & (kw_parents | kwm_parents))})
    rec('all_e12_parents_disjoint_e11_eval_gold_parents',
        len((selected_parents | nat_parents) & eval_parents) == 0,
        {'eval_parents': len(eval_parents), 'overlap': len((selected_parents | nat_parents) & eval_parents)})
    rec('all_image_paths_exist',
        all(Path(r['images'][0]).exists() for r in p_rows + c_rows))

    failed = [k for k, v in checks.items() if not v['pass']]
    validation = {
        'schema': 'e12_data_audit_v2',
        'all_pass': not failed,
        'failed': failed,
        'checks': checks,
        'summary': {
            'base_rows': len(bases), 'style_questions': len(styles),
            'paired_rows': len(p_rows), 'control_rows': len(c_rows),
            'natural_kept': len(kept_nat), 'natural_dropped': sorted(dropped),
            'paired_synthetic_rows': 1952, 'control_synthetic_rows': 1952,
            'paired_direct_synthetic': 976, 'paired_structured_synthetic': 976,
            'control_direct_synthetic': 976, 'control_structured_synthetic': 976,
            'paired_cells_both_modes': 976, 'control_cells_single_mode': 976,
            'control_per_base_direct_structured_kw_absent_dist': {str(list(k)): v for k, v in Counter((x['direct'], x['structured'], x['kwT'], x['kwF']) for x in bm_c.values()).items()},
            'paired_per_base_direct_structured_kw_absent_dist': {str(list(k)): v for k, v in Counter((x['direct'], x['structured'], x['kwT'], x['kwF']) for x in bm_p.values()).items()},
            'control_pair_scheme_counts': dict(sorted(scheme_counts.items())),
            'paired_assistant_target_token_total': p_total_tok,
            'control_assistant_target_token_total': c_total_tok,
            'assistant_target_multiset_equal_global': bool(pgc == cgc),
            'assistant_target_multiset_equal_bases': sum(1 for k in pbc if pbc[k] == cbc[k]),
            'rows_per_epoch': rows, 'microbatches_per_epoch': per_epoch,
            'optimizer_steps_per_epoch': steps_epoch, 'total_optimizer_steps': steps_epoch * 2,
            'tail_accum_microbatches_per_epoch': tail,
        },
    }
    REP.mkdir(parents=True, exist_ok=True)
    (REP / 'validation_e12_data.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    # distribution CSV
    lines = ['section,key,count']
    def add(section, counter):
        for k, v in sorted(counter.items(), key=lambda kv: str(kv[0])):
            lines.append(f'{section},{k},{v}')
    add('selected_task', Counter(b['task_type'] for b in bases))
    add('selected_operation', Counter(b['operation'] or 'lookup' for b in bases))
    add('selected_chart', Counter(b['chart_type'] for b in bases))
    add('selected_template', Counter(b['template_family'] for b in bases))
    add('selected_unit', Counter(b['unit'] for b in bases))
    add('paired_style', Counter(r['style'] for r in p_idx if r['task_type'] != 'natural'))
    add('paired_style_mode', Counter(f"{r['style']}|{r['mode']}" for r in p_idx if r['task_type'] != 'natural'))
    add('paired_task_style', Counter(f"{r['task_type']}|{r['style']}" for r in p_idx if r['task_type'] != 'natural'))
    add('control_style_mode', Counter(f"{r['style']}|{r['mode']}" for r in c_idx if r['task_type'] != 'natural'))
    add('control_pair_scheme', scheme_counts)
    add('paired_per_base_mode_count_tuple', Counter(f"direct={x['direct']}|structured={x['structured']}|kw={x['kwT']}|nokw={x['kwF']}" for x in bm_p.values()))
    add('control_per_base_mode_count_tuple', Counter(f"direct={x['direct']}|structured={x['structured']}|kw={x['kwT']}|nokw={x['kwF']}" for x in bm_c.values()))
    add('natural_chart', Counter(r['chart_type'] for r in p_idx if r['task_type'] == 'natural'))
    (REP / 'distribution_summary.csv').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # examples
    ex_bases = [b for b in bases if b['task_type'] == 'lookup'][:1] + [b for b in bases if b['task_type'] == 'calculate'][:1]
    ex = []
    for b in ex_bases:
        d = by_base_style[b['base_id']]
        ex.append({
            'base_id': b['base_id'], 'source_sample_id': b['source_sample_id'],
            'task_type': b['task_type'], 'operation': b['operation'],
            'original_question': b['original_question'], 'gold_answer': b['gold_answer'],
            'questions': {k: d[k]['question'] for k in ('synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw')},
            'structured_target_unchanged': b['target_structured'],
            'direct_target': b['target_direct'],
        })
    (REP / 'style_examples.json').write_text(json.dumps(ex, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    md = []
    md.append('# E12 design/data-preparation audit (v2 control refreeze)')
    md.append('')
    md.append('**Status:** `CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED`; no formal E12 model/run/weights exist.')
    md.append('')
    md.append(f"- Validation: **{'ALL PASS' if validation['all_pass'] else 'FAILED'}** ({len(checks)-len(failed)}/{len(checks)} checks). Failed: {failed}")
    md.append('- Files are frozen in `v8/data/e12/manifest_freeze.json` (schema v2) and `checksums.sha256`.')
    md.append('- **E12_PAIRED is byte-unchanged** from v1 commit `8ac15ec`: `e12_train_3448.jsonl` sha256 `fdc5c257a8c8...d4e57385`; `e12_train_index_3448.jsonl` sha256 `edf7ecab625d...633354c145`. Only CONTROL_UNPAIRED, assignment metadata, and experiment configs were refrozen.')
    md.append('')
    md.append('## Data summary')
    md.append('')
    md.append('- 244 base synthetic questions = 122 lookup + 122 calculate; 244 distinct parent charts/images.')
    md.append('- 976 four-style question variants = 244 x 4; keyword-present/absent each 488; no-keyword variants contain zero `series`/`column` tokens and differ from keyword-present only by exact deletion of one ` series`.')
    md.append('- E12_PAIRED: 3,448 rows = 1,952 synthetic (244 bases x 4 styles x 2 canonical modes) + 1,496 unchanged E10-A natural auxiliary rows.')
    md.append('- CONTROL_UNPAIRED v2: 3,448 rows = same 1,952 synthetic + same 1,496 natural rows; each base gets **4 Direct rows + 4 Structured rows + 4 keyword-present + 4 keyword-absent rows (8 total)**, with two styles Direct-only (duplicated x2) and the complementary two styles Structured-only (duplicated x2); zero cells have both modes.')
    md.append('- Exact budget both arms: 3,448 rows/epoch, 2 epochs, batch 2, accum 8 => 1,724 microbatches/epoch, 216 optimizer steps/epoch, **432 total optimizer steps**, tail 4 microbatches at steps 216/432 — identical to E10-A/E11.')
    md.append('- Four natural auxiliary rows were dropped deterministically only to hit 3,448 exactly; they are listed in `arms_and_budget.json` and otherwise untouched.')
    md.append('')
    md.append('## Base-level supervision balance (corrected control)')
    md.append('')
    md.append('| Per-base / global balance | E12_PAIRED | CONTROL_UNPAIRED v2 |')
    md.append('|---|---:|---:|')
    md.append('| Bases total | 244 | 244 |')
    md.append('| Direct rows per base | 4 (all 244 bases) | 4 (all 244 bases) |')
    md.append('| Structured rows per base | 4 (all 244 bases) | 4 (all 244 bases) |')
    md.append('| Keyword-present rows per base | 4 (all 244 bases) | 4 (all 244 bases) |')
    md.append('| Keyword-absent rows per base | 4 (all 244 bases) | 4 (all 244 bases) |')
    md.append('| Total rows per base | 8 | 8 |')
    md.append('| Bases with Direct=0 | 0 | 0 |')
    md.append('| Bases with Structured=0 | 0 | 0 |')
    md.append('| Bases with matching 4/4 | 244 | 244 |')
    md.append('| Synthetic Direct rows total | 976 | 976 |')
    md.append('| Synthetic Structured rows total | 976 | 976 |')
    md.append('| Per-style Direct rows each | 244 | 244 |')
    md.append('| Per-style Structured rows each | 244 | 244 |')
    md.append('| Per-task Direct rows (lookup/calculate) | 488 / 488 | 488 / 488 |')
    md.append('| Per-task Structured rows (lookup/calculate) | 488 / 488 | 488 / 488 |')
    md.append('')
    md.append(f"- Six-pair scheme counts (choose 2 of 4 styles as Direct-only, duplicated x2): `{dict(sorted(scheme_counts.items()))}`; each scheme 40–41 bases; balanced within task (20–21 each) and within operation (floor/ceil of n/6).")
    md.append('- Global style×mode, task×style×mode, operation×mode, and keyword×mode marginal counts are identical between arms. Per-operation style-level Direct rows can differ by at most 1 row for odd groups (difference 37, average 31) because the balanced assignment uses 2 copies per assigned base; per-operation Direct/Structured totals remain exact.')
    md.append('')
    md.append('## Assistant target and supervised-token equality')
    md.append('')
    md.append(f"- Assistant target multiset: **identical per base for all 244 bases and globally** (`paired == control`). Each base has exactly 4 Direct targets and 4 Structured targets in both arms; held-out/natural target rows are shared unchanged.")
    md.append(f"- Supervised assistant-target token totals (local Qwen3-VL-2B tokenizer, target only, add_special_tokens=false): **E12_PAIRED {p_total_tok:,}**, **CONTROL_UNPAIRED {c_total_tok:,}**; exact equality across full dataset and for all 244 synthetic bases.")
    md.append('')
    md.append('## Selected base distribution')
    md.append('')
    md.append('| Axis | Counts |')
    md.append('|---|---|')
    for label, c in [
        ('Task', Counter(b['task_type'] for b in bases)),
        ('Operation', Counter(b['operation'] or 'lookup' for b in bases)),
        ('Chart type', Counter(b['chart_type'] for b in bases)),
        ('Template family', Counter(b['template_family'] for b in bases)),
        ('Unit', Counter(b['unit'] or '(empty)' for b in bases)),
    ]:
        md.append(f"| {label} | {dict(sorted(c.items()))} |")
    md.append('')
    md.append('## Instructions, targets, leakage and invariants')
    md.append('')
    md.append(f"- Canonical direct: `{CANON_D}` -> target strictly `<answer>GOLD</answer>` (no other tags/text; gold exact).")
    md.append(f"- Canonical structured: `{CANON_S}` -> target byte-identical to E10-A structured target `<evidence>...</evidence><expression>...</expression><answer>...</answer>` (no Plan; empty lookup expression allowed as in E10-A).")
    md.append('- Held-out unseen catalog: 4 direct + 4 structured instruction paraphrases; unique, disjoint from canonical/legacy/training prompts, absent from every E12 training prompt.')
    md.append('- Legacy natural auxiliary prompt `Answer the question using the chart.` and 1,496 retained natural rows are unchanged and shared identically between arms.')
    md.append(f"- Selected base parents overlap with keyword 2x2 probes: {len(selected_parents & kw_parents)}; keyword minimal probes: {len(selected_parents & kwm_parents)}; all E12 training parents overlap with E11 eval gold parents: {len((selected_parents | nat_parents) & eval_parents)}.")
    md.append('- Evidence labels preserved in all four styles; numeric-token multiset preserved versus original E10-A question; all images exist; selected parents exclude standalone `series` label parents.')
    md.append(f"- Naturalized vs synthetic token Jaccard across 244 bases: mean {sum(jac)/len(jac):.4f}, range [{min(jac):.4f}, {max(jac):.4f}]; no natural question equals its synthetic counterpart.")
    md.append('')
    md.append('## Examples')
    md.append('')
    for e in ex:
        md.append(f"### `{e['base_id']}` {e['task_type']} ({e['operation'] or 'lookup'})")
        md.append('')
        md.append(f"- E10 original: `{e['original_question']}`")
        md.append(f"- synthetic keyword: `{e['questions']['synth_kw']}`")
        md.append(f"- synthetic no-keyword: `{e['questions']['synth_nokw']}`")
        md.append(f"- natural keyword: `{e['questions']['natural_kw']}`")
        md.append(f"- natural no-keyword: `{e['questions']['natural_nokw']}`")
        md.append(f"- gold answer: `{e['gold_answer']}`")
        md.append('')
    md.append('## Design notes and limits')
    md.append('')
    md.append('- E12 tests instruction-conditioned output behavior; it does **not** claim generated process equals internal reasoning or that internal reasoning is absent. Report mode-compliance/output behavior only.')
    md.append('- Budget preservation reduces unique synthetic parent coverage to 244 (from 974 in E10-A/E11) while fully crossing 244 bases x 4 styles x 2 modes and trimming 4 natural aux rows; generalization limitations must be reported.')
    md.append('- Corrected equal-budget control changes mode pairing only; same per-base 4 Direct/4 Structured supervision, same global/task/style/operation/keyword marginals (with odd-operation style-row tolerance <=1), same assistant target multiset and supervised target tokens, same natural rows and same position schedule. Primary comparison: E12_PAIRED vs CONTROL_UNPAIRED_v2; historical E10-A/E11 remain secondary equal-step baselines.')
    md.append('- No formal E12 training has been authorized or started. Smoke training (5 steps per arm) is the only authorized GPU step; no weight upload.')
    (REP / 'e12_data_audit.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'all_pass': validation['all_pass'], 'checks': len(checks), 'failed': failed}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
