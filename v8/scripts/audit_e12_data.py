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

    # deterministic unpaired assignment
    assign_ref = {}
    for style in ('synth_kw', 'synth_nokw', 'natural_kw', 'natural_nokw'):
        bids = sorted({r['base_id'] for r in p_idx if r['task_type'] != 'natural' and r['style'] == style})
        ordered = sorted(bids, key=lambda bid: (stable_hash('e12-unpaired-assignment', style, bid), bid))
        for j, bid in enumerate(ordered):
            assign_ref[(bid, style)] = 'direct' if j < 122 else 'structured'
    rec('control_mode_assignment_reproducible',
        all(assign_ref[(r['base_id'], r['style'])] == r['mode'] for r in c_idx if r['task_type'] != 'natural'))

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
        'schema': 'e12_data_audit_v1',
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
    add('control_style_mode', Counter(f"{r['style']}|{r['mode']}" for r in c_idx if r['task_type'] != 'natural'))
    add('paired_task_style', Counter(f"{r['task_type']}|{r['style']}" for r in p_idx if r['task_type'] != 'natural'))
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

    # markdown
    md = []
    md.append('# E12 design/data-preparation audit')
    md.append('')
    md.append('**Status:** `E12_DESIGN_DATA_PREP_ONLY_NOT_AUTHORIZED_FOR_TRAINING`; no E12 model/run/weights exist.')
    md.append('')
    md.append(f"- Validation: **{'ALL PASS' if validation['all_pass'] else 'FAILED' }** ({len(checks)-len(failed)}/{len(checks)} checks). Failed: {failed}")
    md.append('- Files are frozen in `v8/data/e12/manifest_freeze.json` and `checksums.sha256`.')
    md.append('')
    md.append('## Data summary')
    md.append('')
    md.append(f"- 244 base synthetic questions = 122 lookup + 122 calculate; 244 distinct parent charts/images.")
    md.append(f"- 976 four-style question variants = 244 x 4; keyword-present/absent each 488; no-keyword variants contain zero `series`/`column` tokens and differ from keyword-present only by exact deletion of one ` series`.")
    md.append(f"- E12_PAIRED: 3,448 rows = 1,952 synthetic (244 bases x 4 styles x 2 canonical modes) + 1,496 unchanged E10-A natural auxiliary rows.")
    md.append(f"- CONTROL_UNPAIRED: 3,448 rows = same 1,952 synthetic rows/mode marginals + same 1,496 natural rows; 488 cells direct-only repeated twice + 488 cells structured-only repeated twice; zero cells with both modes.")
    md.append(f"- Exact budget both arms: 3,448 rows/epoch, 2 epochs, batch 2, accum 8 => 1,724 microbatches/epoch, 216 optimizer steps/epoch, **432 total optimizer steps**, tail 4 microbatches at steps 216/432 — exactly E10-A/E11.")
    md.append('- Four natural auxiliary rows were dropped deterministically (`naturally_dropped_auxiliary_rows`) to make 1,952 + 1,496 = 3,448 exact; they are not replaced/modified.')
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
    md.append('## Mode / style balance')
    md.append('')
    md.append('| Arm | Synthetic direct | Synthetic structured | Direct cells | Structured cells | Both-mode cells | Natural aux | Total |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    md.append('| E12_PAIRED | 976 | 976 | 976 | 976 | 976 | 1,496 | 3,448 |')
    md.append('| CONTROL_UNPAIRED | 976 | 976 | 488 | 488 | 0 | 1,496 | 3,448 |')
    md.append('')
    md.append('## Instructions and targets')
    md.append('')
    md.append(f"- Canonical direct: `{CANON_D}` -> target strictly `<answer>GOLD</answer>` (checked: no other tags/text; gold exact).")
    md.append(f"- Canonical structured: `{CANON_S}` -> target byte-identical to E10-A structured target `<evidence>...</evidence><expression>...</expression><answer>...</answer>` (no Plan; empty lookup expression allowed as in E10-A).")
    md.append('- Held-out unseen catalog: 4 direct + 4 structured instruction paraphrases; all 8 are unique and disjoint from all training/canonical/legacy prompt strings; absent from every E12 training prompt.')
    md.append('- Legacy natural auxiliary prompt `Answer the question using the chart.` and answer-only E10-A messages are unchanged for the 1,496 retained natural rows; these are not part of the controlled new-instruction mode treatment.')
    md.append('')
    md.append('## Leakage and invariants')
    md.append('')
    md.append(f"- Selected base parents overlap with keyword 2x2 (75 parents): {len(selected_parents & kw_parents)}; with keyword minimal (75): {len(selected_parents & kwm_parents)}.")
    md.append(f"- All E12 synthetic + natural training parent charts overlap with E11 eval gold parents ({len(eval_parents)}): {len((selected_parents | nat_parents) & eval_parents)}.")
    md.append('- Evidence labels preserved in all four styles; numeric-token multiset preserved versus original E10-A question; images exist; selected parents exclude standalone `series` label parents.')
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
    md.append('- E12 tests paired instruction supervision / output-mode control. It does **not** imply a claim that internal reasoning is absent or that generation equals internal reasoning; report mode-compliance/output behavior only.')
    md.append('- Budget preservation reduces unique synthetic parent coverage to 244 (from 974 in E10-A/E11) while keeping the exact row count/optimizer-step budget by fully crossing 244 bases x 4 styles x 2 modes and trimming 4 natural aux rows; generalization limitations must be reported.')
    md.append('- Counterfactual equal-budget unpaired control changes mode pairing only: same row count, same per-style/per-mode marginal counts, same base/style/question/target sets, same natural rows and same position schedule; only which rows share a cell and mode-within-cell differ.')
    md.append('- No E12 training, inference, model, optimizer, or weight artifact has been started or uploaded.')
    (REP / 'e12_data_audit.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'all_pass': validation['all_pass'], 'checks': len(checks), 'failed': failed}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
