#!/usr/bin/env python3
"""Independent verification of frozen E12 design/data-prep artifacts (no training/inference)."""
import hashlib, json, math, sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path('/mnt/hdd/lhy/mianshi')
D = ROOT / 'v8/data/e12'
REP = ROOT / 'v8/reports/e12_design'
AUD = ROOT / 'v8/reports/e12_data_audit'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def loadl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def main():
    checks = {}
    freeze = json.loads((D / 'manifest_freeze.json').read_text())
    checks['freeze_all_hashes'] = all(sha(D / n) == h for n, h in freeze['files'].items())
    checks['checksums_all_hashes'] = all(sha(D / line.split('  ', 1)[1]) == line.split('  ', 1)[0]
                                          for line in (D / 'checksums.sha256').read_text().splitlines() if line.strip())
    p_rows = loadl(D / 'e12_train_3448.jsonl'); p_idx = loadl(D / 'e12_train_index_3448.jsonl')
    c_rows = loadl(D / 'control_unpaired_train_3448.jsonl'); c_idx = loadl(D / 'control_unpaired_index_3448.jsonl')
    checks['train_file_counts_aligned'] = len(p_rows) == len(p_idx) == len(c_rows) == len(c_idx) == 3448
    checks['rows_imply_exact_budget'] = (
        len(p_rows) == 3448 and 3448 // 2 == 1724 and math.ceil(1724 / 8) == 216 and 216 * 2 == 432 and
        1724 - 215 * 8 == 4)
    cells_p = {}
    cells_c = {}
    for pi, ci in zip(p_idx, c_idx):
        if pi['task_type'] != 'natural':
            cells_p.setdefault((pi['base_id'], pi['style']), set()).add(pi['mode'])
            cells_c.setdefault((ci['base_id'], ci['style']), set()).add(ci['mode'])
    checks['paired_cells_both_modes'] = len(cells_p) == 976 and all(v == {'direct', 'structured'} for v in cells_p.values())
    checks['control_cells_single_mode'] = len(cells_c) == 976 and all(len(v) == 1 for v in cells_c.values())
    checks['paired_control_same_positions'] = [x['position_key'] for x in p_idx] == [x['position_key'] for x in c_idx]
    checks['direct_targets_answer_only'] = all(
        r['messages'][1]['content'].startswith('<answer>') and r['messages'][1]['content'].endswith('</answer>') and
        not any(t in r['messages'][1]['content'] for t in ('<evidence>', '<expression>', '<plan>'))
        for r, x in zip(p_rows, p_idx) if x['task_type'] != 'natural' and x['mode'] == 'direct')
    checks['structured_targets_no_plan'] = all(
        all(f'<{t}>' in r['messages'][1]['content'] for t in ('evidence', 'expression', 'answer')) and '<plan>' not in r['messages'][1]['content']
        for r, x in zip(p_rows, p_idx) if x['task_type'] != 'natural' and x['mode'] == 'structured')
    held = json.loads((D / 'instructions.json').read_text())['heldout_unseen']
    all_held = [x['instruction'] for x in held['direct']] + [x['instruction'] for x in held['structured']]
    checks['heldout_4_direct_4_structured_unique'] = len(held['direct']) == len(held['structured']) == 4 and len(all_held) == len(set(all_held)) == 8
    train_prompts = '\n'.join(r['messages'][0]['content'] for r in p_rows + c_rows)
    checks['heldout_not_in_training_prompts'] = all(x not in train_prompts for x in all_held)
    # independent base-level balance / target / token equality checks
    control_assignment = json.loads((D / 'control_pair_assignment.json').read_text())
    assigns = control_assignment['assignment']
    def bstats(rows):
        d = defaultdict(Counter)
        for r in rows:
            if r['task_type'] == 'natural':
                continue
            x = d[r['base_id']]
            x['total'] += 1; x[r['mode']] += 1; x['kwT' if r['keyword_present'] else 'kwF'] += 1
        return d
    bp = bstats(p_idx); bc = bstats(c_idx)
    checks['per_base_all_244_4_direct_4_structured_both_arms'] = (
        len(bp) == len(bc) == 244 and
        all(x['direct'] == 4 and x['structured'] == 4 and x['kwT'] == 4 and x['kwF'] == 4 and x['total'] == 8 for x in bp.values()) and
        all(x['direct'] == 4 and x['structured'] == 4 and x['kwT'] == 4 and x['kwF'] == 4 and x['total'] == 8 for x in bc.values()))
    pair_counts = Counter(v['pair_scheme'] for v in assigns.values())
    checks['control_six_pair_schemes_40_or_41'] = (
        len(pair_counts) == 6 and min(pair_counts.values()) == 40 and max(pair_counts.values()) == 41)
    checks['control_assignment_matches_index_modes'] = all(
        (r['mode'] == ('direct' if r['style'] in assigns[r['base_id']]['direct_styles'] else 'structured'))
        for r in c_idx if r['task_type'] != 'natural') and len(assigns) == 244
    style_task_p = Counter((r['task_type'], r['style'], r['mode']) for r in p_idx if r['task_type'] != 'natural')
    style_task_c = Counter((r['task_type'], r['style'], r['mode']) for r in c_idx if r['task_type'] != 'natural')
    checks['task_style_mode_marginals_equal'] = style_task_p == style_task_c
    def tmap(rows, index_rows):
        g = Counter(); b = defaultdict(Counter); total = 0
        for row, ix in zip(rows, index_rows):
            t = row['messages'][1]['content']; g[t] += 1
            if ix['task_type'] != 'natural':
                b[ix['base_id']][t] += 1
        return g, b
    pg, pb = tmap(p_rows, p_idx); cg, cb = tmap(c_rows, c_idx)
    checks['assistant_target_multiset_equal_global_and_per_base'] = (
        pg == cg and len(pb) == len(cb) == 244 and all(pb[k] == cb[k] for k in pb))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'qwen/Qwen3-VL-2B-Instruct'), trust_remote_code=True)
    cache = {}
    def tlen(t):
        if t not in cache:
            cache[t] = len(tok(t, add_special_tokens=False)['input_ids'])
        return cache[t]
    def tokensum(rows):
        return sum(tlen(r['messages'][1]['content']) for r in rows)
    pt = tokensum(p_rows); ct = tokensum(c_rows)
    checks['supervised_target_token_totals_equal'] = (pt == ct)
    checks['e12_paired_unchanged_v1_hashes'] = (
        sha(D / 'e12_train_3448.jsonl') == 'fdc5c257a8f83e1a7c5c5d45131e50276db1ad636a0ca5e1b9c7b078d4e57385' and
        sha(D / 'e12_train_index_3448.jsonl') == 'edf7ecab625d60cdb1992a679526ee7f7e8f0bd895c9cc8303786f633354c145')
    checks['no_formal_training_or_tracked_weights'] = (
        not any((ROOT / f'v8/runs/full_e12_{a}_s42').exists() for a in ('paired', 'control')) and
        not any(p for p in (ROOT / 'v8').rglob('*') if p.is_file() and p.suffix in {'.safetensors', '.pt', '.pth', '.bin'} and p.relative_to(ROOT / 'v8').parts[0] != 'runs'))
    val = json.loads((AUD / 'validation_e12_data.json').read_text())
    checks['audit_all_pass'] = val.get('all_pass') is True and not val.get('failed')
    checks['audit_check_count_57'] = len(val.get('checks', {})) == 57 and val.get('schema') == 'e12_data_audit_v2'
    checks['design_doc_exists'] = (REP / 'E12_design.md').exists() and (REP / 'E12_design.md').stat().st_size > 1000
    targets = json.loads((REP / 'evaluation_targets.json').read_text())
    tids = {t['id'] for t in targets.get('targets', [])}
    checks['target_terms_present'] = {
        'structured_process_coverage', 'direct_answer_only_compliance',
        'keyword_intervention_coverage_gap_synthetic', 'keyword_intervention_coverage_gap_natural',
        'naturalized_evidence_f1', 'naturalized_answer_accuracy_structured',
        'naturalized_answer_accuracy_direct', 'dev300_direct_answer_accuracy'} <= tids
    checks['target_status_no_training'] = targets.get('status') == 'DESIGN_ONLY_NOT_EVALUATED_NOT_TRAINED'
    failed = [k for k, v in checks.items() if not v]
    out = {'schema': 'e12_data_prep_independent_verify_v2', 'all_pass': not failed,
           'token_totals': {'paired': pt, 'control': ct},
           'checks': {k: bool(v) for k, v in checks.items()}, 'failed': failed}
    (AUD / 'independent_verify_e12_data_prep.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    print(json.dumps(out, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
