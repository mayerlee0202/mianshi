#!/usr/bin/env python3
"""Independent verification of frozen E12 design/data-prep artifacts (no training/inference)."""
import hashlib, json, math, sys
from pathlib import Path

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
    checks['no_v8_runs_artifacts'] = not (ROOT / 'v8/runs').exists()
    val = json.loads((AUD / 'validation_e12_data.json').read_text())
    checks['audit_all_pass'] = val.get('all_pass') is True and not val.get('failed')
    checks['audit_check_count_41'] = len(val.get('checks', {})) == 41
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
    out = {'schema': 'e12_data_prep_independent_verify_v1', 'all_pass': not failed,
           'checks': {k: bool(v) for k, v in checks.items()}, 'failed': failed}
    (AUD / 'independent_verify_e12_data_prep.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    print(json.dumps(out, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
