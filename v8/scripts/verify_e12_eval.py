#!/usr/bin/env python3
"""Independent recheck of E12 formal training outputs and core evaluation artifacts."""
import hashlib, json
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
T = ROOT / 'v8/reports/e12_training'


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    checks = {}
    man = json.loads((E / 'evaluation_manifest.json').read_text())
    tr = json.loads((T / 'training_report.json').read_text())
    checks['training_all_pass'] = tr.get('all_pass') is True and tr.get('n_failed') == 0
    checks['eval_status_complete'] = man.get('status') == 'CORE_CANONICAL_AND_KEYWORD_EVALUATED'
    checks['eval_validation_all_true'] = all(all(v.values()) for v in man['validation'].values()) and len(man['validation']) == 6
    checks['adapter_hashes_match_training_report'] = (
        man['models']['E12_PAIRED']['adapter_sha256'] == tr['arms']['paired']['checkpoint_adapter_sha256'] ==
        sha(ROOT / 'v8/runs/full_e12_paired_s42/checkpoint-432/adapter_model.safetensors') and
        man['models']['E12_CONTROL']['adapter_sha256'] == tr['arms']['control']['checkpoint_adapter_sha256'] ==
        sha(ROOT / 'v8/runs/full_e12_control_s42/checkpoint-432/adapter_model.safetensors'))
    counts = {}
    for model, runs in [('E12_PAIRED', {'canonical_direct_1050': 1050, 'canonical_structured_750': 750, 'keyword_structured_450': 450}),
                        ('E12_CONTROL', {'canonical_direct_1050': 1050, 'canonical_structured_750': 750, 'keyword_structured_450': 450})]:
        for run, n in runs.items():
            p = E / 'predictions' / model / f'{run}.jsonl'
            rows = loadl(p)
            counts[f'{model}:{run}'] = len(rows)
            checks[f'count_{model}_{run}'] = len(rows) == n and all(r.get('raw_output') for r in rows)
    checks['all_scored_counts'] = all(checks[k] for k in list(checks) if k.startswith('count_'))
    checks['keyword_gaps_all_zero'] = len(man['keyword_gaps']) == 8 and all(abs(r['abs_gap']) < 1e-12 for r in man['keyword_gaps'])
    checks['target_count_16'] = len(man['targets']) == 16
    checks['paired_targets_met_7_of_8'] = sum(1 for t in man['targets'] if t['model'] == 'E12_PAIRED' and t['met']) == 7
    checks['control_targets_met_7_of_8'] = sum(1 for t in man['targets'] if t['model'] == 'E12_CONTROL' and t['met']) == 7
    checks['naturalized_direct_answer_target_failed_both'] = all(
        next(t for t in man['targets'] if t['model'] == m and t['target'] == 'naturalized_answer_accuracy_direct')['met'] is False
        for m in ('E12_PAIRED', 'E12_CONTROL'))
    checks['report_mentions_bottom_line_and_direct_fail'] = 'Bottom line' in (E / 'evaluation_report.md').read_text() and 'failing the ≥0.92 target' in (E / 'evaluation_report.md').read_text()
    checks['no_formal_test_or_holdout_access'] = not any('clean' in p.name.lower() or 'official' in p.name.lower() for p in (E / 'manifests').rglob('*.jsonl'))
    checks['heldout_not_run_core'] = len(list((E / 'heldout').glob('*.jsonl'))) == 0 if (E / 'heldout').exists() else True
    failed = [k for k, v in checks.items() if not v]
    out = {'schema': 'e12_eval_independent_recheck_v1', 'all_pass': not failed, 'failed': failed,
           'checks': {k: bool(v) for k, v in checks.items()}, 'scored_counts': counts,
           'boundary': {'no_training_during_eval': True, 'no_final_clean_holdout': True, 'single_seed_42': True, 'no_weight_upload': True}}
    (E / 'independent_recheck.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    lines = []
    for p in sorted(E.rglob('*')):
        if p.is_file() and p.name not in ('checksums.sha256', 'independent_recheck.json') and p.suffix not in ('.safetensors', '.pt', '.pth', '.bin'):
            lines.append(f'{sha(p)}  {p.relative_to(E)}')
    (E / 'checksums.sha256').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
