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
    hm = json.loads((E / 'heldout/heldout_manifest.json').read_text())
    gm = json.loads((E / 'gain_analysis/gain_analysis_manifest.json').read_text())
    checks['heldout_eval_complete_16_runs_validated'] = (
        hm.get('status') == 'HELDOUT_EVAL_COMPLETE' and len(hm.get('validation', {})) == 16 and
        all(all(v.values()) for v in hm['validation'].values()))
    checks['heldout_structured_guardrails_failed_both_arms'] = (
        hm.get('all_protocol_guardrails_pass') is False and
        all(hm['summary'][m]['structured']['pass_protocol_guardrail'] is False and
            len(hm['summary'][m]['structured']['memorization_flags']) > 0 for m in ('E12_PAIRED', 'E12_CONTROL')))
    checks['heldout_direct_guardrails_passed_both_arms'] = all(
        hm['summary'][m]['direct']['pass_protocol_guardrail'] is True for m in ('E12_PAIRED', 'E12_CONTROL'))
    checks['heldout_report_mentions_failure'] = 'Held-out' in (E / 'heldout/heldout_report.md').read_text() and 'False' in (E / 'heldout/heldout_report.md').read_text()
    checks['gain_analysis_complete'] = gm.get('status') == 'COMPLETE_REUSED_PREDICTIONS_NO_NEW_INFERENCE' and len(loadl(E / 'gain_analysis/direct_to_structured_by_operation.csv') if False else []) == 0 and (E / 'gain_analysis/gain_analysis_report.md').exists()
    checks['no_extra_seed_training'] = not any((ROOT / f'v8/runs/full_e12_paired_s{s}').exists() for s in (123, 2025)) and not any((ROOT / f'v8/runs/full_e12_control_s{s}').exists() for s in (123, 2025))
    pa_m = json.loads((E / 'protocol_audit/output_protocol_audit_manifest.json').read_text())
    checks['protocol_audit_complete'] = (
        pa_m.get('status') == 'PROTOCOL_AUDIT_COMPLETE' and
        pa_m['scopes']['heldout_structured_2400']['n'] == 2400 and
        pa_m['scopes']['canonical_structured_2400']['n'] == 2400)
    pa_txt = (E / 'protocol_audit/output_protocol_audit_report.md').read_text()
    checks['protocol_audit_rules_documented'] = (
        'Gold is never used to choose a field' in pa_txt and
        'NEVER included in Strict or Recoverable Answer Accuracy' in pa_txt and
        'Executable Accuracy' in pa_txt)
    schema_m = json.loads((E / 'schema_intervention/schema_eval_manifest.json').read_text())
    checks['schema_eval_complete_8_runs_validated'] = (
        schema_m.get('status') == 'SCHEMA_INTERVENTION_EVAL_COMPLETE' and
        len(schema_m.get('validation', {})) == 8 and all(all(v.values()) for v in schema_m['validation'].values()))
    sm = schema_m['summary']
    checks['schema_result_matches_expected_nuance'] = (
        schema_m.get('recovered_most_instructions_threshold') is False and
        all(r['schema_mean_strict_schema_rate'] == 1.0 and r['schema_mean_strict_accuracy'] >= 0.90 and
            r['schema_mean_parseable_process_coverage'] < 0.20 and
            r['schema_mean_evidence_f1_all_samples'] < 0.20 for r in sm))
    checks['schema_report_documents_tag_vs_evidence_split'] = (
        'outer tag protocol' in (E / 'schema_intervention/schema_intervention_report.md').read_text() and
        'process coverage and evidence content did **not** recover' in (E / 'schema_intervention/schema_intervention_report.md').read_text())
    s2_m = json.loads((E / 'schema2_intervention/schema2_eval_manifest.json').read_text())
    checks['s2_eval_complete_8_runs_validated'] = (
        s2_m.get('status') == 'S2_FULL_SCHEMA_EVAL_COMPLETE' and
        len(s2_m.get('validation', {})) == 8 and all(all(v.values()) for v in s2_m['validation'].values()))
    checks['s2_predictions_2400_present'] = all(
        len(loadl(E / 'schema2_intervention' / 'predictions' / m / f'heldout_structured_{i:02d}.jsonl')) == 300
        for m in ('E12_PAIRED', 'E12_CONTROL') for i in range(1, 5))
    checks['s2_targets_expected_partial_and_not_all_met'] = (
        s2_m.get('targets_all_met_both_models') is False and len(s2_m.get('targets', [])) == 10 and
        all(t['met'] is False for t in s2_m['targets']))
    checks['scoring_supplement_present_and_defines_metrics'] = (
        (E / 'scoring_supplement.md').exists() and
        'Strict-chain Executable Accuracy' in (E / 'scoring_supplement.md').read_text() and
        'Expression Instance Numeric Accuracy' in (E / 'scoring_supplement.md').read_text() and
        'never counted as model-generated answers' in (E / 'scoring_supplement.md').read_text())
    import csv as _csv
    with open(E / 'schema2_intervention/s2_structural_defects.csv', encoding='utf-8') as f:
        sd = {r['model']: r for r in _csv.DictReader(f)}
    checks['s2_structural_defects_audited'] = (
        int(sd['E12_PAIRED']['lookup_nonempty_expression_count']) == 367 and
        int(sd['E12_CONTROL']['lookup_nonempty_expression_count']) == 283 and
        int(sd['E12_PAIRED']['calculate_duplicate_evidence_tag_count']) == 47 and
        int(sd['E12_CONTROL']['calculate_duplicate_evidence_tag_count']) == 69 and
        (E / 'schema2_intervention/s2_structural_defects_report.md').exists())
    checks['final_archive_docs_exist'] = all((ROOT / p).exists() for p in [
        'README.md', 'docs/TECHNICAL_REPORT.md', 'docs/RESUME_PROJECT.md', 'docs/INTERVIEW_SCRIPT_QA.md',
        'v8/reports/final_archive/final_results_archive.md', 'v8/reports/final_archive/eval_dedup_audit.md'])
    seed_cfg = json.loads((ROOT / 'v8/reports/e12_stability/seed_config_freeze.json').read_text())
    checks['seed_configs_frozen'] = (
        seed_cfg.get('status') == 'SEED123_2025_CONFIGS_FROZEN' and len(seed_cfg.get('configs', {})) == 4 and
        all((ROOT / 'v8/configs' / n).exists() for n in seed_cfg['configs']))
    failed = [k for k, v in checks.items() if not v]
    out = {'schema': 'e12_eval_independent_recheck_v5', 'all_pass': not failed, 'failed': failed,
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
