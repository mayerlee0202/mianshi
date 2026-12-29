#!/usr/bin/env python3
"""Evaluate Phase S2 complete field-schema intervention against S0/S1 and canonical reference."""
import csv, hashlib, json, sys
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
OUT = E / 'schema2_intervention'
RUNS = ROOT / 'v8/runs/e12_eval'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v8/scripts'))
import metric_v2 as mv
from evaluate_e12_schema import metrics, direct_compliance

MODELS = {'E12_PAIRED': {'short': 'paired', 'name': 'E12-PAIRED', 'adapter': 'v8/runs/full_e12_paired_s42/checkpoint-432'},
          'E12_CONTROL': {'short': 'control', 'name': 'E12-CONTROL', 'adapter': 'v8/runs/full_e12_control_s42/checkpoint-432'}}
INSTS = ['heldout_structured_01', 'heldout_structured_02', 'heldout_structured_03', 'heldout_structured_04']
TARGETS = [
    ('outer_tag_compliance', 'strict_schema_rate', 0.98),
    ('valid_process_coverage', 'parseable_process_coverage', 0.90),
    ('evidence_f1', 'evidence_f1_all_samples', 0.70),
    ('semantic_process_correctness', 'semantic_process_fidelity', 0.60),
    ('final_answer_accuracy', 'answer_accuracy', 0.90),
]


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8'); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(rows)


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf = json.loads((OUT / 'manifest_freeze.json').read_text())
    validation = {}; s2_items = {m: {} for m in MODELS}
    for model, cfg in MODELS.items():
        for iid in INSTS:
            info = mf['files'][f'full_schema_{iid}']
            run_name = f"{cfg['short']}_full_schema_{iid}"
            run_dir = RUNS / run_name
            pred_path = run_dir / 'predictions.jsonl'; rc_path = run_dir / 'run_config.json'
            if not pred_path.exists() or not rc_path.exists():
                raise FileNotFoundError((run_name, pred_path.exists(), rc_path.exists()))
            manifest_rows = loadl(ROOT / info['path']); preds = loadl(pred_path); rc = json.loads(rc_path.read_text())
            adapter_sha = sha(ROOT / cfg['adapter'] / 'adapter_model.safetensors')
            checks = {
                'n': len(preds) == info['n'],
                'ids': {p['id'] for p in preds} == {m['id'] for m in manifest_rows},
                'adapter_sha': rc.get('adapter_sha256') == adapter_sha,
                'manifest_sha': rc.get('manifest_sha256') == info['sha256'],
                'sampling': rc.get('do_sample') is False and rc.get('max_new_tokens') == 512 and rc.get('attn_implementation') == 'sdpa' and rc.get('record_prompt') is True,
                'no_error': all(p.get('error') in (None, '') and str(p.get('raw_output') or '').strip() for p in preds),
            }
            if not all(checks.values()):
                raise AssertionError((run_name, {k: v for k, v in checks.items() if not v}))
            validation[run_name] = checks
            pred_by = {p['id']: p for p in preds}; items = []
            for m in manifest_rows:
                p = pred_by[m['id']]
                if p.get('question') != m['question'] or p.get('image') != m['image'] or str(p.get('gold')) != str(m['answer']):
                    raise AssertionError((run_name, m['id']))
                rec = {'id': m['eval_id'], 'question': m['question'], 'answer': m['answer'], 'evidence': m.get('gold_evidence'),
                       'expression': m.get('gold_expression'), '_task_label': None if m.get('task_type') == 'natural' else m.get('task_type')}
                sc = mv.score_raw_v2(rec, p['raw_output'], 'D2_training_prompt')
                src = 'keyword_minimal_150' if m['eval_id'].startswith('kwm:') else ('dev300' if m['eval_id'].startswith('dev300:') else 'stage3_paraphrase')
                item = {'model': model, 'model_name': cfg['name'], 'instruction_id': iid, 'full_schema_instruction_id': f'full_schema_{iid}',
                        'instruction': m.get('original_instruction', m.get('instruction')), 'schema_suffix': m.get('schema_suffix'),
                        'id': m['id'], 'eval_id': m['eval_id'], 'sentinel_source': src, 'dataset_group': m.get('dataset_group'),
                        'base_id': m.get('base_id'), 'pair_id': m.get('pair_id'), 'parent_chart_id': m.get('parent_chart_id'),
                        'question': m['question'], 'image': m['image'], 'gold_answer': m['answer'],
                        'gold_evidence': m.get('gold_evidence'), 'gold_expression': m.get('gold_expression'),
                        'task_type': m.get('task_type'), 'operation': m.get('operation'), 'chart_type': m.get('chart_type'),
                        'raw_output': p['raw_output'], 'output_tokens': p.get('output_tokens'), 'latency_ms': p.get('latency_ms'),
                        'direct_compliance': direct_compliance(p['raw_output']), **sc}
                items.append(item)
            write_jsonl(OUT / 'predictions' / model / f'{iid}.jsonl', items)
            s2_items[model][iid] = items
    # baselines S0, S1 and canonical
    s0 = {(m, i): loadl(E / 'heldout' / 'predictions' / m / f'{i}.jsonl') for m in MODELS for i in INSTS}
    s1 = {(m, i): loadl(E / 'schema_intervention' / 'predictions' / m / f'{i}.jsonl') for m in MODELS for i in INSTS}
    canon = {}
    for m in MODELS:
        core_s = {r['eval_id']: r for r in loadl(E / 'predictions' / m / 'canonical_structured_750.jsonl')}
        core_kw = {r['eval_id']: r for r in loadl(E / 'predictions' / m / 'keyword_structured_450.jsonl')}
        cmap = {**core_s, **core_kw}
        ids = sorted({r['eval_id'] for r in s0[(m, INSTS[0])]})
        canon[m] = [cmap[i] for i in ids]
    comp_rows = []; summary_rows = []; target_rows = []
    for model, cfg in MODELS.items():
        for iid in INSTS:
            vals = {'S0': metrics(s0[(model, iid)]), 'S1': metrics(s1[(model, iid)]), 'S2': metrics(s2_items[model][iid]), 'canonical': metrics(canon[model])}
            row = {'model': model, 'model_name': cfg['name'], 'instruction_id': iid, 'n': len(s2_items[model][iid])}
            for k in ['parseable_process_coverage', 'strict_schema_rate', 'strict_accuracy', 'recoverable_answer_accuracy',
                      'executable_accuracy_calculate', 'strict_chain_executable_accuracy_calculate',
                      'expression_instance_numeric_accuracy_calculate', 'evidence_f1_all_samples', 'semantic_process_fidelity',
                      'answer_accuracy', 'calculation_answer_accuracy']:
                for stage in ('S0', 'S1', 'S2', 'canonical'):
                    row[f'{stage}_{k}'] = vals[stage][k]
            comp_rows.append(row)
        # pooled S0/S1/S2/canonical metrics (mean equal pooled because all 300/instruction)
        stages = {
            'S0': [x for i in INSTS for x in s0[(model, i)]],
            'S1': [x for i in INSTS for x in s1[(model, i)]],
            'S2': [x for i in INSTS for x in s2_items[model][i] for i in [i]] if False else [x for i in INSTS for x in s2_items[model][i]],
            'canonical': canon[model],
        }
        sm = {k: metrics(v) for k, v in stages.items()}
        row = {'model': model, 'model_name': cfg['name'], 'n_per_instruction': 300, 'n_outputs_s0_s1_s2': 1200, 'n_canonical_distinct': 300}
        for stage in ('S0', 'S1', 'S2', 'canonical'):
            for k in ['n', 'n_calculate', 'parseable_process_coverage', 'strict_schema_rate', 'strict_accuracy', 'recoverable_answer_accuracy',
                      'executable_accuracy_calculate', 'strict_chain_executable_accuracy_calculate',
                      'expression_instance_numeric_accuracy_calculate', 'evidence_f1_all_samples', 'semantic_process_fidelity',
                      'answer_accuracy', 'calculation_answer_accuracy', 'evidence_parse_failure_calculate_count',
                      'evidence_parse_failure_expression_numeric_correct_count']:
                row[f'{stage}_{k}'] = sm[stage][k]
            row[f'{stage}_avg_output_tokens'] = sm[stage]['avg_output_tokens']
        for name, metric, th in TARGETS:
            val = sm['S2'][metric]
            row[f'target_{name}_value'] = val
            row[f'target_{name}_threshold'] = th
            row[f'target_{name}_met'] = (val >= th) if val is not None else None
            target_rows.append({'model': model, 'model_name': cfg['name'], 'target': name, 'metric': metric, 'value': val,
                                'threshold': th, 'rule': '>=', 'met': (val >= th) if val is not None else None,
                                'canonical_reference': sm['canonical'][metric], 'S0_baseline': sm['S0'][metric], 'S1_baseline': sm['S1'][metric]})
        summary_rows.append(row)
    write_csv(OUT / 'schema2_comparison_by_instruction.csv', comp_rows)
    write_csv(OUT / 'schema2_summary.csv', summary_rows)
    write_csv(OUT / 'schema2_target_evaluation.csv', target_rows)
    both_targets = all(all(r[f'target_{name}_met'] is True for name, _, _ in TARGETS) for r in summary_rows)
    all_targets_any = any(all(r[f'target_{name}_met'] is True for name, _, _ in TARGETS) for r in summary_rows)
    manifest = {'schema': 'e12_schema2_eval_v1', 'status': 'S2_FULL_SCHEMA_EVAL_COMPLETE',
                'targets_all_met_both_models': both_targets, 'targets_all_met_any_model': all_targets_any,
                'schema_suffix': mf['schema_suffix'], 'validation': validation,
                'targets': target_rows, 'summary': summary_rows, 'comparison_rows': comp_rows,
                's2_recovers_process_quality': both_targets,
                'boundary': {'inference_only_no_training': True, 'no_demonstrations_with_answers': True, 'same_questions_and_decoding': True,
                             's0_s1_predictions_untouched': True, 'no_final_clean_holdout': True, 'no_internal_reasoning_claim': True}}
    (OUT / 'schema2_eval_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    def fmt(v): return '—' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v))
    md = ['# E12 Phase S2 complete field-schema intervention', '',
          '**Status:** `S2_FULL_SCHEMA_EVAL_COMPLETE`; inference-only, no training, same questions and decoding; no answer-containing demonstrations.', '',
          '- S0 = unseen Structured instructions baseline; S1 = S1 outer tag schema; S2 = S1 + complete Evidence field/format/variable rules. Both arms, 4 unseen Structured instructions, same 300 sentinel items/instruction (2,400 S2 predictions).',
          '- S2 full schema suffix:', '', '```', mf['schema_suffix'], '```', '',
          f'- S2 meets all five exploration targets for both models: **{both_targets}** (all targets met for at least one model: {all_targets_any}).', '',
          '## Target evaluation (S2 pooled/mean across 4 unseen instructions)', '',
          '| Model | Target | Metric | S0 | S1 | S2 | Canonical | Threshold | Met |',
          '|---|---|---|---:|---:|---:|---:|---:|---|']
    for r in target_rows:
        md.append(f"| {r['model_name']} | {r['target']} | {r['metric']} | {fmt(r['S0_baseline'])} | {fmt(r['S1_baseline'])} | {fmt(r['value'])} | {fmt(r['canonical_reference'])} | >= {r['threshold']} | {r['met']} |")
    md += ['', '## S0 → S1 → S2 comparison (pooled across 4 instructions)', '',
           '| Model | Stage | Process cov | Strict schema | Strict Accuracy | Recoverable Accuracy | Evidence F1 | Semantic PF | Answer accuracy | Strict-chain exec (calc) | Expr numeric accuracy (calc) | Executor correct but evidence parse failed | Calc answer acc |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary_rows:
        for st in ('S0', 'S1', 'S2', 'canonical'):
            md.append(f"| {r['model_name']} | {st} | {fmt(r[f'{st}_parseable_process_coverage'])} | {fmt(r[f'{st}_strict_schema_rate'])} | {fmt(r[f'{st}_strict_accuracy'])} | {fmt(r[f'{st}_recoverable_answer_accuracy'])} | {fmt(r[f'{st}_evidence_f1_all_samples'])} | {fmt(r[f'{st}_semantic_process_fidelity'])} | {fmt(r[f'{st}_answer_accuracy'])} | {fmt(r[f'{st}_strict_chain_executable_accuracy_calculate'])} | {fmt(r[f'{st}_expression_instance_numeric_accuracy_calculate'])} | {r[f'{st}_evidence_parse_failure_expression_numeric_correct_count']} | {fmt(r[f'{st}_calculation_answer_accuracy'])} |")
    md += ['', '## Per-instruction S2 vs S0/S1/canonical (process coverage / strict schema / Evidence F1 / semantic PF / answer acc)', '',
           '| Model | Instruction | S0 process | S1 process | S2 process | Canonical process | S0 schema | S1 schema | S2 schema | S0 E-F1 | S1 E-F1 | S2 E-F1 | Canonical E-F1 | S0 semantic PF | S1 semantic PF | S2 semantic PF | S0 answer | S1 answer | S2 answer |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in comp_rows:
        md.append(f"| {r['model_name']} | {r['instruction_id']} | {fmt(r['S0_parseable_process_coverage'])} | {fmt(r['S1_parseable_process_coverage'])} | {fmt(r['S2_parseable_process_coverage'])} | {fmt(r['canonical_parseable_process_coverage'])} | {fmt(r['S0_strict_schema_rate'])} | {fmt(r['S1_strict_schema_rate'])} | {fmt(r['S2_strict_schema_rate'])} | {fmt(r['S0_evidence_f1_all_samples'])} | {fmt(r['S1_evidence_f1_all_samples'])} | {fmt(r['S2_evidence_f1_all_samples'])} | {fmt(r['canonical_evidence_f1_all_samples'])} | {fmt(r['S0_semantic_process_fidelity'])} | {fmt(r['S1_semantic_process_fidelity'])} | {fmt(r['S2_semantic_process_fidelity'])} | {fmt(r['S0_answer_accuracy'])} | {fmt(r['S1_answer_accuracy'])} | {fmt(r['S2_answer_accuracy'])} |")
    md += ['', '## Conclusion', '',
           f"- S2 complete field schema {'meets all five exploration targets in both arms' if both_targets else 'does NOT meet all five targets in both arms'}; see target table for exact per-model pass/fail.",
           '- Strict-chain Executable Accuracy requires parseable evidence + expression and is reported separately from Expression Instance Numeric Accuracy; neither executor output is counted as a model-generated answer.',
           '- No demonstrations with concrete answers were provided; questions, decoding parameters, and adapters are unchanged from S1; original S0/S1 predictions are untouched.',
           '- This is a prompt-level protocol constraint test; it does not train a new model and does not prove internal reasoning.', '']
    (OUT / 'schema2_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'status': manifest['status'], 'all_targets_both': both_targets,
                      'targets': [{k: r[k] for k in ['model_name', 'target', 'S0_baseline', 'S1_baseline', 'value', 'threshold', 'met']} for r in target_rows]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
