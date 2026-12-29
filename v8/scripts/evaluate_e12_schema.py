#!/usr/bin/env python3
"""Evaluate Phase-2 explicit-schema intervention against no-schema heldout baseline and canonical structured reference."""
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
OUT = E / 'schema_intervention'
RUNS = ROOT / 'v8/runs/e12_eval'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v8/scripts'))
import metric_v2 as mv
import audit_e12_output_protocol as pa

MODELS = {'E12_PAIRED': {'short': 'paired', 'name': 'E12-PAIRED', 'adapter': 'v8/runs/full_e12_paired_s42/checkpoint-432'},
          'E12_CONTROL': {'short': 'control', 'name': 'E12-CONTROL', 'adapter': 'v8/runs/full_e12_control_s42/checkpoint-432'}}
INSTS = ['heldout_structured_01', 'heldout_structured_02', 'heldout_structured_03', 'heldout_structured_04']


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


def rate(n, d):
    return n / d if d else None


def direct_compliance(raw):
    import re
    s = str(raw or '').strip()
    if not s:
        return False
    if re.findall(r'<[^>]*>', s) != ['<answer>', '</answer>']:
        return False
    m = re.fullmatch(r'<answer>(.*?)</answer>', s, flags=re.S)
    return bool(m and m.group(1).strip() and '<' not in m.group(1) and '>' not in m.group(1))


def metrics(items):
    s = pa.summarize(items)
    return {
        'n': len(items), 'n_calculate': sum(1 for x in items if x.get('task_type') == 'calculate'),
        'parseable_process_coverage': rate(sum(1 for x in items if x.get('parseable_process_coverage') is True), len(items)),
        'raw_process_coverage': rate(sum(1 for x in items if x.get('raw_process_coverage') is True), len(items)),
        'strict_schema_rate': s['strict_schema_rate'], 'strict_accuracy': s['strict_accuracy'],
        'recoverable_answer_present_rate': s['recoverable_answer_present_rate'], 'recoverable_answer_accuracy': s['recoverable_answer_accuracy'],
        'executable_accuracy_calculate': s['executable_accuracy_calculate'],
        'strict_chain_executable_accuracy_calculate': s['strict_chain_executable_accuracy_calculate'],
        'expression_instance_numeric_accuracy_calculate': s['expression_instance_numeric_accuracy_calculate'],
        'evidence_parse_failure_calculate_count': s['evidence_parse_failure_calculate_count'],
        'evidence_parse_failure_expression_numeric_correct_count': s['evidence_parse_failure_expression_numeric_correct_count'],
        'calculation_answer_accuracy': s['calculation_answer_accuracy'],
        'evidence_f1_all_samples': s['evidence_f1_all_samples'], 'semantic_process_fidelity': s['semantic_process_fidelity'],
        'answer_accuracy': s['answer_accuracy_existing'],
        'direct_compliance': rate(sum(1 for x in items if x.get('direct_compliance') is True), len(items)),
        'avg_output_tokens': mean([x.get('output_tokens') for x in items if x.get('output_tokens') is not None]),
        'avg_latency_ms': mean([x.get('latency_ms') for x in items if x.get('latency_ms') is not None]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf = json.loads((OUT / 'manifest_freeze.json').read_text())
    validation = {}
    by_inst = {}
    for model, cfg in MODELS.items():
        by_inst[model] = {}
        for iid in INSTS:
            info = mf['files'][f'schema_{iid}']
            run_name = f"{cfg['short']}_schema_{iid}"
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
            pred_by = {p['id']: p for p in preds}
            items = []
            for m in manifest_rows:
                p = pred_by[m['id']]
                if p.get('question') != m['question'] or p.get('image') != m['image'] or str(p.get('gold')) != str(m['answer']):
                    raise AssertionError((run_name, m['id']))
                rec = {'id': m['eval_id'], 'question': m['question'], 'answer': m['answer'], 'evidence': m.get('gold_evidence'),
                       'expression': m.get('gold_expression'), '_task_label': None if m.get('task_type') == 'natural' else m.get('task_type')}
                sc = mv.score_raw_v2(rec, p['raw_output'], 'D2_training_prompt')
                src = 'keyword_minimal_150' if m['eval_id'].startswith('kwm:') else ('dev300' if m['eval_id'].startswith('dev300:') else 'stage3_paraphrase')
                item = {'model': model, 'model_name': cfg['name'], 'instruction_id': iid, 'schema_instruction_id': f'schema_{iid}',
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
            by_inst[model][(iid, 'schema')] = items
    # baseline heldout no-schema items
    for model in MODELS:
        for iid in INSTS:
            by_inst[model][(iid, 'baseline')] = loadl(E / 'heldout' / 'predictions' / model / f'{iid}.jsonl')
    # canonical same-item maps (distinct 300 sentinel items)
    canonical = {}
    for model in MODELS:
        core_s = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'canonical_structured_750.jsonl')}
        core_kw = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'keyword_structured_450.jsonl')}
        cmap = {**core_s, **core_kw}
        ids = sorted({r['eval_id'] for r in by_inst[model][(INSTS[0], 'baseline')]})
        canonical[model] = [cmap[i] for i in ids]
    # per-instruction comparison rows
    comp_rows = []
    for model, cfg in MODELS.items():
        for iid in INSTS:
            b = metrics(by_inst[model][(iid, 'baseline')])
            s = metrics(by_inst[model][(iid, 'schema')])
            c = metrics(canonical[model])
            row = {'model': model, 'model_name': cfg['name'], 'instruction_id': iid,
                   'instruction': by_inst[model][(iid, 'schema')][0]['instruction'], 'n': s['n']}
            for k in ['parseable_process_coverage', 'raw_process_coverage', 'strict_schema_rate', 'strict_accuracy',
                      'recoverable_answer_present_rate', 'recoverable_answer_accuracy', 'executable_accuracy_calculate',
                      'evidence_f1_all_samples', 'semantic_process_fidelity', 'answer_accuracy', 'direct_compliance',
                      'avg_output_tokens', 'avg_latency_ms']:
                row[f'baseline_{k}'] = b[k]; row[f'schema_{k}'] = s[k]; row[f'canonical_{k}'] = c[k]
                if k not in ('avg_output_tokens', 'avg_latency_ms'):
                    row[f'delta_schema_minus_baseline_{k}'] = (s[k] - b[k]) if s[k] is not None and b[k] is not None else None
                    row[f'delta_schema_minus_canonical_{k}'] = (s[k] - c[k]) if s[k] is not None and c[k] is not None else None
            comp_rows.append(row)
    write_csv(OUT / 'schema_comparison_by_instruction.csv', comp_rows)
    # breakdown by task type
    task_rows = []
    for model, cfg in MODELS.items():
        for task in ('lookup', 'calculate'):
            b = [x for iid in INSTS for x in by_inst[model][(iid, 'baseline')] if x.get('task_type') == task]
            sc = [x for iid in INSTS for x in by_inst[model][(iid, 'schema')] if x.get('task_type') == task]
            ca = [x for x in canonical[model] if x.get('task_type') == task]
            bm = metrics(b); sm = metrics(sc); cm = metrics(ca)
            task_rows.append({'model': model, 'model_name': cfg['name'], 'task_type': task, 'n_per_instruction_set': len(ca),
                              'baseline_process_coverage': bm['parseable_process_coverage'], 'schema_process_coverage': sm['parseable_process_coverage'], 'canonical_process_coverage': cm['parseable_process_coverage'],
                              'baseline_strict_schema_rate': bm['strict_schema_rate'], 'schema_strict_schema_rate': sm['strict_schema_rate'],
                              'baseline_strict_accuracy': bm['strict_accuracy'], 'schema_strict_accuracy': sm['strict_accuracy'],
                              'baseline_recoverable_accuracy': bm['recoverable_answer_accuracy'], 'schema_recoverable_accuracy': sm['recoverable_answer_accuracy'],
                              'baseline_executable_accuracy': bm['executable_accuracy_calculate'], 'schema_executable_accuracy': sm['executable_accuracy_calculate'],
                              'baseline_evidence_f1': bm['evidence_f1_all_samples'], 'schema_evidence_f1': sm['evidence_f1_all_samples'], 'canonical_evidence_f1': cm['evidence_f1_all_samples'],
                              'baseline_semantic_pf': bm['semantic_process_fidelity'], 'schema_semantic_pf': sm['semantic_process_fidelity'],
                              'baseline_answer_accuracy': bm['answer_accuracy'], 'schema_answer_accuracy': sm['answer_accuracy']})
    write_csv(OUT / 'schema_by_task.csv', task_rows)
    # model summary
    summary_rows = []
    for model, cfg in MODELS.items():
        b_pool = [x for iid in INSTS for x in by_inst[model][(iid, 'baseline')]]
        s_pool = [x for iid in INSTS for x in by_inst[model][(iid, 'schema')]]
        bm = metrics(b_pool); sm = metrics(s_pool); cm = metrics(canonical[model])
        # mean per-instruction metrics (unweighted average of 4 instructions)
        mean_keys = ['parseable_process_coverage', 'strict_schema_rate', 'strict_accuracy', 'recoverable_answer_accuracy',
                     'executable_accuracy_calculate', 'evidence_f1_all_samples', 'semantic_process_fidelity', 'answer_accuracy']
        b_mean = {}; s_mean = {}
        for k in mean_keys:
            b_mean[k] = mean([r[f'baseline_{k}'] for r in comp_rows if r['model'] == model])
            s_mean[k] = mean([r[f'schema_{k}'] for r in comp_rows if r['model'] == model])
        recov = {}
        for k in ['parseable_process_coverage', 'strict_schema_rate', 'strict_accuracy', 'recoverable_answer_accuracy', 'executable_accuracy_calculate', 'evidence_f1_all_samples', 'semantic_process_fidelity', 'answer_accuracy']:
            denom = (cm[k] - b_mean[k]) if cm[k] is not None and b_mean[k] is not None else None
            recov[k] = ((s_mean[k] - b_mean[k]) / denom) if denom not in (None, 0) and abs(denom) >= 0.01 and s_mean[k] is not None else None
        worst_proc = min((r for r in comp_rows if r['model'] == model), key=lambda r: r['schema_parseable_process_coverage'])
        worst_strict = min((r for r in comp_rows if r['model'] == model), key=lambda r: r['schema_strict_schema_rate'])
        worst_acc = min((r for r in comp_rows if r['model'] == model), key=lambda r: r['schema_answer_accuracy'])
        row = {'model': model, 'model_name': cfg['name'],
               'n_outputs_baseline': len(b_pool), 'n_outputs_schema': len(s_pool), 'n_canonical_distinct_items': len(canonical[model]),
               'schema_instructions_ge_0_90_process': sum(1 for r in comp_rows if r['model'] == model and r['schema_parseable_process_coverage'] is not None and r['schema_parseable_process_coverage'] >= 0.90),
               'worst_schema_process_instruction': worst_proc['instruction_id'], 'worst_schema_process_coverage': worst_proc['schema_parseable_process_coverage'],
               'worst_schema_strict_instruction': worst_strict['instruction_id'], 'worst_schema_strict_schema_rate': worst_strict['schema_strict_schema_rate'],
               'worst_schema_answer_instruction': worst_acc['instruction_id'], 'worst_schema_answer_accuracy': worst_acc['schema_answer_accuracy']}
        for k in mean_keys:
            row[f'baseline_mean_{k}'] = b_mean[k]; row[f'schema_mean_{k}'] = s_mean[k]; row[f'canonical_{k}'] = cm[k]
            row[f'recovery_fraction_{k}'] = recov[k]
        for k, v in bm.items():
            row[f'baseline_pooled_{k}'] = v
        for k, v in sm.items():
            row[f'schema_pooled_{k}'] = v
        summary_rows.append(row)
    write_csv(OUT / 'schema_summary.csv', summary_rows)
    all_rec = all((r['schema_instructions_ge_0_90_process'] >= 3 and r['schema_mean_parseable_process_coverage'] is not None and r['schema_mean_parseable_process_coverage'] >= 0.90) for r in summary_rows)
    any_recovery = all(r['schema_mean_parseable_process_coverage'] is not None and r['schema_mean_parseable_process_coverage'] > r['baseline_mean_parseable_process_coverage'] + 0.05 for r in summary_rows)
    # manifest
    manifest = {
        'schema': 'e12_schema_intervention_eval_v1', 'status': 'SCHEMA_INTERVENTION_EVAL_COMPLETE',
        'recovered_most_instructions_threshold': all_rec,
        'schema_suffix': mf['schema_suffix'],
        'validation': validation,
        'summary': summary_rows, 'comparison_rows': comp_rows, 'by_task_rows': task_rows,
        'interpretation_rule': 'recovered_most = each model has >=3/4 instructions with schema parseable process coverage >=0.90 and mean >=0.90',
        'boundary': {'inference_only_no_training': True, 'original_heldout_predictions_untouched': True, 'no_final_clean_holdout': True, 'no_internal_reasoning_claim': True},
    }
    (OUT / 'schema_eval_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    # report
    def fmt(v): return '—' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v))
    md = ['# E12 Phase-2 explicit Schema instruction intervention', '',
          '**Status:** `SCHEMA_INTERVENTION_EVAL_COMPLETE`; inference-only, no training; original held-out predictions untouched.', '',
          '- Intervention: append exact schema suffix from user to each of the four unseen Structured instructions and run on the same 300 sentinel items per instruction (Stage3 Paraphrase 150 + keyword minimal 150), both E12 arms (2,400 new predictions).',
          '- Schema suffix:', '', '```', mf['schema_suffix'], '```', '',
          f'- Recovered-most-instructions criterion (>=3/4 instructions with process coverage >=0.90 and mean >=0.90): **{all_rec}**.', '',
          '## Per-model summary: baseline no-schema → explicit Schema → canonical reference', '',
          '| Model | Metric | No-schema baseline (mean of 4) | Explicit Schema (mean of 4) | Canonical same 300 items | Schema worst instruction | Recovery fraction |',
          '|---|---|---:|---:|---:|---|---:|']
    for row in summary_rows:
        for k in ['parseable_process_coverage', 'strict_schema_rate', 'strict_accuracy', 'recoverable_answer_accuracy', 'executable_accuracy_calculate', 'evidence_f1_all_samples', 'semantic_process_fidelity', 'answer_accuracy']:
            worst = row[f'worst_schema_process_instruction'] + f" ({row['worst_schema_process_coverage']:.4f})" if k == 'parseable_process_coverage' and row['worst_schema_process_coverage'] is not None else f"{row['worst_schema_strict_instruction']} ({row['worst_schema_strict_schema_rate']:.4f})" if k == 'strict_schema_rate' and row['worst_schema_strict_schema_rate'] is not None else f"{row['worst_schema_answer_instruction']} ({row['worst_schema_answer_accuracy']:.4f})" if k == 'answer_accuracy' and row['worst_schema_answer_accuracy'] is not None else '—'
            md.append(f"| {row['model_name']} | {k} | {fmt(row['baseline_mean_'+k])} | {fmt(row['schema_mean_'+k])} | {fmt(row['canonical_'+k])} | {worst} | {fmt(row['recovery_fraction_'+k])} |")
    md += ['', '## Scoring supplement (pooled over 4 instructions; calculate items only)', '',
           '| Model | Calculate N | Strict-chain Executable Accuracy | Expression Instance Numeric Accuracy | Evidence parse failures | Evidence parse fail but numeric expression correct | Final answer accuracy (calc) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        md.append(f"| {row['model_name']} | {row['schema_pooled_n_calculate']} | {fmt(row['schema_pooled_strict_chain_executable_accuracy_calculate'])} | {fmt(row['schema_pooled_expression_instance_numeric_accuracy_calculate'])} | {row['schema_pooled_evidence_parse_failure_calculate_count']} | {row['schema_pooled_evidence_parse_failure_expression_numeric_correct_count']} | {fmt(row['schema_pooled_calculation_answer_accuracy'])} |")
    md += ['', '## Per-instruction process coverage / strict schema / answer accuracy / Evidence F1', '',
           '| Model | Instruction | N | Process cov before | Process cov schema | Process cov canonical | Strict schema before | Strict schema schema | Answer acc before | Answer acc schema | Evidence F1 before | Evidence F1 schema | Strict Acc schema | Recoverable Acc schema | Executable Acc schema (calc) |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in comp_rows:
        md.append(f"| {r['model_name']} | {r['instruction_id']} | {r['n']} | {fmt(r['baseline_parseable_process_coverage'])} | {fmt(r['schema_parseable_process_coverage'])} | {fmt(r['canonical_parseable_process_coverage'])} | {fmt(r['baseline_strict_schema_rate'])} | {fmt(r['schema_strict_schema_rate'])} | {fmt(r['baseline_answer_accuracy'])} | {fmt(r['schema_answer_accuracy'])} | {fmt(r['baseline_evidence_f1_all_samples'])} | {fmt(r['schema_evidence_f1_all_samples'])} | {fmt(r['schema_strict_accuracy'])} | {fmt(r['schema_recoverable_answer_accuracy'])} | {fmt(r['schema_executable_accuracy_calculate'])} |")
    md += ['', '## Breakdown by task type (pooled over 4 instructions)', '',
           '| Model | Task | N per instruction | Process cov before | Process cov schema | Strict schema before | Strict schema schema | Answer acc before | Answer acc schema | Evidence F1 before | Evidence F1 schema | Executable before | Executable schema |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in task_rows:
        md.append(f"| {r['model_name']} | {r['task_type']} | {r['n_per_instruction_set']} | {fmt(r['baseline_process_coverage'])} | {fmt(r['schema_process_coverage'])} | {fmt(r['baseline_strict_schema_rate'])} | {fmt(r['schema_strict_schema_rate'])} | {fmt(r['baseline_answer_accuracy'])} | {fmt(r['schema_answer_accuracy'])} | {fmt(r['baseline_evidence_f1'])} | {fmt(r['schema_evidence_f1'])} | {fmt(r['baseline_executable_accuracy'])} | {fmt(r['schema_executable_accuracy'])} |")
    md += ['', '## Interpretation', '',
           f"- Adding the explicit schema {'restored most instructions' if all_rec else 'did NOT restore most instructions to near-canonical process coverage'} under the pre-stated criterion.",
           '- Explicit schema did recover the **outer tag protocol**: strict schema compliance became 1.0000 for all instructions/models, Strict Accuracy rose from ~0.33–0.35 to 0.9375 (PAIRED) / 0.9625 (CONTROL), and Recoverable Answer Accuracy became identical to Strict Accuracy. Thus the fixed phrase/format wording was indeed insufficient for tag compliance and answer extraction.',
           '- However process coverage and evidence content did **not** recover: mean parseable process coverage fell from ~0.33–0.36 to 0.1067 / 0.0958; Evidence F1 fell from ~0.80–0.81 to 0.0894 / 0.0853; Executable Accuracy fell from 0.67 / 0.77 to 0.1933 / 0.2333; semantic process fidelity fell to 0.0775 / 0.0767. The schema fixed tags/answers while collapsing the evidence field syntax/content (for example `<evidence>2010</evidence>` or value-only evidence missing `a=category|series|value|unit` variables, and unreliable calculate evidence/expression binding).',
           f"- Per-instruction schema process coverage is worst for heldout_structured_03 / heldout_structured_04; PAIRED worst {fmt(summary_rows[0]['worst_schema_process_coverage'])} ({summary_rows[0]['worst_schema_process_instruction']}), CONTROL worst {fmt(summary_rows[1]['worst_schema_process_coverage'])} ({summary_rows[1]['worst_schema_process_instruction']}).",
           '- Therefore this is **not merely an under-described outer tag protocol**; the model also fails to bind visual evidence into the supervised variable/value schema under instruction paraphrase. Per the user decision rule (still severe degradation), a small multi-instruction template supervision experiment is a candidate next step, but no new training was launched here.',
           '- Strict Accuracy and Recoverable Answer Accuracy use only explicit model answers; Executable Accuracy executes model-generated evidence+expression and is reported separately, never as a model-generated answer.',
           '- Even where schema improves output protocol metrics, this intervention is a prompt-level fix; it does not create a new trained checkpoint and does not prove internal reasoning.', '']
    (OUT / 'schema_intervention_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'status': manifest['status'], 'recovered_most': all_rec, 'summary': [{k: r[k] for k in ['model', 'schema_instructions_ge_0_90_process', 'worst_schema_process_coverage', 'schema_mean_parseable_process_coverage', 'schema_mean_evidence_f1_all_samples', 'schema_mean_answer_accuracy']} for r in summary_rows]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
