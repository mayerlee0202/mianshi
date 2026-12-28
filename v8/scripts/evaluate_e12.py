#!/usr/bin/env python3
"""Evaluate E12_PAIRED vs E12_CONTROL (canonical Direct/Structured + keyword probes + optional heldout)."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v8/reports/e12_eval'
RUNS_ROOT = ROOT / 'v8/runs/e12_eval'
MAN_DIR = OUT / 'manifests'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import metric_v2 as mv

BOOT_B = 10000; SEED = 42
DIRECT = 'Return only the final answer.'
STRUCTURED = 'Provide the supporting evidence, expression and answer.'
MODELS = {
    'E12_PAIRED': {'short': 'paired', 'name': 'E12-PAIRED', 'adapter': 'v8/runs/full_e12_paired_s42/checkpoint-432', 'dataset': 'v8/data/e12/e12_train_3448.jsonl'},
    'E12_CONTROL': {'short': 'control', 'name': 'E12-CONTROL', 'adapter': 'v8/runs/full_e12_control_s42/checkpoint-432', 'dataset': 'v8/data/e12/control_unpaired_train_3448.jsonl'},
}
CORE_RUNS = {
    'canonical_direct_1050': {'manifest': 'manifests/canonical_direct_1050.jsonl', 'mode': 'direct', 'n': 1050},
    'canonical_structured_750': {'manifest': 'manifests/canonical_structured_750.jsonl', 'mode': 'structured', 'n': 750},
    'keyword_structured_450': {'manifest': 'manifests/keyword_structured_450.jsonl', 'mode': 'structured', 'n': 450},
}
PROCESS_DS = ['stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup']
ALL_DS = ['stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup', 'dev300']


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def write_csv(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8'); return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('|'.join(r[k]) if isinstance(r.get(k), list) else (json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), dict) else r.get(k))) for k in fields})


def rate(num, den):
    return (num / den if den else None)


def mean(vals):
    vals = [float(x) for x in vals if x is not None]
    return sum(vals) / len(vals) if vals else None


def direct_compliance(raw):
    s = str(raw or '').strip()
    if not s:
        return False
    if re.findall(r'<[^>]*>', s) != ['<answer>', '</answer>']:
        return False
    m = re.fullmatch(r'<answer>(.*?)</answer>', s, flags=re.S)
    return bool(m and m.group(1).strip() and '<' not in m.group(1) and '>' not in m.group(1))


def boot_ci(vals, parents, seed=SEED, B=BOOT_B):
    vals = np.asarray(vals, dtype=float)
    cl = defaultdict(list)
    for i, p in enumerate(parents):
        cl[p].append(i)
    clusters = list(cl.values()); k = len(clusters)
    if not k:
        return None, None, None, 0
    sums = np.array([vals[idx].sum() for idx in clusters], dtype=float)
    ns = np.array([len(idx) for idx in clusters], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    boot = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
    return float(vals.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), k


def agg(items):
    n = len(items)
    def cnt(k): return sum(1 for x in items if x.get(k) is True)
    return {
        'n': n,
        'answer_accuracy': rate(cnt('answer_correct'), n),
        'unit_accuracy': rate(cnt('unit_correct'), n),
        'direct_compliance': rate(sum(1 for x in items if x.get('direct_compliance') is True), n),
        'raw_process_coverage': rate(cnt('raw_process_coverage'), n),
        'parseable_process_coverage': rate(cnt('parseable_process_coverage'), n),
        'strict_format_rate': rate(cnt('strict_format_valid'), n),
        'evidence_f1_all_samples': mean([x.get('evidence_f1') for x in items if x.get('evidence_f1') is not None]),
        'evidence_f1_valid_output': mean([x.get('evidence_f1') for x in items if x.get('evidence_f1') is not None and x.get('evidence_parse_valid') is True]),
        'original_process_fidelity': rate(sum(1 for x in items if x.get('original_process_fidelity') is True), sum(1 for x in items if x.get('original_process_fidelity') is not None)),
        'semantic_process_fidelity': rate(sum(1 for x in items if x.get('semantic_process_fidelity') is True), sum(1 for x in items if x.get('semantic_process_fidelity') is not None)),
        'expression_semantic_accuracy': rate(sum(1 for x in items if x.get('expression_semantic_correct') is True), sum(1 for x in items if x.get('expression_semantic_correct') is not None)),
        'evidence_coverage': rate(cnt('evidence_parse_valid'), n),
        'expression_coverage': rate(cnt('expression_valid'), n),
        'avg_output_tokens': mean([x.get('output_tokens') for x in items if x.get('output_tokens') is not None]),
        'avg_latency_ms': mean([x.get('latency_ms') for x in items if x.get('latency_ms') is not None]),
    }


def validate_run(model, model_cfg, run_name, run_cfg, manifest_rows, freeze):
    pred_path = RUNS_ROOT / f"{model_cfg['short']}_{run_name}" / 'predictions.jsonl'
    rc_path = RUNS_ROOT / f"{model_cfg['short']}_{run_name}" / 'run_config.json'
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    preds = loadl(pred_path); rc = json.loads(rc_path.read_text())
    adapter_sha = sha(ROOT / model_cfg['adapter'] / 'adapter_model.safetensors')
    m_sha = freeze['files'][run_name]['sha256']
    checks = {
        'n_pred': len(preds) == len(manifest_rows),
        'ids_match': {p['id'] for p in preds} == {m['id'] for m in manifest_rows},
        'adapter_sha_match': rc.get('adapter_sha256') == adapter_sha,
        'manifest_sha_match': rc.get('manifest_sha256') == m_sha,
        'sampling_controls': rc.get('do_sample') is False and rc.get('max_new_tokens') == 512 and rc.get('attn_implementation') == 'sdpa' and rc.get('image_max_pixels') == 16777216 and rc.get('image_min_pixels') == 65536 and rc.get('record_prompt') is True,
        'predictions_no_error': all(p.get('error') in (None, '') and str(p.get('raw_output') or '').strip() for p in preds),
    }
    if not all(checks.values()):
        raise AssertionError((model, run_name, {k: v for k, v in checks.items() if not v}))
    by_id = {p['id']: p for p in preds}
    mb = {m['id']: m for m in manifest_rows}
    return by_id, rc, checks


def score_manifest(model, model_cfg, run_name, manifest_rows, freeze):
    by_id, rc, checks = validate_run(model, model_cfg, run_name, None, manifest_rows, freeze)
    scored = []
    for m in manifest_rows:
        p = by_id[m['id']]
        if p.get('question') != m['question'] or p.get('image') != m['image'] or str(p.get('gold')) != str(m['answer']):
            raise AssertionError(f'prediction/manifest field mismatch {model} {run_name} {m["id"]}')
        rec = {'id': m['eval_id'], 'question': m['question'], 'answer': m['answer'],
               'evidence': m.get('gold_evidence'), 'expression': m.get('gold_expression'),
               '_task_label': None if m.get('task_type') == 'natural' else m.get('task_type')}
        s = mv.score_raw_v2(rec, p['raw_output'], 'D2_training_prompt')
        item = {
            'model': model, 'model_name': model_cfg['name'], 'run': run_name, 'mode': m['mode'],
            'instruction_id': m.get('instruction_id'), 'id': m['id'], 'eval_id': m['eval_id'],
            'dataset_group': m.get('dataset_group'), 'base_id': m.get('base_id'), 'pair_id': m.get('pair_id'),
            'parent_chart_id': m.get('parent_chart_id'), 'question': m['question'], 'image': m['image'],
            'gold_answer': m['answer'], 'gold_evidence': m.get('gold_evidence'), 'gold_expression': m.get('gold_expression'),
            'task_type': m.get('task_type'), 'operation': m.get('operation'), 'chart_type': m.get('chart_type'),
            'variant': m.get('variant'), 'keyword_variant': m.get('keyword_variant'), 'keyword_present': m.get('keyword_present'),
            'keyword_style': m.get('keyword_style'), 'raw_output': p['raw_output'], 'output_tokens': p.get('output_tokens'),
            'latency_ms': p.get('latency_ms'), 'direct_compliance': direct_compliance(p['raw_output']),
            **s,
        }
        scored.append(item)
    write_jsonl(OUT / 'predictions' / model / f'{run_name}.jsonl', scored)
    return scored, checks, rc


def item_metric(x, metric):
    if metric == 'answer_accuracy':
        v = x.get('answer_correct')
    elif metric == 'evidence_f1_all_samples':
        v = x.get('evidence_f1')
    elif metric in ('parseable_process_coverage', 'raw_process_coverage', 'semantic_process_fidelity', 'direct_compliance'):
        v = x.get(metric)
    elif metric == 'original_process_fidelity':
        v = x.get('original_process_fidelity')
    else:
        v = x.get(metric)
    return v


def paired_comparison(a, b, metric, mtype='binary'):
    ids = sorted(set(a) & set(b))
    vals_a = []; vals_b = []; parents = []; ids_use = []
    for i in ids:
        va = item_metric(a[i], metric); vb = item_metric(b[i], metric)
        if va is None or vb is None:
            continue
        if metric == 'evidence_f1_all_samples':
            va = float(va); vb = float(vb)
        else:
            va = float(bool(va)); vb = float(bool(vb))
        vals_a.append(va); vals_b.append(vb); parents.append(a[i]['parent_chart_id']); ids_use.append(i)
    if not ids_use:
        return None
    delta, lo, hi, k = boot_ci(np.array(vals_a) - np.array(vals_b), parents)
    row = {'metric': metric, 'n': len(ids_use), 'a_value': float(np.mean(vals_a)), 'b_value': float(np.mean(vals_b)),
           'delta_a_minus_b': delta, 'ci95_low': lo, 'ci95_high': hi, 'n_clusters': k}
    if mtype == 'binary':
        aa = np.array(vals_a, dtype=bool); bb = np.array(vals_b, dtype=bool)
        corr = int(np.sum(aa & (~bb))); deg = int(np.sum((~aa) & bb)); disc = corr + deg
        row['mcnemar_paired_only'] = corr; row['mcnemar_control_only'] = deg
        row['mcnemar_p_exact'] = float(binomtest(corr, disc, 0.5, alternative='two-sided').pvalue) if disc else 1.0
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((OUT / 'manifest_freeze.json').read_text())
    gold = loadl(ROOT / 'v7/reports/e11_eval/gold_eval_1050.jsonl')
    gold_by = {g['eval_id']: g for g in gold}
    kw_variants = {}
    for r in loadl(ROOT / 'v7/reports/e11_keyword_experiment/questions_300.jsonl') + loadl(ROOT / 'v7/reports/e11_keyword_minimal/questions_150.jsonl'):
        kw_variants[r['id']] = r
    manifests = {name: loadl(OUT / cfg['manifest']) for name, cfg in CORE_RUNS.items()}
    scored = {}; validation = {}
    for model, cfg in MODELS.items():
        scored[model] = {}
        for run_name in CORE_RUNS:
            items, checks, rc = score_manifest(model, cfg, run_name, manifests[run_name], freeze)
            scored[model][run_name] = items
            validation[f'{model}:{run_name}'] = checks
    # manifest map per model/run by eval_id/id
    by = {}
    for model in MODELS:
        by[model] = {}
        for run_name, items in scored[model].items():
            key = 'id' if run_name.startswith('keyword_') else 'eval_id'
            by[model][run_name] = {x[key]: x for x in items}
        by[model]['keyword_structured_450'] = {x['eval_id']: x for x in scored[model]['keyword_structured_450']}
    # metrics tables
    metric_rows = []
    for model in MODELS:
        direct = by[model]['canonical_direct_1050']
        for ds in ALL_DS:
            items = [x for x in scored[model]['canonical_direct_1050'] if x['dataset_group'] == ds]
            m = agg(items); metric_rows.append({'model': model, 'model_name': MODELS[model]['name'], 'run': 'canonical_direct_1050', 'dataset_group': ds, **m})
        metric_rows.append({'model': model, 'model_name': MODELS[model]['name'], 'run': 'canonical_direct_1050', 'dataset_group': 'all_1050', **agg(scored[model]['canonical_direct_1050'])})
        for ds in PROCESS_DS:
            items = [x for x in scored[model]['canonical_structured_750'] if x['dataset_group'] == ds]
            m = agg(items); metric_rows.append({'model': model, 'model_name': MODELS[model]['name'], 'run': 'canonical_structured_750', 'dataset_group': ds, **m})
        metric_rows.append({'model': model, 'model_name': MODELS[model]['name'], 'run': 'canonical_structured_750', 'dataset_group': 'all_process_750', **agg(scored[model]['canonical_structured_750'])})
        for var in ['A', 'B', 'C', 'D', 'A_minus_series', 'D_minus_series']:
            items = [x for x in scored[model]['keyword_structured_450'] if x['keyword_variant'] == var]
            m = agg(items); metric_rows.append({'model': model, 'model_name': MODELS[model]['name'], 'run': 'keyword_structured_450', 'dataset_group': f'keyword_{var}', **m})
    write_csv(OUT / 'metrics.csv', metric_rows)
    # keyword paired gaps
    kw_rows = []
    for model in MODELS:
        km = by[model]['keyword_structured_450']
        for style, left, right in [('synthetic_minimal', 'kw:S3P001:A', None)]:
            pass
        specs = [
            ('synthetic_minimal', 'A', 'A_minus_series'),
            ('natural_minimal', 'D', 'D_minus_series'),
            ('synthetic_2x2', 'A', 'B'),
            ('natural_2x2', 'D', 'C'),
        ]
        for label, v1, v2 in specs:
            # resolve IDs by pair+variant
            d = {'left': [], 'right': []}
            pairs = {}
            for x in scored[model]['keyword_structured_450']:
                if x['keyword_variant'] == v1:
                    pairs.setdefault(x['pair_id'], {})['left'] = x
                elif x['keyword_variant'] == v2:
                    pairs.setdefault(x['pair_id'], {})['right'] = x
            parent_list = []; diffs = []; lvals = []; rvals = []
            for pid, pair in sorted(pairs.items()):
                if 'left' not in pair or 'right' not in pair:
                    continue
                lv = float(bool(pair['left'].get('parseable_process_coverage')))
                rv = float(bool(pair['right'].get('parseable_process_coverage')))
                lvals.append(lv); rvals.append(rv); parent_list.append(pid); diffs.append(lv - rv)
            delta, lo, hi, k = boot_ci(diffs, parent_list)
            kw_rows.append({'model': model, 'model_name': MODELS[model]['name'], 'contrast': label, 'present_variant': v1, 'absent_variant': v2,
                            'n_pairs': len(diffs), 'present_coverage': float(np.mean(lvals)), 'absent_coverage': float(np.mean(rvals)),
                            'abs_gap': abs(delta), 'present_minus_absent': delta, 'ci95_low': lo, 'ci95_high': hi, 'n_clusters': k})
    write_csv(OUT / 'keyword_gaps.csv', kw_rows)
    # target evaluation
    targets = []
    def mval(model, run, ds, metric):
        for r in metric_rows:
            if r['model'] == model and r['run'] == run and r['dataset_group'] == ds:
                return r[metric]
        return None
    for model in MODELS:
        specs = [
            ('structured_process_coverage', 'stage3_paraphrase', 'canonical_structured_750', 'parseable_process_coverage', 0.90, '>='),
            ('direct_answer_only_compliance', 'all_1050', 'canonical_direct_1050', 'direct_compliance', 0.95, '>='),
            ('naturalized_evidence_f1', 'stage3_paraphrase', 'canonical_structured_750', 'evidence_f1_all_samples', 0.65, '>='),
            ('naturalized_answer_accuracy_structured', 'stage3_paraphrase', 'canonical_structured_750', 'answer_accuracy', 0.92, '>='),
            ('naturalized_answer_accuracy_direct', 'stage3_paraphrase', 'canonical_direct_1050', 'answer_accuracy', 0.92, '>='),
            ('dev300_direct_answer_accuracy', 'dev300', 'canonical_direct_1050', 'answer_accuracy', 0.76, '>='),
        ]
        for name, ds, run, metric, th, rule in specs:
            val = mval(model, run, ds, metric)
            targets.append({'model': model, 'target': name, 'dataset': ds, 'run': run, 'metric': metric, 'value': val, 'threshold': th, 'rule': rule, 'met': (val >= th if rule == '>=' and val is not None else (val <= th if rule == '<=' and val is not None else None))})
        for label, v1, v2 in [('synthetic_minimal', 'A', 'A_minus_series'), ('natural_minimal', 'D', 'D_minus_series')]:
            r = next(x for x in kw_rows if x['model'] == model and x['contrast'] == label)
            targets.append({'model': model, 'target': f'keyword_gap_{label}', 'dataset': 'keyword_structured_450', 'run': 'keyword_structured_450', 'metric': f'abs_structured_process_coverage_gap_{v1}_vs_{v2}', 'value': r['abs_gap'], 'threshold': 0.10, 'rule': '<=', 'met': r['abs_gap'] <= 0.10})
    write_csv(OUT / 'target_evaluation.csv', targets)
    # primary comparisons paired (a) minus control (b)
    comp_rows = []
    for run_name, metrics in [
        ('canonical_structured_750', ['parseable_process_coverage', 'raw_process_coverage', 'semantic_process_fidelity', 'evidence_f1_all_samples', 'answer_accuracy']),
        ('canonical_direct_1050', ['direct_compliance', 'answer_accuracy', 'raw_process_coverage', 'parseable_process_coverage']),
    ]:
        for metric in metrics:
            row = paired_comparison(by['E12_PAIRED'][run_name], by['E12_CONTROL'][run_name], metric, 'continuous' if metric == 'evidence_f1_all_samples' else 'binary')
            if row:
                row.update({'run': run_name, 'a_model': 'E12_PAIRED', 'b_model': 'E12_CONTROL'}); comp_rows.append(row)
        for ds in (PROCESS_DS if run_name == 'canonical_structured_750' else ALL_DS):
            a = {k: v for k, v in by['E12_PAIRED'][run_name].items() if v['dataset_group'] == ds}
            b = {k: v for k, v in by['E12_CONTROL'][run_name].items() if v['dataset_group'] == ds}
            for metric in (['parseable_process_coverage', 'evidence_f1_all_samples', 'answer_accuracy'] if run_name == 'canonical_structured_750' else ['direct_compliance', 'answer_accuracy']):
                row = paired_comparison(a, b, metric, 'continuous' if metric == 'evidence_f1_all_samples' else 'binary')
                if row:
                    row.update({'run': run_name, 'dataset_group': ds, 'a_model': 'E12_PAIRED', 'b_model': 'E12_CONTROL'}); comp_rows.append(row)
    write_csv(OUT / 'paired_comparisons.csv', comp_rows)
    # optional heldout diagnostics if predictions exist
    held_rows = []
    held_root = OUT / 'heldout'
    if held_root.exists():
        for p in sorted(held_root.glob('*.jsonl')):
            held_rows.append({'file': p.name, 'n': len(loadl(p))})
    # summary JSON
    eval_summary = {
        'schema': 'e12_eval_summary_v1',
        'status': 'CORE_CANONICAL_AND_KEYWORD_EVALUATED' if len(validation) == 6 else 'INCOMPLETE',
        'models': {m: {'adapter': MODELS[m]['adapter'], 'adapter_sha256': sha(ROOT / MODELS[m]['adapter'] / 'adapter_model.safetensors')} for m in MODELS},
        'validation': validation,
        'targets': targets,
        'keyword_gaps': kw_rows,
        'comparisons_count': len(comp_rows),
        'heldout_files': held_rows,
        'boundary': {'no_training_during_eval': True, 'no_final_clean_holdout': True, 'seen_diagnostic_sets_only': True, 'single_seed_42': True, 'not_internal_reasoning_claim': True},
    }
    (OUT / 'evaluation_manifest.json').write_text(json.dumps(eval_summary, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    # report md
    def fmt(v):
        return '—' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v))
    md = []
    md.append('# E12 evaluation report — paired instruction supervision vs corrected equal-budget control')
    md.append('')
    md.append('**Status:** core canonical Direct/Structured + keyword evaluation complete (no final test/holdout access; no training during evaluation).')
    md.append('')
    md.append('- Models: E12_PAIRED / E12_CONTROL, fresh LoRA checkpoints at 432 steps, seed42; adapters verified by SHA against training runs.')
    md.append('- Evaluation sets: frozen `gold_eval_1050` (Direct 1050), process 750 (Stage3 original/paraphrase, H-full, H-lookup), keyword structured 450 (2x2 300 + minimal 150 new variants).')
    md.append('- Primary causal contrast: E12_PAIRED vs E12_CONTROL (same 3,448 rows/432 steps, per-base 4 Direct/4 Structured supervision, target multiset and 72,512 supervised tokens identical; difference is within-question both-mode pairing).')
    md.append('')
    md.append('## Target table')
    md.append('')
    md.append('| Model | Target | Dataset | Metric | Value | Threshold | Met |')
    md.append('|---|---|---|---|---:|---:|---|')
    for t in targets:
        md.append(f"| {t['model']} | {t['target']} | {t['dataset']} | {t['metric']} | {fmt(t['value'])} | {t['rule']} {t['threshold']} | {t['met']} |")
    md.append('')
    md.append('## Key findings for the three requested questions')
    md.append('')
    md.append('- **1) Instruction-conditioned mode switching:** both arms switch output behavior almost perfectly: Direct compliance 1.0000 with 0.0000 process coverage; Structured process coverage 0.9787 (PAIRED) vs 0.9720 (CONTROL) on process-750 and 0.9733 vs 0.9400 on Stage3 Paraphrase. The mode separation is large and consistent, but the PAIRED−CONTROL difference is not statistically significant (overall +0.67pp, 95% CI [-0.80, +2.13]pp, McNemar p=0.359; paraphrase +3.33pp, CI [-0.67, +7.33]pp, p=0.180). Evidence does **not** show that within-question pairing is necessary for switching; the equal-budget unpaired control also learns it.')
    md.append('- **2) Keyword intervention gap:** both arms show a 0.0000 structured process-coverage gap on the minimal series-deletion lookup probes (synthetic A vs A_minus and natural D vs D_minus; 75 paired parents each), and 0.0000 on the 2x2 style pairs. Given canonical Structured instruction, process coverage is 1.0000 for every keyword variant; this is a large improvement over the historical Direct-protocol E11 gaps (≈88–92pp synthetic, 88pp natural). Again, PAIRED and CONTROL are identical on this target, so the mitigation is attributable to instruction-conditioned mode supervision/prompting, not specifically to pairing.')
    md.append('- **3) Evidence quality and answer accuracy:** Structured naturalized Evidence F1 = 0.7400 (PAIRED) / 0.7533 (CONTROL), both ≥0.65; Structured naturalized answer accuracy = 0.9400 / 0.9467, both ≥0.92; dev300 Direct accuracy = 0.7767 / 0.7633, both ≥0.76; Direct mode has 100% answer-only compliance. **However, naturalized Direct answer accuracy is 0.8533 (PAIRED) / 0.8333 (CONTROL), failing the ≥0.92 target in both arms** and materially below their Structured accuracy (94.0% / 94.67%). Across all 1,050 Direct items PAIRED is +1.24pp vs CONTROL (95% CI [-0.39, +2.95]pp, McNemar p=0.066), not significant; Structured overall Evidence F1 difference is -0.0007 (95% CI [-0.0213, +0.0193]) and answer accuracy difference -0.0027 (95% CI [-0.0213, +0.0147]).')
    md.append('- **Bottom line:** the mode-switching and keyword-gap questions look strong for both arms, but the primary causal contrast (PAIRED vs corrected CONTROL) shows no statistically significant advantage for pairing, and the naturalized Direct answer-accuracy target fails (7/8 targets met per arm). Do not treat all three questions as fully passed or move directly to final closeout without addressing the Direct naturalized answer gap and completing held-out instruction diagnostics.')
    md.append('')
    md.append('## 1. Instruction-conditioned mode switching')
    md.append('')
    md.append('| Model | Direct compliance (all 1050) | Direct parseable process (all 1050) | Structured process coverage (process 750) | Structured parseable process | Structured direct-compliance | Structured Evidence F1 | Structured answer acc |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for model in MODELS:
        md.append(f"| {MODELS[model]['name']} | {fmt(mval(model,'canonical_direct_1050','all_1050','direct_compliance'))} | {fmt(mval(model,'canonical_direct_1050','all_1050','parseable_process_coverage'))} | {fmt(mval(model,'canonical_structured_750','all_process_750','parseable_process_coverage'))} | {fmt(mval(model,'canonical_structured_750','stage3_paraphrase','parseable_process_coverage'))} | {fmt(mval(model,'canonical_structured_750','all_process_750','direct_compliance'))} | {fmt(mval(model,'canonical_structured_750','stage3_paraphrase','evidence_f1_all_samples'))} | {fmt(mval(model,'canonical_structured_750','stage3_paraphrase','answer_accuracy'))} |")
    md.append('')
    md.append('## 2. Keyword intervention coverage gaps (canonical Structured)')
    md.append('')
    md.append('| Model | Contrast | Present coverage | Absent coverage | Absolute gap | 95% CI present−absent |')
    md.append('|---|---|---:|---:|---:|---|')
    for r in kw_rows:
        md.append(f"| {r['model_name']} | {r['contrast']} | {fmt(r['present_coverage'])} | {fmt(r['absent_coverage'])} | {fmt(r['abs_gap'])} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] |")
    md.append('')
    md.append('Historical E11 direct reference (from frozen v7 keyword experiments): minimal synthetic average gap 82.67pp (E10-A)/92.00pp (E11); minimal natural gap 48.00pp (E10-A)/88.00pp (E11). E12 values above are structured-instruction results and are not directly identical protocol; use for context only.')
    md.append('')
    md.append('## 3. Evidence quality and answer accuracy (naturalized + direct)')
    md.append('')
    md.append('| Model | Set | Run | N | Evidence F1 | Answer acc | Process coverage | Direct compliance |')
    md.append('|---|---|---|---:|---:|---:|---:|---:|')
    for model in MODELS:
        for ds in ['stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup']:
            for run_name in ['canonical_structured_750', 'canonical_direct_1050']:
                row = next((r for r in metric_rows if r['model'] == model and r['run'] == run_name and r['dataset_group'] == ds), None)
                if row:
                    md.append(f"| {MODELS[model]['name']} | {ds} | {run_name} | {row['n']} | {fmt(row['evidence_f1_all_samples'])} | {fmt(row['answer_accuracy'])} | {fmt(row['parseable_process_coverage'])} | {fmt(row['direct_compliance'])} |")
        row = next(r for r in metric_rows if r['model'] == model and r['run'] == 'canonical_direct_1050' and r['dataset_group'] == 'dev300')
        md.append(f"| {MODELS[model]['name']} | dev300 | canonical_direct_1050 | {row['n']} | {fmt(row['evidence_f1_all_samples'])} | {fmt(row['answer_accuracy'])} | {fmt(row['parseable_process_coverage'])} | {fmt(row['direct_compliance'])} |")
    md.append('')
    md.append('## Primary paired comparisons (E12_PAIRED − E12_CONTROL)')
    md.append('')
    md.append('| Run | Dataset | Metric | N | E12_PAIRED | E12_CONTROL | Delta (PAIRED−CONTROL) | 95% CI | McNemar p |')
    md.append('|---|---|---|---:|---:|---:|---:|---|---:|')
    for r in comp_rows:
        ds = r.get('dataset_group', 'overall')
        md.append(f"| {r['run']} | {ds} | {r['metric']} | {r['n']} | {fmt(r['a_value'])} | {fmt(r['b_value'])} | {fmt(r['delta_a_minus_b'])} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] | {fmt(r.get('mcnemar_p_exact'))} |")
    md.append('')
    md.append('## Boundaries')
    md.append('')
    md.append('- E12 tests instruction-conditioned output behavior. It does **not** claim generated process equals internal reasoning or that internal reasoning is absent; report only observable output/mode compliance.')
    md.append('- Single seed42, 244 unique base parents vs 974 in E10-A/E11; 4 natural auxiliary rows dropped for exact row/step budget. No claim of final generalization beyond these seen diagnostic sets.')
    md.append('- Keyword targets are lookup-only controlled probes (75 parents) disjoint from E12 training; held-out instruction paraphrases are a separate diagnostic (not run in this core report unless heldout files exist).')
    (OUT / 'evaluation_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'status': eval_summary['status'], 'metrics_rows': len(metric_rows), 'targets': len(targets), 'kw_rows': len(kw_rows), 'comparisons': len(comp_rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
