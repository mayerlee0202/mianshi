#!/usr/bin/env python3
"""Stage-3 Phase C paired evaluation: 600 predictions (2 models x original/paraphrase x 150)."""
import csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path('/mnt/hdd/lhy/mianshi')
V6 = ROOT / 'v6'
FINAL = V6 / 'data/e10_stage3/final'
OUT = V6 / 'reports/e10_stage3/paired_eval'
S1 = V6 / 'reports/e10_stage1_eval'
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(V6 / 'scripts')); sys.path.insert(0, str(ROOT / 'v5/d6'))
from e10_stage3_metrics import score_raw_item
from e10_prompts import build_direct_prompt

MODELS = {
    'E10_A': {'job': 'e10a', 'name': 'E10-A-432', 'adapter': 'v6/runs/full_e10_a_s42/checkpoint-432'},
    'E10_B': {'job': 'e10b', 'name': 'E10-B-432', 'adapter': 'v6/runs/full_e10_b_s42/checkpoint-432'},
}
VARIANTS = ['original', 'paraphrase']
BOOT_B = 10000
BOOT_SEED = 42
BASE_MODEL = '/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct'
DIRECT_SUFFIX = 'Answer the question using the chart.'
SENS_EXCLUDE = {'S3P011', 'S3P080'}

METRIC_SPECS = [
    ('answer_accuracy', 'binary'),
    ('evidence_coverage', 'binary'),
    ('expression_coverage', 'binary'),
    ('evidence_expression_answer_coverage', 'binary'),
    ('plan_coverage', 'binary'),
    ('plan_accuracy_all_n', 'binary'),
    ('plan_accuracy_valid_plan', 'binary'),
    ('evidence_f1_all_samples', 'continuous'),
    ('evidence_f1_valid_output', 'continuous'),
    ('expression_exact_accuracy_all_n', 'binary'),
    ('expression_exact_accuracy_valid_output', 'binary'),
    ('process_fidelity', 'binary'),
    ('plan_aware_process_fidelity', 'binary'),
    ('plan_action_conflict_rate_all_n', 'binary'),
    ('plan_action_conflict_rate_judgeable', 'binary'),
    ('strict_format_rate', 'binary'),
    ('plan_evidence_expression_answer_coverage', 'binary'),
    ('unit_accuracy', 'binary'),
    ('avg_generated_tokens', 'continuous'),
    ('avg_inference_latency_ms', 'continuous'),
]
PAIRED_METRICS = [
    ('answer_accuracy', 'binary'),
    ('evidence_expression_answer_coverage', 'binary'),
    ('evidence_f1_all_samples', 'continuous'),
    ('process_fidelity', 'binary'),
    ('plan_coverage', 'binary'),
    ('plan_aware_process_fidelity', 'binary'),
    ('evidence_coverage', 'binary'),
    ('expression_coverage', 'binary'),
    ('expression_exact_accuracy_all_n', 'binary'),
    ('plan_accuracy_all_n', 'binary'),
    ('plan_action_conflict_rate_all_n', 'binary'),
    ('strict_format_rate', 'binary'),
    ('plan_evidence_expression_answer_coverage', 'binary'),
    ('unit_accuracy', 'binary'),
]
PRIMARY_METRIC = 'evidence_expression_answer_coverage'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(str(s).encode('utf-8')).hexdigest()


def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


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
            w.writerow({k: (('' if r.get(k) is None else r.get(k))) for k in fields})


def rate(num, den):
    return {'numerator': int(num), 'denominator': int(den), 'value': (float(num) / den if den else None)}


def mean(vals):
    vals = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(vals) / len(vals) if vals else None


def round_or_none(x, nd=6):
    if x is None: return None
    if isinstance(x, (bool, int, str)): return x
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)): return None
    return round(float(x), nd)


def metric_summary(items):
    items = list(items)
    n = len(items)
    exa = [bool(x['coverage']['evidence_expression_answer']) for x in items]
    pexa = [bool(x['coverage']['plan_evidence_expression_answer']) for x in items]
    valid_ev = [x for x in items if x.get('evidence_parse_valid') is True]
    valid_expr = [x for x in items if x.get('expression_valid') is True]
    valid_plan = [x for x in items if x.get('plan_valid') is True]
    judgeable = [x for x in items if x.get('plan_action_judgeable') is True]
    gold_proc = [x for x in items if x.get('original_process_fidelity') is not None]
    plan_correct = [x for x in items if x.get('plan_valid') and x.get('plan_label') == x.get('task_type')]
    plan_correct_valid = [x for x in valid_plan if x.get('plan_label') == x.get('task_type')]
    def r(field, rows=None, pred=None):
        rows = items if rows is None else rows
        if pred is None:
            num = sum(1 for x in rows if x.get(field) is True)
        else:
            num = sum(1 for x in rows if pred(x))
        return rate(num, len(rows))['value']
    return {
        'n': n,
        'n_evidence_valid': len(valid_ev), 'n_expression_valid': len(valid_expr),
        'n_valid_plan': len(valid_plan), 'n_judgeable': len(judgeable), 'n_gold_process': len(gold_proc),
        'answer_accuracy': r('answer_correct'), 'answer_correct_n': sum(1 for x in items if x.get('answer_correct') is True),
        'evidence_coverage': rate(len(valid_ev), n)['value'], 'evidence_valid_n': len(valid_ev),
        'expression_coverage': rate(len(valid_expr), n)['value'], 'expression_valid_n': len(valid_expr),
        'evidence_expression_answer_coverage': rate(sum(exa), n)['value'], 'exa_n': sum(exa),
        'plan_coverage': rate(len(valid_plan), n)['value'], 'plan_valid_n': len(valid_plan),
        'plan_accuracy_all_n': rate(len(plan_correct), n)['value'],
        'plan_accuracy_valid_plan': rate(len(plan_correct_valid), len(valid_plan))['value'],
        'plan_correct_n': len(plan_correct),
        'evidence_f1_all_samples': mean([x.get('evidence_f1') if x.get('evidence_f1') is not None else 0.0 for x in items]),
        'evidence_f1_valid_output': mean([x.get('evidence_f1') for x in valid_ev]),
        'expression_exact_accuracy_all_n': r('expression_exact_correct'),
        'expression_exact_correct_n': sum(1 for x in items if x.get('expression_exact_correct') is True),
        'expression_exact_accuracy_valid_output': r('expression_exact_correct', valid_expr),
        'process_fidelity': r('original_process_fidelity', gold_proc),
        'process_fidelity_n_correct': sum(1 for x in gold_proc if x.get('original_process_fidelity') is True),
        'plan_aware_process_fidelity': r('plan_aware_process_fidelity', gold_proc),
        'plan_aware_process_fidelity_n_correct': sum(1 for x in gold_proc if x.get('plan_aware_process_fidelity') is True),
        'plan_action_conflict_rate_all_n': r('plan_action_conflict'),
        'plan_action_conflict_rate_judgeable': r('plan_action_conflict', judgeable),
        'conflict_n': sum(1 for x in items if x.get('plan_action_conflict') is True),
        'plan_action_judgeable_coverage': rate(len(judgeable), n)['value'],
        'plan_evidence_expression_answer_coverage': rate(sum(pexa), n)['value'],
        'plan_evidence_expression_answer_n': sum(pexa),
        'strict_format_rate': r('strict_format_valid'), 'strict_format_n': sum(1 for x in items if x.get('strict_format_valid') is True),
        'unit_accuracy': r('unit_correct'),
        'avg_generated_tokens': mean([x.get('output_tokens') for x in items]),
        'avg_inference_latency_ms': mean([x.get('latency_ms') for x in items]),
    }


def metric_long_rows(model, variant, group, items):
    m = metric_summary(items)
    rows = []
    for name, mtype in METRIC_SPECS:
        val = m.get(name)
        num = None; den = None
        if name in ('answer_accuracy',): num, den = m['answer_correct_n'], m['n']
        elif name == 'evidence_coverage': num, den = m['evidence_valid_n'], m['n']
        elif name == 'expression_coverage': num, den = m['expression_valid_n'], m['n']
        elif name == 'evidence_expression_answer_coverage': num, den = m['exa_n'], m['n']
        elif name == 'plan_coverage': num, den = m['plan_valid_n'], m['n']
        elif name == 'plan_accuracy_all_n': num, den = m['plan_correct_n'], m['n']
        elif name == 'plan_accuracy_valid_plan': num, den = m['plan_correct_n'], m['n_valid_plan']
        elif name == 'expression_exact_accuracy_all_n': num, den = m['expression_exact_correct_n'], m['n']
        elif name == 'expression_exact_accuracy_valid_output': num, den = sum(1 for x in items if x.get('expression_valid') and x.get('expression_exact_correct') is True), m['n_expression_valid']
        elif name == 'process_fidelity': num, den = m['process_fidelity_n_correct'], m['n_gold_process']
        elif name == 'plan_aware_process_fidelity': num, den = m['plan_aware_process_fidelity_n_correct'], m['n_gold_process']
        elif name == 'plan_action_conflict_rate_all_n': num, den = m['conflict_n'], m['n']
        elif name == 'plan_action_conflict_rate_judgeable': num, den = m['conflict_n'], m['n_judgeable']
        elif name == 'strict_format_rate': num, den = m['strict_format_n'], m['n']
        elif name == 'plan_evidence_expression_answer_coverage': num, den = m['plan_evidence_expression_answer_n'], m['n']
        elif name == 'unit_accuracy': num, den = sum(1 for x in items if x.get('unit_correct') is True), m['n']
        else:
            num = den = None
        rows.append({'model': model, 'variant': variant, 'group': group, 'n': len(items), 'metric': name,
                     'metric_type': mtype, 'numerator': num, 'denominator': den, 'value': round_or_none(val)})
    return rows


def item_values(items_by_pair, pair_ids, metric):
    vals = []
    for pid in pair_ids:
        x = items_by_pair[pid]
        if metric == 'answer_accuracy': v = float(bool(x.get('answer_correct')))
        elif metric == 'evidence_coverage': v = float(bool(x.get('evidence_parse_valid')))
        elif metric == 'expression_coverage': v = float(bool(x.get('expression_valid')))
        elif metric == 'evidence_expression_answer_coverage': v = float(bool(x['coverage']['evidence_expression_answer']))
        elif metric == 'plan_coverage': v = float(bool(x.get('plan_valid')))
        elif metric == 'plan_accuracy_all_n': v = float(bool(x.get('plan_valid') and x.get('plan_label') == x.get('task_type')))
        elif metric == 'evidence_f1_all_samples': v = float(x.get('evidence_f1') if x.get('evidence_f1') is not None else 0.0)
        elif metric == 'expression_exact_accuracy_all_n': v = float(bool(x.get('expression_exact_correct')))
        elif metric == 'process_fidelity': v = float(bool(x.get('original_process_fidelity')))
        elif metric == 'plan_aware_process_fidelity': v = float(bool(x.get('plan_aware_process_fidelity')))
        elif metric == 'plan_action_conflict_rate_all_n': v = float(bool(x.get('plan_action_conflict')))
        elif metric == 'strict_format_rate': v = float(bool(x.get('strict_format_valid')))
        elif metric == 'plan_evidence_expression_answer_coverage': v = float(bool(x['coverage']['plan_evidence_expression_answer']))
        elif metric == 'unit_accuracy': v = float(bool(x.get('unit_correct')))
        else: raise KeyError(metric)
        vals.append(v)
    return np.asarray(vals, dtype=float)


def cluster_bootstrap_diff(diffs, parents, B=BOOT_B, seed=BOOT_SEED):
    diffs = np.asarray(diffs, dtype=float)
    cl = defaultdict(list)
    for i, p in enumerate(parents):
        cl[p].append(i)
    clusters = list(cl.values())
    k = len(clusters)
    sums = np.array([diffs[idx].sum() for idx in clusters], dtype=float)
    ns = np.array([len(idx) for idx in clusters], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    vals = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
    return {'delta': float(diffs.mean()) if len(diffs) else None,
            'ci95_low': float(np.percentile(vals, 2.5)) if len(diffs) else None,
            'ci95_high': float(np.percentile(vals, 97.5)) if len(diffs) else None,
            'n_clusters': k, 'B': B, 'seed': seed}


def mcnemar_exact(a, b):
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    corrected = int(np.sum((~a) & b)); degraded = int(np.sum(a & (~b)))
    disc = corrected + degraded
    p = float(binomtest(corrected, disc, 0.5, alternative='two-sided').pvalue) if disc else 1.0
    stat = float((abs(corrected - degraded) - 1) ** 2 / disc) if disc else 0.0
    return {'corrected': corrected, 'degraded': degraded, 'both_true': int(np.sum(a & b)),
            'both_false': int(np.sum((~a) & (~b))), 'discordant': disc,
            'mcnemar_statistic': stat, 'mcnemar_p_exact': p}


def holm_adjust(pvals):
    indexed = sorted(enumerate(pvals), key=lambda t: (t[1] if t[1] is not None else 1.0))
    m = len(indexed); out = [None] * m; prev = 0.0
    for rank, (idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        prev = max(prev, adj)
        out[idx] = prev
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'predictions').mkdir(parents=True, exist_ok=True)
    final = load_jsonl(FINAL / 'paired_eval_150.jsonl')
    final_by = {r['pair_id']: r for r in final}
    pair_ids = [r['pair_id'] for r in final]
    parents = [r['parent_chart_id'] for r in final]
    order = {p: i for i, p in enumerate(pair_ids)}
    lexical = {r['pair_id']: r for r in csv.DictReader(open(ROOT / 'v6/reports/e10_stage3/final_data_audit/lexical_by_pair.csv', encoding='utf-8'))}
    reuse = json.loads((OUT / 'reuse_validation.json').read_text())
    smoke = json.loads((OUT / 'smoke_validation.json').read_text())

    all_items = {}
    pred_manifest = {}
    for model, mi in MODELS.items():
        for variant in VARIANTS:
            if variant == 'original':
                src_by = {}
                for ds_key in ['h_lookup', 'h_full']:
                    src_path = S1 / 'predictions' / model / f'{ds_key}_direct.jsonl'
                    for p in load_jsonl(src_path):
                        src_by[p['id']] = (p, src_path, ds_key)
                src_map = {}; file_hashes = {}
                for r in final:
                    p, src_path, ds_key = src_by[r['original_id']]
                    src_map[r['pair_id']] = (p, src_path, ds_key)
                    file_hashes[str(src_path.relative_to(ROOT))] = sha(src_path)
                items = []
                out_rows = []
                for r in final:
                    p, src_path, ds_key = src_map[r['pair_id']]
                    question = r['original_question']
                    prompt = build_direct_prompt({'question': question})
                    if p.get('question') != question or p.get('image') != r['image'] or str(p.get('gold')) != str(r['gold_answer']):
                        raise ValueError(f'reuse mismatch {model} {r["pair_id"]}')
                    if p.get('prompt_sha256') != sha_text(prompt):
                        raise ValueError(f'reuse prompt sha mismatch {model} {r["pair_id"]}')
                    raw = p.get('raw_output') or ''
                    rec = {'id': r['pair_id'], 'question': question, 'answer': r['gold_answer'], 'evidence': r['gold_evidence'], 'expression': r['gold_expression'], '_task_label': r['task_type']}
                    scored = score_raw_item(rec, raw, 'D2_training_prompt')
                    item = {
                        'model': model, 'model_name': mi['name'], 'variant': variant, 'pair_id': r['pair_id'], 'original_id': r['original_id'],
                        'parent_chart_id': r['parent_chart_id'], 'image': r['image'], 'chart_type': r['chart_type'], 'task_type': r['task_type'],
                        'operation': r['operation'], 'template_family': r['template_family'], 'question': question,
                        'gold_answer': r['gold_answer'], 'gold_evidence': r['gold_evidence'], 'gold_expression': r['gold_expression'],
                        'prompt': prompt, 'prompt_sha256': sha_text(prompt), 'raw_output': raw,
                        'output_tokens': p.get('output_tokens'), 'latency_ms': p.get('latency_ms'), 'preprocess_ms': p.get('preprocess_ms'),
                        'input_tokens': p.get('input_tokens'), 'image_tokens': p.get('image_tokens'), 'truncated': p.get('truncated'), 'error': p.get('error'),
                        'source_type': 'reused_stage1_direct', 'source_prediction_id': p.get('id'), 'source_file': str(src_path.relative_to(ROOT)),
                        'source_file_sha256': sha(src_path), 'review_status': r['review_status'], 'sensitivity_eligible': r['sensitivity_eligible'],
                        **scored,
                        'evidence_expression_answer_coverage': scored['coverage']['evidence_expression_answer'],
                        'plan_evidence_expression_answer_coverage': scored['coverage']['plan_evidence_expression_answer'],
                        'plan_correct': bool(scored['plan_valid'] and scored['plan_label'] == r['task_type']),
                    }
                    lex = lexical[r['pair_id']]
                    item.update({'lexical_final_jaccard': float(lex['final_jaccard']), 'lexical_char_edit_sim': float(lex['final_char_edit_sim']),
                                 'lexical_token_edit_sim': float(lex['final_token_edit_sim']), 'original_words': int(lex['orig_words']),
                                 'final_words': int(lex['final_words']), 'length_delta_words': int(lex['final_words']) - int(lex['orig_words'])})
                    items.append(item); out_rows.append(item)
                pred_path = OUT / 'predictions' / f'{model}_original.jsonl'
                write_jsonl(pred_path, out_rows)
                pred_manifest[f'{model}_original'] = {'path': str(pred_path.relative_to(ROOT)), 'sha256': sha(pred_path), 'n': len(out_rows), 'source': 'reused_stage1_direct', 'source_files_sha256': file_hashes}
            else:
                src_path = V6 / 'runs/e10_stage3_eval' / f'{mi["job"]}_paraphrase/predictions.jsonl'
                preds = {p['id']: p for p in load_jsonl(src_path)}
                rc_path = src_path.parent / 'run_config.json'
                rc = json.loads(rc_path.read_text())
                if rc.get('manifest_sha256') != sha(OUT / 'manifests/paraphrase_150_direct.jsonl'):
                    raise ValueError('paraphrase manifest hash mismatch')
                if rc.get('adapter_sha256') != reuse['models'][model]['adapter_sha256']:
                    raise ValueError('paraphrase adapter hash mismatch')
                if rc.get('max_new_tokens') != 512 or rc.get('do_sample') is not False or rc.get('attn_implementation') != 'sdpa' or rc.get('image_max_pixels') != 16777216 or rc.get('image_min_pixels') != 65536 or rc.get('record_prompt') is not True:
                    raise ValueError('paraphrase config mismatch')
                if set(preds) != set(pair_ids):
                    raise ValueError(f'paraphrase ids mismatch {model}')
                items = []; out_rows = []
                for r in final:
                    p = preds[r['pair_id']]
                    question = r['final_paraphrase']
                    prompt = build_direct_prompt({'question': question})
                    if p.get('question') != question or p.get('image') != r['image'] or str(p.get('gold')) != str(r['gold_answer']):
                        raise ValueError(f'paraphrase row mismatch {model} {r["pair_id"]}')
                    raw = p.get('raw_output') or ''
                    rec = {'id': r['pair_id'], 'question': question, 'answer': r['gold_answer'], 'evidence': r['gold_evidence'], 'expression': r['gold_expression'], '_task_label': r['task_type']}
                    scored = score_raw_item(rec, raw, 'D2_training_prompt')
                    item = {
                        'model': model, 'model_name': mi['name'], 'variant': variant, 'pair_id': r['pair_id'], 'original_id': r['original_id'],
                        'parent_chart_id': r['parent_chart_id'], 'image': r['image'], 'chart_type': r['chart_type'], 'task_type': r['task_type'],
                        'operation': r['operation'], 'template_family': r['template_family'], 'question': question,
                        'gold_answer': r['gold_answer'], 'gold_evidence': r['gold_evidence'], 'gold_expression': r['gold_expression'],
                        'prompt': prompt, 'prompt_sha256': sha_text(prompt), 'raw_output': raw,
                        'output_tokens': p.get('output_tokens'), 'latency_ms': p.get('latency_ms'), 'preprocess_ms': p.get('preprocess_ms'),
                        'input_tokens': p.get('input_tokens'), 'image_tokens': p.get('image_tokens'), 'truncated': p.get('truncated'), 'error': p.get('error'),
                        'source_type': 'fresh_stage3_paraphrase', 'source_prediction_id': p.get('id'), 'source_file': str(src_path.relative_to(ROOT)),
                        'source_file_sha256': sha(src_path), 'review_status': r['review_status'], 'sensitivity_eligible': r['sensitivity_eligible'],
                        **scored,
                        'evidence_expression_answer_coverage': scored['coverage']['evidence_expression_answer'],
                        'plan_evidence_expression_answer_coverage': scored['coverage']['plan_evidence_expression_answer'],
                        'plan_correct': bool(scored['plan_valid'] and scored['plan_label'] == r['task_type']),
                    }
                    lex = lexical[r['pair_id']]
                    item.update({'lexical_final_jaccard': float(lex['final_jaccard']), 'lexical_char_edit_sim': float(lex['final_char_edit_sim']),
                                 'lexical_token_edit_sim': float(lex['final_token_edit_sim']), 'original_words': int(lex['orig_words']),
                                 'final_words': int(lex['final_words']), 'length_delta_words': int(lex['final_words']) - int(lex['orig_words'])})
                    items.append(item); out_rows.append(item)
                pred_path = OUT / 'predictions' / f'{model}_paraphrase.jsonl'
                write_jsonl(pred_path, out_rows)
                pred_manifest[f'{model}_paraphrase'] = {'path': str(pred_path.relative_to(ROOT)), 'sha256': sha(pred_path), 'n': len(out_rows),
                                                        'source': 'fresh_stage3_paraphrase', 'source_prediction_file': str(src_path.relative_to(ROOT)),
                                                        'source_prediction_sha256': sha(src_path), 'run_config': str(rc_path.relative_to(ROOT)), 'run_config_sha256': sha(rc_path),
                                                        'manifest_sha256': rc.get('manifest_sha256'), 'adapter_sha256': rc.get('adapter_sha256')}
            all_items[(model, variant)] = {x['pair_id']: x for x in items}
    if len(all_items) != 4 or sum(len(v) for v in all_items.values()) != 600:
        raise ValueError('prediction matrix count')

    # metrics wide and long
    metrics_rows = []
    long_rows = []
    for model in MODELS:
        for variant in VARIANTS:
            items = [all_items[(model, variant)][p] for p in pair_ids]
            m = metric_summary(items)
            row = {'model': model, 'model_name': MODELS[model]['name'], 'variant': variant, 'n': m['n']}
            row.update({k: round_or_none(v) for k, v in m.items() if k != 'n'})
            metrics_rows.append(row)
            long_rows += metric_long_rows(model, variant, 'Overall_150', items)
    METRIC_FIELDS = ['model', 'model_name', 'variant', 'n', 'n_evidence_valid', 'n_expression_valid', 'n_valid_plan', 'n_judgeable', 'n_gold_process',
                     'answer_accuracy', 'answer_correct_n', 'evidence_coverage', 'evidence_valid_n', 'expression_coverage', 'expression_valid_n',
                     'evidence_expression_answer_coverage', 'exa_n', 'plan_coverage', 'plan_valid_n', 'plan_accuracy_all_n', 'plan_accuracy_valid_plan',
                     'plan_correct_n', 'evidence_f1_all_samples', 'evidence_f1_valid_output', 'expression_exact_accuracy_all_n', 'expression_exact_correct_n',
                     'expression_exact_accuracy_valid_output', 'process_fidelity', 'process_fidelity_n_correct', 'plan_aware_process_fidelity',
                     'plan_aware_process_fidelity_n_correct', 'plan_action_conflict_rate_all_n', 'plan_action_conflict_rate_judgeable', 'conflict_n',
                     'plan_action_judgeable_coverage', 'plan_evidence_expression_answer_coverage', 'plan_evidence_expression_answer_n',
                     'strict_format_rate', 'strict_format_n', 'unit_accuracy', 'avg_generated_tokens', 'avg_inference_latency_ms']
    write_csv(OUT / 'metrics.csv', metrics_rows, METRIC_FIELDS)

    # subgroups
    design = {'Overall_150': len(final), 'Lookup_75': 75, 'Calculate_75': 75, 'Difference_19': len([r for r in final if r['operation'] == 'difference']),
              'Sum_19': len([r for r in final if r['operation'] == 'sum']), 'Average_19': len([r for r in final if r['operation'] == 'average']),
              'Ratio_18': len([r for r in final if r['operation'] == 'ratio']), 'Bar': len([r for r in final if r['chart_type'] == 'bar']),
              'Line': len([r for r in final if r['chart_type'] == 'line']), 'Pie': len([r for r in final if r['chart_type'] == 'pie']),
              'Sensitivity_148': 148}
    group_preds = {
        'Overall_150': lambda r: True, 'Lookup_75': lambda r: r['task_type'] == 'lookup', 'Calculate_75': lambda r: r['task_type'] == 'calculate',
        'Difference_19': lambda r: r['operation'] == 'difference', 'Sum_19': lambda r: r['operation'] == 'sum',
        'Average_19': lambda r: r['operation'] == 'average', 'Ratio_18': lambda r: r['operation'] == 'ratio',
        'Bar': lambda r: r['chart_type'] == 'bar', 'Line': lambda r: r['chart_type'] == 'line', 'Pie': lambda r: r['chart_type'] == 'pie',
        'Sensitivity_148': lambda r: r['sensitivity_eligible'] is True,
    }
    subgroup_rows = []
    for model in MODELS:
        for variant in VARIANTS:
            for gname, pred in group_preds.items():
                ids = [r['pair_id'] for r in final if pred(r)]
                items = [all_items[(model, variant)][p] for p in ids]
                subgroup_rows += metric_long_rows(model, variant, gname, items)
    write_csv(OUT / 'subgroup_metrics.csv', subgroup_rows, ['model', 'variant', 'group', 'n', 'metric', 'metric_type', 'numerator', 'denominator', 'value'])

    # paired comparisons 150 and 148
    paired_rows = []
    for model in MODELS:
        for scope_name, scope_ids in [('150', pair_ids), ('148', [p for p in pair_ids if final_by[p]['sensitivity_eligible']])]:
            scope_parents = [final_by[p]['parent_chart_id'] for p in scope_ids]
            for metric, mtype in PAIRED_METRICS:
                a = item_values(all_items[(model, 'original')], scope_ids, metric)
                b = item_values(all_items[(model, 'paraphrase')], scope_ids, metric)
                bs = cluster_bootstrap_diff(b - a, scope_parents)
                row = {'model': model, 'scope': scope_name, 'metric': metric, 'metric_type': mtype, 'n': len(scope_ids),
                       'original_value': round_or_none(float(a.mean())), 'paraphrase_value': round_or_none(float(b.mean())),
                       'delta_paraphrase_minus_original': round_or_none(bs['delta']), 'ci95_low': round_or_none(bs['ci95_low']),
                       'ci95_high': round_or_none(bs['ci95_high']), 'bootstrap_B': BOOT_B, 'bootstrap_seed': BOOT_SEED,
                       'n_clusters': bs['n_clusters'], 'cluster_unit': 'parent_chart_id', 'bootstrap_method': 'paired_cluster_bootstrap_percentile_95'}
                if mtype == 'binary':
                    mc = mcnemar_exact(a, b)
                    row.update(mc)
                else:
                    row.update({'corrected': None, 'degraded': None, 'both_true': None, 'both_false': None, 'discordant': None,
                                'mcnemar_statistic': None, 'mcnemar_p_exact': None})
                row['primary_test_150'] = bool(scope_name == '150' and metric == PRIMARY_METRIC)
                row['primary_test_sensitivity_148'] = bool(scope_name == '148' and metric == PRIMARY_METRIC)
                row['holm_p_within_scope_primary'] = None
                row['holm_p_primary_150'] = None
                paired_rows.append(row)
    # Holm within each scope for the two pre-specified primary tests (E10-A and E10-B E+X+A)
    for scope_name in ['150', '148']:
        prim = [r for r in paired_rows if r['scope'] == scope_name and r['metric'] == PRIMARY_METRIC and r['model'] in ('E10_A', 'E10_B')]
        ps = [r['mcnemar_p_exact'] for r in prim]
        adjs = holm_adjust(ps)
        for r, adj in zip(prim, adjs):
            r['holm_p_within_scope_primary'] = adj
            if scope_name == '150':
                r['holm_p_primary_150'] = adj
    paired_fields = list(paired_rows[0].keys())
    write_csv(OUT / 'paired_comparison.csv', paired_rows, paired_fields)
    sens148_rows = [r for r in paired_rows if r['scope'] == '148']
    write_csv(OUT / 'sensitivity_148.csv', sens148_rows, paired_fields)

    # bootstrap_results: paired CIs + cross-model difference-in-differences
    boot_rows = []
    for r in paired_rows:
        boot_rows.append({'comparison_type': 'paired_within_model', 'model': r['model'], 'scope': r['scope'], 'metric': r['metric'],
                          'metric_type': r['metric_type'], 'n': r['n'], 'n_clusters': r['n_clusters'], 'bootstrap_B': BOOT_B,
                          'bootstrap_seed': BOOT_SEED, 'cluster_unit': 'parent_chart_id',
                          'original_value': r['original_value'], 'paraphrase_value': r['paraphrase_value'],
                          'delta_or_did': r['delta_paraphrase_minus_original'], 'ci95_low': r['ci95_low'], 'ci95_high': r['ci95_high'],
                          'delta_e10a': None, 'delta_e10b': None, 'note': 'delta = paraphrase - original'})
    common_did_metrics = ['answer_accuracy', 'evidence_expression_answer_coverage', 'evidence_f1_all_samples', 'process_fidelity',
                          'evidence_coverage', 'expression_coverage', 'expression_exact_accuracy_all_n', 'strict_format_rate', 'unit_accuracy',
                          'plan_coverage', 'plan_aware_process_fidelity', 'plan_accuracy_all_n', 'plan_action_conflict_rate_all_n']
    for scope_name, scope_ids in [('150', pair_ids), ('148', [p for p in pair_ids if final_by[p]['sensitivity_eligible']])]:
        scope_parents = [final_by[p]['parent_chart_id'] for p in scope_ids]
        for metric, mtype in PAIRED_METRICS:
            if metric not in common_did_metrics: continue
            a_orig = item_values(all_items[('E10_A', 'original')], scope_ids, metric)
            a_para = item_values(all_items[('E10_A', 'paraphrase')], scope_ids, metric)
            b_orig = item_values(all_items[('E10_B', 'original')], scope_ids, metric)
            b_para = item_values(all_items[('E10_B', 'paraphrase')], scope_ids, metric)
            d_a = a_para - a_orig; d_b = b_para - b_orig
            did = d_b - d_a
            bs = cluster_bootstrap_diff(did, scope_parents)
            boot_rows.append({'comparison_type': 'cross_model_difference_in_differences', 'model': 'E10_B_minus_E10_A', 'scope': scope_name,
                              'metric': metric, 'metric_type': mtype, 'n': len(scope_ids), 'n_clusters': bs['n_clusters'],
                              'bootstrap_B': BOOT_B, 'bootstrap_seed': BOOT_SEED, 'cluster_unit': 'parent_chart_id',
                              'original_value': None, 'paraphrase_value': None, 'delta_or_did': round_or_none(bs['delta']),
                              'ci95_low': round_or_none(bs['ci95_low']), 'ci95_high': round_or_none(bs['ci95_high']),
                              'delta_e10a': round_or_none(float(d_a.mean())), 'delta_e10b': round_or_none(float(d_b.mean())),
                              'note': '(E10-B paraphrase-E10-B original) - (E10-A paraphrase-E10-A original); same parent clusters; descriptive'})
    write_csv(OUT / 'bootstrap_results.csv', boot_rows)

    # process transitions
    process_rows = []
    for model in MODELS:
        o = all_items[(model, 'original')]; p = all_items[(model, 'paraphrase')]
        domains = [
            ('process_coverage_E+X+A', lambda x: bool(x['coverage']['evidence_expression_answer']),
             [('both_have_process', lambda a, b: a & b), ('original_has_paraphrase_no', lambda a, b: a & (~b)),
              ('original_no_paraphrase_has', lambda a, b: (~a) & b), ('both_no_process', lambda a, b: (~a) & (~b))]),
            ('process_fidelity', lambda x: bool(x.get('original_process_fidelity')),
             [('both_correct', lambda a, b: a & b), ('original_correct_paraphrase_wrong', lambda a, b: a & (~b)),
              ('original_wrong_paraphrase_correct', lambda a, b: (~a) & b), ('both_wrong', lambda a, b: (~a) & (~b))]),
            ('answer_accuracy', lambda x: bool(x.get('answer_correct')),
             [('both_correct', lambda a, b: a & b), ('original_correct_paraphrase_wrong', lambda a, b: a & (~b)),
              ('original_wrong_paraphrase_correct', lambda a, b: (~a) & b), ('both_wrong', lambda a, b: (~a) & (~b))]),
        ]
        for domain, getter, cat_defs in domains:
            a = np.array([getter(o[i]) for i in pair_ids], dtype=bool)
            b = np.array([getter(p[i]) for i in pair_ids], dtype=bool)
            for cat, mask_fn in cat_defs:
                cnt = int(mask_fn(a, b).sum())
                process_rows.append({'model': model, 'domain': domain, 'category': cat, 'count': cnt, 'denominator': len(pair_ids), 'rate': round(cnt / len(pair_ids), 6)})
    write_csv(OUT / 'process_transition.csv', process_rows, ['model', 'domain', 'category', 'count', 'denominator', 'rate'])

    # plan transitions
    def plan_state(x):
        if x.get('plan_valid'):
            return 'correct' if x.get('plan_correct') else 'wrong'
        return 'missing' if x.get('plan_state') == 'missing' else 'invalid'
    plan_rows = []
    for model in MODELS:
        o = all_items[(model, 'original')]; p = all_items[(model, 'paraphrase')]
        pairs = [(plan_state(o[i]), plan_state(p[i])) for i in pair_ids]
        oc = Counter(a for a, b in pairs); pc = Counter(a for a, b in pairs)
        named = [('correct_to_correct', ('correct', 'correct')), ('correct_to_wrong', ('correct', 'wrong')),
                 ('correct_to_missing', ('correct', 'missing')), ('wrong_to_correct', ('wrong', 'correct')),
                 ('missing_to_correct', ('missing', 'correct'))]
        used = 0
        for label, pair in named:
            cnt = sum(1 for x in pairs if x == pair); used += cnt
            plan_rows.append({'model': model, 'transition': label, 'original_state': pair[0], 'paraphrase_state': pair[1],
                              'count': cnt, 'denominator': len(pair_ids), 'rate': round(cnt / len(pair_ids), 6),
                              'original_state_distribution': json.dumps(dict(oc), ensure_ascii=False),
                              'paraphrase_state_distribution': json.dumps(dict(pc), ensure_ascii=False)})
        other = len(pairs) - used
        plan_rows.append({'model': model, 'transition': 'other', 'original_state': 'other_combo', 'paraphrase_state': 'other_combo',
                          'count': other, 'denominator': len(pair_ids), 'rate': round(other / len(pair_ids), 6),
                          'original_state_distribution': json.dumps(dict(oc), ensure_ascii=False),
                          'paraphrase_state_distribution': json.dumps(dict(pc), ensure_ascii=False)})
    write_csv(OUT / 'plan_transition.csv', plan_rows, ['model', 'transition', 'original_state', 'paraphrase_state', 'count', 'denominator', 'rate', 'original_state_distribution', 'paraphrase_state_distribution'])

    # behavior cross analysis A-F
    cross_rows = []
    case_data = []
    for model in MODELS:
        o = all_items[(model, 'original')]; p = all_items[(model, 'paraphrase')]
        den_rows = {}
        for i in pair_ids:
            x = o[i]; y = p[i]
            has_o = bool(x['coverage']['evidence_expression_answer']); has_p = bool(y['coverage']['evidence_expression_answer'])
            ev_o = x.get('evidence_correct') is True; ev_p = y.get('evidence_correct') is True
            ex_o = x.get('expression_exact_correct') is True; ex_p = y.get('expression_exact_correct') is True
            ans_o = x.get('answer_correct') is True; ans_p = y.get('answer_correct') is True
            pf_o = x.get('original_process_fidelity') is True; pf_p = y.get('original_process_fidelity') is True
            plan_o = bool(x.get('plan_correct')); plan_p_correct = bool(y.get('plan_correct'))
            plan_p_wrong = bool(y.get('plan_valid') and not y.get('plan_correct'))
            den_rows[i] = {'has_o': has_o, 'has_p': has_p, 'ev_o': ev_o, 'ev_p': ev_p, 'ex_o': ex_o, 'ex_p': ex_p,
                           'ans_o': ans_o, 'ans_p': ans_p, 'pf_o': pf_o, 'pf_p': pf_p, 'plan_o': plan_o,
                           'plan_p_correct': plan_p_correct, 'plan_p_wrong': plan_p_wrong}
        cases = [
            ('A', 'original has process, paraphrase no process, both answers correct',
             lambda d: d['has_o'] and not d['has_p'] and d['ans_o'] and d['ans_p'],
             lambda d: d['has_o'] and not d['has_p'], 'original_has_process_and_paraphrase_no_process'),
            ('B', 'original has process, paraphrase no process, answer correct -> wrong',
             lambda d: d['has_o'] and not d['has_p'] and d['ans_o'] and not d['ans_p'],
             lambda d: d['has_o'] and not d['has_p'], 'original_has_process_and_paraphrase_no_process'),
            ('C', 'both have process, Evidence correct -> wrong',
             lambda d: d['has_o'] and d['has_p'] and d['ev_o'] and not d['ev_p'],
             lambda d: d['has_o'] and d['has_p'], 'both_have_process'),
            ('D', 'Evidence remains correct, Expression correct -> wrong',
             lambda d: d['ev_o'] and d['ev_p'] and d['ex_o'] and not d['ex_p'],
             lambda d: d['ev_o'] and d['ev_p'], 'Evidence_correct_in_both'),
            ('E', 'Plan correct -> wrong, final answer remains correct both sides',
             lambda d: d['plan_o'] and d['plan_p_wrong'] and d['ans_o'] and d['ans_p'],
             lambda d: d['plan_o'], 'original_Plan_correct'),
            ('F', 'both original and paraphrase processes correct',
             lambda d: d['pf_o'] and d['pf_p'],
             lambda d: d['has_o'], 'original_has_process'),
        ]
        for cid, desc, pred, cond, cond_desc in cases:
            matches = [i for i in pair_ids if pred(den_rows[i])]
            cond_ids = [i for i in pair_ids if cond(den_rows[i])]
            cnt = len(matches); cden = len(cond_ids)
            cross_rows.append({'model': model, 'case_id': cid, 'description': desc, 'count': cnt, 'full_denominator': len(pair_ids),
                               'full_rate': round(cnt / len(pair_ids), 6), 'conditional_denominator': cden,
                               'conditional_rate': round(cnt / cden, 6) if cden else None, 'condition_description': cond_desc})
            for i in matches[:3]:
                case_data.append((model, cid, desc, i, cnt))
    write_csv(OUT / 'behavior_cross_analysis.csv', cross_rows, ['model', 'case_id', 'description', 'count', 'full_denominator', 'full_rate', 'conditional_denominator', 'conditional_rate', 'condition_description'])

    # case studies (first 3 sorted by final order per model/case; all raw outputs)
    study_rows = []
    for model, cid, desc, i, total in case_data:
        x = all_items[(model, 'original')][i]; y = all_items[(model, 'paraphrase')][i]
        study_rows.append({
            'model': model, 'case_id': cid, 'description': desc, 'pair_id': i, 'total_matching_in_case': total,
            'selection_note': 'first 3 by frozen pair order within case; not cherry-picked for outcomes',
            'original_question': x['question'], 'paraphrase_question': y['question'], 'gold_answer': x['gold_answer'],
            'original_raw_output': x['raw_output'], 'paraphrase_raw_output': y['raw_output'],
            'original_answer_correct': x['answer_correct'], 'paraphrase_answer_correct': y['answer_correct'],
            'original_evidence_correct': x['evidence_correct'], 'paraphrase_evidence_correct': y['evidence_correct'],
            'original_expression_exact': x['expression_exact_correct'], 'paraphrase_expression_exact': y['expression_exact_correct'],
            'original_process_E_X_A': x['coverage']['evidence_expression_answer'], 'paraphrase_process_E_X_A': y['coverage']['evidence_expression_answer'],
            'original_process_fidelity': x['original_process_fidelity'], 'paraphrase_process_fidelity': y['original_process_fidelity'],
            'original_plan_correct': x['plan_correct'], 'paraphrase_plan_correct': y['plan_correct'],
            'risk_flags': '|'.join(final_by[i]['risk_flags']), 'review_status': final_by[i]['review_status'],
        })
    write_csv(OUT / 'case_studies.csv', study_rows)

    # lexical sensitivity
    lexical_rows = []
    lex_pairs = [lexical[p] for p in pair_ids]
    # helper to compute model deltas
    model_metrics = {m: {} for m in MODELS}
    for model in MODELS:
        for metric in ['evidence_expression_answer_coverage', 'process_fidelity', 'answer_accuracy', 'evidence_f1_all_samples']:
            o = item_values(all_items[(model, 'original')], pair_ids, metric)
            p = item_values(all_items[(model, 'paraphrase')], pair_ids, metric)
            model_metrics[model][metric] = {'orig': dict(zip(pair_ids, o)), 'para': dict(zip(pair_ids, p)), 'delta': dict(zip(pair_ids, p - o))}
    def add_group_rows(analysis_type, group_name, ids):
        for model in MODELS:
            if not ids: continue
            def arr(metric, side): return np.array([model_metrics[model][metric][side][i] for i in ids], dtype=float)
            exa_o = arr('evidence_expression_answer_coverage', 'orig'); exa_p = arr('evidence_expression_answer_coverage', 'para')
            pf_o = arr('process_fidelity', 'orig'); pf_p = arr('process_fidelity', 'para')
            ans_o = arr('answer_accuracy', 'orig'); ans_p = arr('answer_accuracy', 'para')
            fj = [float(lexical[i]['final_jaccard']) for i in ids]
            ce = [float(lexical[i]['final_char_edit_sim']) for i in ids]
            te = [float(lexical[i]['final_token_edit_sim']) for i in ids]
            ow = [float(lexical[i]['orig_words']) for i in ids]
            fw = [float(lexical[i]['final_words']) for i in ids]
            delta_exa = exa_p - exa_o
            lexical_rows.append({
                'model': model, 'analysis_type': analysis_type, 'group': group_name, 'n': len(ids),
                'mean_jaccard': round(float(np.mean(fj)), 6), 'mean_char_edit_sim': round(float(np.mean(ce)), 6),
                'mean_token_edit_sim': round(float(np.mean(te)), 6), 'mean_original_words': round(float(np.mean(ow)), 4),
                'mean_final_words': round(float(np.mean(fw)), 4), 'mean_length_delta_words': round(float(np.mean(np.array(fw) - np.array(ow))), 4),
                'mean_exa_original': round(float(exa_o.mean()), 6), 'mean_exa_paraphrase': round(float(exa_p.mean()), 6),
                'mean_exa_delta': round(float(delta_exa.mean()), 6),
                'exa_loss_count': int(np.sum((exa_o == 1) & (exa_p == 0))), 'exa_loss_rate': round(float(np.mean((exa_o == 1) & (exa_p == 0))), 6),
                'mean_process_fidelity_original': round(float(pf_o.mean()), 6), 'mean_process_fidelity_paraphrase': round(float(pf_p.mean()), 6),
                'mean_process_fidelity_delta': round(float((pf_p - pf_o).mean()), 6),
                'mean_answer_original': round(float(ans_o.mean()), 6), 'mean_answer_paraphrase': round(float(ans_p.mean()), 6),
                'mean_answer_delta': round(float((ans_p - ans_o).mean()), 6),
                'correlation_rho': None, 'correlation_p': None, 'notes': 'descriptive association only; not causal',
            })
    # jaccard quartile bins (fixed cut points from quantiles of full 150)
    js = np.array([float(r['final_jaccard']) for r in lex_pairs])
    q1, q2, q3 = np.quantile(js, [0.25, 0.5, 0.75])
    bins = [('Q1_lowest_similarity', -1.0, q1), ('Q2_low_mid_similarity', q1, q2), ('Q3_high_mid_similarity', q2, q3), ('Q4_highest_similarity', q3, 1.01)]
    for label, lo, hi in bins:
        ids = [p for p in pair_ids if (float(lexical[p]['final_jaccard']) > lo and (float(lexical[p]['final_jaccard']) <= hi))]
        if label == 'Q1_lowest_similarity':
            ids = [p for p in pair_ids if float(lexical[p]['final_jaccard']) <= q1]
        if label == 'Q4_highest_similarity':
            ids = [p for p in pair_ids if float(lexical[p]['final_jaccard']) > q3]
        add_group_rows('jaccard_quartile', label, ids)
    # length change bins
    for label, pred in [('Shorter', lambda d: d < 0), ('Same_length', lambda d: d == 0), ('Longer', lambda d: d > 0)]:
        add_group_rows('word_length_change', label, [p for p in pair_ids if pred(int(lexical[p]['final_words']) - int(lexical[p]['orig_words']))])
    # operation and chart type
    for op in ['lookup', 'difference', 'sum', 'average', 'ratio']:
        add_group_rows('operation', op, [r['pair_id'] for r in final if r['operation'] == op])
    for ct in ['bar', 'line', 'pie']:
        add_group_rows('chart_type', ct, [r['pair_id'] for r in final if r['chart_type'] == ct])
    # Spearman correlations: lexical change variables vs behavior deltas
    for model in MODELS:
        for xvar, xvals_fn in [('jaccard_original_final', lambda i: float(lexical[i]['final_jaccard'])),
                               ('char_edit_similarity_original_final', lambda i: float(lexical[i]['final_char_edit_sim'])),
                               ('token_edit_similarity_original_final', lambda i: float(lexical[i]['final_token_edit_sim'])),
                               ('word_length_delta_final_minus_original', lambda i: float(int(lexical[i]['final_words']) - int(lexical[i]['orig_words'])))]:
            for yvar in ['exa_coverage_delta_paraphrase_minus_original', 'process_fidelity_delta_paraphrase_minus_original', 'answer_accuracy_delta_paraphrase_minus_original']:
                vals_key = {'exa_coverage_delta_paraphrase_minus_original': 'evidence_expression_answer_coverage',
                            'process_fidelity_delta_paraphrase_minus_original': 'process_fidelity',
                            'answer_accuracy_delta_paraphrase_minus_original': 'answer_accuracy'}[yvar]
                x = np.array([xvals_fn(i) for i in pair_ids], dtype=float)
                y = np.array([model_metrics[model][vals_key]['delta'][i] for i in pair_ids], dtype=float)
                rho, p = spearmanr(x, y)
                lexical_rows.append({'model': model, 'analysis_type': 'spearman_correlation', 'group': f'{xvar}__vs__{yvar}', 'n': len(pair_ids),
                                     'mean_jaccard': None, 'mean_char_edit_sim': None, 'mean_token_edit_sim': None,
                                     'mean_original_words': None, 'mean_final_words': None, 'mean_length_delta_words': None,
                                     'mean_exa_original': None, 'mean_exa_paraphrase': None, 'mean_exa_delta': round(float(y.mean()), 6),
                                     'exa_loss_count': None, 'exa_loss_rate': None, 'mean_process_fidelity_original': None,
                                     'mean_process_fidelity_paraphrase': None, 'mean_process_fidelity_delta': None,
                                     'mean_answer_original': None, 'mean_answer_paraphrase': None, 'mean_answer_delta': None,
                                     'correlation_rho': round_or_none(float(rho)), 'correlation_p': round_or_none(float(p)),
                                     'notes': 'Spearman correlation; exploratory, not causal'})
    lex_fields = ['model', 'analysis_type', 'group', 'n', 'mean_jaccard', 'mean_char_edit_sim', 'mean_token_edit_sim', 'mean_original_words', 'mean_final_words',
                  'mean_length_delta_words', 'mean_exa_original', 'mean_exa_paraphrase', 'mean_exa_delta', 'exa_loss_count', 'exa_loss_rate',
                  'mean_process_fidelity_original', 'mean_process_fidelity_paraphrase', 'mean_process_fidelity_delta', 'mean_answer_original',
                  'mean_answer_paraphrase', 'mean_answer_delta', 'correlation_rho', 'correlation_p', 'notes']
    write_csv(OUT / 'lexical_sensitivity.csv', lexical_rows, lex_fields)

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
        # summary lookup
        mby = {(m, v): metric_summary([all_items[(m, v)][p] for p in pair_ids]) for m in MODELS for v in VARIANTS}
        colors = {'E10_A': '#3b6fb6', 'E10_B': '#d17b2a'}
        hatches = {'original': '', 'paraphrase': '//'}
        labels = [('E10_A', 'original', 'E10-A Original'), ('E10_A', 'paraphrase', 'E10-A Paraphrase'),
                  ('E10_B', 'original', 'E10-B Original'), ('E10_B', 'paraphrase', 'E10-B Paraphrase')]
        # Fig 1 process coverage
        metrics1 = [('evidence_coverage', 'Evidence'), ('expression_coverage', 'Expression'), ('evidence_expression_answer_coverage', 'E+X+A'),
                    ('plan_coverage', 'Plan'), ('plan_evidence_expression_answer_coverage', 'P+E+X+A')]
        fig, ax = plt.subplots(figsize=(12, 5.2))
        x = np.arange(len(metrics1)); w = 0.2
        for k, (m, v, lab) in enumerate(labels):
            vals = [mby[(m, v)][metric] for metric, _ in metrics1]
            ax.bar(x + (k - 1.5) * w, vals, width=w, color=colors[m], alpha=0.65 if v == 'paraphrase' else 0.95,
                   hatch=hatches[v], edgecolor='black', linewidth=0.4, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in metrics1]); ax.set_ylim(0, 1.05); ax.set_ylabel('Coverage rate')
        ax.set_title('Process and component coverage: Original vs Paraphrase (n=150 per side)')
        ax.legend(ncol=4, fontsize=8, loc='upper right'); ax.grid(axis='y', alpha=0.25)
        fig.tight_layout(); fig.savefig(OUT / 'fig1_process_coverage_original_vs_paraphrase.png', dpi=200); plt.close(fig)
        # Fig 2 answer accuracy and process correctness
        metrics2 = [('answer_accuracy', 'Answer Accuracy'), ('process_fidelity', 'Process Fidelity'), ('plan_aware_process_fidelity', 'Plan-aware Process Fidelity')]
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(metrics2)); w = 0.2
        for k, (m, v, lab) in enumerate(labels):
            vals = [mby[(m, v)][metric] for metric, _ in metrics2]
            ax.bar(x + (k - 1.5) * w, vals, width=w, color=colors[m], alpha=0.65 if v == 'paraphrase' else 0.95,
                   hatch=hatches[v], edgecolor='black', linewidth=0.4, label=lab)
            for xi, val in zip(x + (k - 1.5) * w, vals):
                ax.text(xi, val + 0.015, f'{val:.2f}', ha='center', va='bottom', fontsize=7, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in metrics2]); ax.set_ylim(0, 1.18); ax.set_ylabel('Rate')
        ax.set_title('Answer accuracy and process correctness: Original vs Paraphrase')
        ax.legend(ncol=2, fontsize=8, loc='upper right'); ax.grid(axis='y', alpha=0.25)
        fig.tight_layout(); fig.savefig(OUT / 'fig2_answer_accuracy_and_process_correctness.png', dpi=200); plt.close(fig)
        # Fig 3 transition matrices E+X+A process presence
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, model in zip(axes, ['E10_A', 'E10_B']):
            o = all_items[(model, 'original')]; p = all_items[(model, 'paraphrase')]
            a = np.array([bool(o[i]['coverage']['evidence_expression_answer']) for i in pair_ids])
            b = np.array([bool(p[i]['coverage']['evidence_expression_answer']) for i in pair_ids])
            mat = np.array([[np.sum(a & b), np.sum(a & (~b))], [np.sum((~a) & b), np.sum((~a) & (~b))]])
            im = ax.imshow(mat, cmap='Blues', vmin=0, vmax=max(1, mat.max()))
            ax.set_xticks([0, 1]); ax.set_xticklabels(['Paraphrase: has process', 'Paraphrase: no process'], fontsize=8)
            ax.set_yticks([0, 1]); ax.set_yticklabels(['Original: has process', 'Original: no process'], fontsize=8)
            ax.set_title(f'{MODELS[model]["name"]} E+X+A process transition')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(int(mat[i, j])), ha='center', va='center', fontsize=14,
                            color='white' if mat[i, j] > mat.max() * 0.55 else 'black')
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout(); fig.savefig(OUT / 'fig3_process_transition_matrix.png', dpi=200); plt.close(fig)
        figure_info = {
            'fig1_process_coverage_original_vs_paraphrase.png': 'Evidence/Expression/E+X+A/Plan/P+E+X+A coverage by model and variant',
            'fig2_answer_accuracy_and_process_correctness.png': 'Answer accuracy, process fidelity and plan-aware process fidelity by model and variant',
            'fig3_process_transition_matrix.png': 'Original -> Paraphrase E+X+A process presence transition matrices (counts)',
        }
    except Exception as e:
        figure_info = {'error': f'{type(e).__name__}: {e}'}
        (OUT / 'figure_error.txt').write_text(json.dumps(figure_info))

    # ---- manifest ----
    frozen_manifest = json.loads((FINAL / 'frozen_manifest.json').read_text())
    freeze_commit = json.loads((ROOT / 'v6/reports/e10_stage3/final_data_audit/freeze_commit.json').read_text())
    output_files = ['metrics.csv', 'paired_comparison.csv', 'process_transition.csv', 'plan_transition.csv',
                    'behavior_cross_analysis.csv', 'lexical_sensitivity.csv', 'subgroup_metrics.csv',
                    'bootstrap_results.csv', 'sensitivity_148.csv', 'case_studies.csv', 'evaluation_report.md']
    if isinstance(figure_info, dict) and 'error' not in figure_info:
        output_files += list(figure_info.keys())
    output_hashes = {f: sha(OUT / f) for f in output_files if (OUT / f).exists()}
    manifest = {
        'schema': 'v6_e10_stage3_paired_eval_manifest_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'stage3_paired_evaluation_complete', 'freeze_commit': freeze_commit['freeze_commit'],
        'review_source': 'AI-assisted review (not human gold; not real natural questions)',
        'boundary': {'models': list(MODELS), 'checkpoints': {m: v['adapter'] for m, v in MODELS.items()}, 'variants': VARIANTS,
                     'n_records': 600, 'n_pairs': 150, 'n_sensitivity_148': 148, 'n_unique_parents': 150,
                     'no_training': True, 'no_e11': True, 'no_extra_seeds': True, 'no_final_test_or_holdout_access': True,
                     'original_predictions': 'reused Stage-1 Direct after full identity/config/prompt/adapter checks',
                     'paraphrase_predictions': 'fresh Stage-3 Direct (300 calls: 150 x 2 models)',
                     'frozen_questions_not_modified_after_inference': True},
        'inference_protocol': {'base_model': BASE_MODEL, 'dtype': 'bfloat16', 'attn_implementation': 'sdpa', 'do_sample': False,
                               'max_new_tokens': 512, 'image_max_pixels': 16777216, 'image_min_pixels': 65536,
                               'direct_prompt': '{question}\\n' + DIRECT_SUFFIX, 'generation': 'greedy deterministic',
                               'chat_template': 'same as Stage 1 / Stage 2 / frozen run_inference.py'},
        'models': {m: {'model_name': v['name'], 'adapter_path': v['adapter'], 'adapter_sha256': sha(ROOT / v['adapter'] / 'adapter_model.safetensors'),
                       'adapter_config_sha256': sha(ROOT / v['adapter'] / 'adapter_config.json')} for m, v in MODELS.items()},
        'frozen_data': {'freeze_commit': freeze_commit['freeze_commit'], 'frozen_manifest_sha256': sha(FINAL / 'frozen_manifest.json'),
                        'paired_eval_150_sha256': sha(FINAL / 'paired_eval_150.jsonl'), 'paired_eval_148_sha256': sha(FINAL / 'paired_eval_148_sensitivity.jsonl'),
                        'checksums_sha256': freeze_commit['files_sha256']},
        'reuse_validation': {'path': 'v6/reports/e10_stage3/paired_eval/reuse_validation.json', 'sha256': sha(OUT / 'reuse_validation.json'), 'all_reuse_ok': reuse['all_reuse_ok']},
        'smoke_validation': {'path': 'v6/reports/e10_stage3/paired_eval/smoke_validation.json', 'sha256': sha(OUT / 'smoke_validation.json'), 'all_pass': smoke['all_pass']},
        'prediction_outputs': pred_manifest,
        'statistics': {'bootstrap_B': BOOT_B, 'bootstrap_seed': BOOT_SEED, 'cluster_unit': 'parent_chart_id',
                       'ci_method': 'paired percentile bootstrap 95%', 'mcnemar': 'exact two-sided binomial on discordant pairs',
                       'primary_tests': ['E10_A evidence_expression_answer_coverage delta', 'E10_B evidence_expression_answer_coverage delta'],
                       'primary_correction': 'Holm across the two pre-specified primary tests at scope 150',
                       'sensitivity_148': 'separate scope; uncorrected and within-scope Holm reported; exploratory'},
        'metric_definitions': {
            'answer_accuracy': 'frozen chart_eval content_answer_accuracy',
            'evidence_coverage': 'parseable non-empty Evidence tag / n',
            'expression_coverage': 'valid Expression tag / n',
            'evidence_expression_answer_coverage': '(Evidence valid AND Expression valid AND non-empty Answer tag) / n (E+X+A; common cross-model)',
            'plan_coverage': 'valid explicit Plan / n',
            'plan_accuracy_all_n': 'valid explicit Plan matching truth / n',
            'plan_accuracy_valid_plan': 'valid explicit Plan matching truth / valid Plan count',
            'evidence_f1_all_samples': 'frozen evidence_f1 with missing/invalid Evidence treated 0 / n',
            'evidence_f1_valid_output': 'mean evidence_f1 among valid parseable Evidence outputs',
            'expression_exact_accuracy_all_n': 'normalized Expression exact match / n (missing/invalid counted false)',
            'expression_exact_accuracy_valid_output': 'normalized Expression exact match among valid Expression outputs',
            'process_fidelity': 'historical Stage-3 definition on gold-process items: answer correct + Evidence F1=1 + valid empty lookup Expression or exact calculate Expression + strict P2-optional-Plan format',
            'plan_aware_process_fidelity': 'process_fidelity AND valid explicit Plan matching task',
            'plan_action_conflict_rate_all_n': 'plan/action conflict / n',
            'plan_action_conflict_rate_judgeable': 'conflict / items with valid Plan and valid expression action',
            'strict_format_rate': 'frozen strict_format_check protocol=p2 optional Plan / n',
            'plan_evidence_expression_answer_coverage': 'valid explicit Plan AND Evidence AND Expression AND non-empty Answer / n (P+E+X+A)',
            'avg_generated_tokens': 'mean output_tokens (including reused Stage-1 original tokens)',
            'avg_inference_latency_ms': 'mean latency_ms (including reused Stage-1 original latency)',
        },
        'figure_files': figure_info,
        'output_sha256': output_hashes,
        'verification': {'independent_recheck_path': 'v6/reports/e10_stage3/paired_eval/independent_recheck.json',
                         'recheck_pending_at_manifest_creation': True},
    }
    (OUT / 'evaluation_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'metrics_rows': len(metrics_rows), 'paired_rows': len(paired_rows), 'subgroups': len(subgroup_rows),
                      'cross_rows': len(cross_rows), 'case_rows': len(study_rows), 'lexical_rows': len(lexical_rows),
                      'figure_info': figure_info,
                      'metrics_overview': {f'{r["model"]}_{r["variant"]}': {k: r[k] for k in ['n', 'answer_accuracy', 'evidence_expression_answer_coverage', 'process_fidelity', 'plan_coverage', 'plan_aware_process_fidelity', 'plan_aware_process_fidelity' if False else 'strict_format_rate']} for r in metrics_rows},
                      'primary': [r for r in paired_rows if r['primary_test_150']]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
