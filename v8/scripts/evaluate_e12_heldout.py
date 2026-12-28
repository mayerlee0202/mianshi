#!/usr/bin/env python3
"""Evaluate held-out unseen instruction paraphrases for both E12 arms against canonical instruction on identical items."""
import csv, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
RUNS = ROOT / 'v8/runs/e12_eval'
OUT = E / 'heldout'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts'))
import metric_v2 as mv

MODELS = {
    'E12_PAIRED': {'short': 'paired', 'name': 'E12-PAIRED', 'adapter': 'v8/runs/full_e12_paired_s42/checkpoint-432'},
    'E12_CONTROL': {'short': 'control', 'name': 'E12-CONTROL', 'adapter': 'v8/runs/full_e12_control_s42/checkpoint-432'},
}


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


def direct_compliance(raw):
    s = str(raw or '').strip()
    if not s:
        return False
    if re.findall(r'<[^>]*>', s) != ['<answer>', '</answer>']:
        return False
    m = re.fullmatch(r'<answer>(.*?)</answer>', s, flags=re.S)
    return bool(m and m.group(1).strip() and '<' not in m.group(1) and '>' not in m.group(1))


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rate(num, den):
    return num / den if den else None


def agg(items):
    n = len(items)
    return {
        'n': n,
        'answer_accuracy': rate(sum(1 for x in items if x.get('answer_correct') is True), n),
        'direct_compliance': rate(sum(1 for x in items if x.get('direct_compliance') is True), n),
        'parseable_process_coverage': rate(sum(1 for x in items if x.get('parseable_process_coverage') is True), n),
        'raw_process_coverage': rate(sum(1 for x in items if x.get('raw_process_coverage') is True), n),
        'strict_format_rate': rate(sum(1 for x in items if x.get('strict_format_valid') is True), n),
        'evidence_f1_all_samples': mean([x.get('evidence_f1') for x in items if x.get('evidence_f1') is not None]),
        'semantic_process_fidelity': rate(sum(1 for x in items if x.get('semantic_process_fidelity') is True), sum(1 for x in items if x.get('semantic_process_fidelity') is not None)),
        'original_process_fidelity': rate(sum(1 for x in items if x.get('original_process_fidelity') is True), sum(1 for x in items if x.get('original_process_fidelity') is not None)),
        'avg_output_tokens': mean([x.get('output_tokens') for x in items if x.get('output_tokens') is not None]),
        'avg_latency_ms': mean([x.get('latency_ms') for x in items if x.get('latency_ms') is not None]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((E / 'manifest_freeze.json').read_text())
    held = freeze['heldout_manifests']
    by_inst = {(h['mode'], h['instruction_id']): h for h in held}
    validation = {}
    # load canonical same-item maps per model/mode
    canonical = {}
    for model, cfg in MODELS.items():
        core_d = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'canonical_direct_1050.jsonl')}
        core_s = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'canonical_structured_750.jsonl')}
        core_kw = {r['eval_id']: r for r in loadl(E / 'predictions' / model / 'keyword_structured_450.jsonl')}
        canonical[(model, 'direct')] = core_d
        canonical[(model, 'structured')] = {**core_s, **core_kw}
    metric_rows = []; flush_rows = []; compare_rows = []; summary = defaultdict(dict)
    for mode in ('structured', 'direct'):
        insts = [h for h in held if h['mode'] == mode]
        for model, cfg in MODELS.items():
            model_items = {}
            for h in insts:
                iid = h['instruction_id']; run_name = f"{cfg['short']}_heldout_{iid}"
                run_dir = RUNS / run_name
                pred_path = run_dir / 'predictions.jsonl'
                rc_path = E / 'logs' / f'{run_name}.rc'
                rc_txt = (run_dir / 'run_config.json')
                if not pred_path.exists() or not rc_txt.exists():
                    raise FileNotFoundError((run_name, pred_path.exists(), rc_txt.exists()))
                preds = loadl(pred_path); rc = json.loads(rc_txt.read_text())
                manifest_rows = loadl(ROOT / h['path'])
                adapter_sha = sha(ROOT / cfg['adapter'] / 'adapter_model.safetensors')
                checks = {
                    'n': len(preds) == h['n'],
                    'ids': {p['id'] for p in preds} == {m['id'] for m in manifest_rows},
                    'adapter_sha': rc.get('adapter_sha256') == adapter_sha,
                    'manifest_sha': rc.get('manifest_sha256') == h['sha256'],
                    'sampling': rc.get('do_sample') is False and rc.get('max_new_tokens') == 512 and rc.get('attn_implementation') == 'sdpa' and rc.get('record_prompt') is True,
                    'no_error': all(p.get('error') in (None, '') and str(p.get('raw_output') or '').strip() for p in preds),
                }
                if not all(checks.values()):
                    raise AssertionError((run_name, {k: v for k, v in checks.items() if not v}))
                validation[run_name] = checks
                by_id = {p['id']: p for p in preds}
                items = []
                for m in manifest_rows:
                    p = by_id[m['id']]
                    if p.get('question') != m['question'] or p.get('image') != m['image'] or str(p.get('gold')) != str(m['answer']):
                        raise AssertionError((run_name, m['id']))
                    rec = {'id': m['eval_id'], 'question': m['question'], 'answer': m['answer'], 'evidence': m.get('gold_evidence'),
                           'expression': m.get('gold_expression'), '_task_label': None if m.get('task_type') == 'natural' else m.get('task_type')}
                    s = mv.score_raw_v2(rec, p['raw_output'], 'D2_training_prompt')
                    eid = m['eval_id']
                    src = 'keyword_minimal_150' if eid.startswith('kwm:') else ('dev300' if eid.startswith('dev300:') else 'stage3_paraphrase')
                    item = {'model': model, 'model_name': cfg['name'], 'mode': mode, 'instruction_id': iid,
                            'instruction': h['instruction'], 'id': m['id'], 'eval_id': eid, 'sentinel_source': src,
                            'dataset_group': m.get('dataset_group'), 'base_id': m.get('base_id'), 'pair_id': m.get('pair_id'),
                            'parent_chart_id': m.get('parent_chart_id'), 'question': m['question'], 'image': m['image'],
                            'gold_answer': m['answer'], 'gold_evidence': m.get('gold_evidence'), 'gold_expression': m.get('gold_expression'),
                            'task_type': m.get('task_type'), 'operation': m.get('operation'), 'chart_type': m.get('chart_type'),
                            'raw_output': p['raw_output'], 'output_tokens': p.get('output_tokens'), 'latency_ms': p.get('latency_ms'),
                            'direct_compliance': direct_compliance(p['raw_output']), **s}
                    items.append(item)
                model_items[iid] = items
                write_jsonl(OUT / 'predictions' / model / f'{iid}.jsonl', items)
                for subset, sel in [('overall', items)] + [(s, [x for x in items if x['sentinel_source'] == s]) for s in sorted({x['sentinel_source'] for x in items})]:
                    if not sel:
                        continue
                    am = agg(sel)
                    metric_rows.append({'model': model, 'model_name': cfg['name'], 'mode': mode, 'instruction_id': iid,
                                        'instruction': h['instruction'], 'sentinel_source': subset, **am})
            # per model/mode summary across instructions + worst-case + canonical same items
            all_ids = sorted(set().union(*[{x['eval_id'] for x in v} for v in model_items.values()]))
            canon_map = {i: canonical[(model, mode)][i] for i in all_ids}
            canon_metrics = agg([canon_map[i] for i in all_ids])
            # source-specific canonical
            sources = sorted({x['sentinel_source'] for items in model_items.values() for x in items})
            canonical_by_source = {s: agg([canon_map[i] for i in all_ids if next(x['sentinel_source'] for x in model_items[next(iter(model_items))] if x['eval_id'] == i) == s]) for s in sources} if False else {}
            summaries = []
            for iid, items in model_items.items():
                by_id = {x['eval_id']: x for x in items}
                # same-item canonical
                cm = agg([canon_map[i] for i in sorted(by_id)])
                m = agg(items)
                # source-specific canonical deltas
                src_deltas = {}
                for s in sorted({x['sentinel_source'] for x in items}):
                    ids_s = sorted(x['eval_id'] for x in items if x['sentinel_source'] == s)
                    cs = agg([canon_map[i] for i in ids_s]); ms = agg([x for x in items if x['sentinel_source'] == s])
                    src_deltas[s] = {k: (ms[k] - cs[k] if isinstance(ms[k], (int, float)) and isinstance(cs[k], (int, float)) else None) for k in ['answer_accuracy', 'parseable_process_coverage', 'evidence_f1_all_samples', 'semantic_process_fidelity', 'direct_compliance']}
                row = {'model': model, 'surface_scope': 'all_sentinel_items', 'instruction_id': iid, 'instruction': held_inst_instruction(held, mode, iid), 'n': len(items),
                       'canonical_value_answer_accuracy': cm['answer_accuracy'], 'heldout_value_answer_accuracy': m['answer_accuracy'],
                       'delta_answer_accuracy': m['answer_accuracy'] - cm['answer_accuracy'],
                       'canonical_value_process_coverage': cm['parseable_process_coverage'], 'heldout_value_process_coverage': m['parseable_process_coverage'],
                       'delta_process_coverage': (m['parseable_process_coverage'] - cm['parseable_process_coverage']) if m['parseable_process_coverage'] is not None and cm['parseable_process_coverage'] is not None else None,
                       'canonical_value_evidence_f1': cm['evidence_f1_all_samples'], 'heldout_value_evidence_f1': m['evidence_f1_all_samples'],
                       'delta_evidence_f1': (m['evidence_f1_all_samples'] - cm['evidence_f1_all_samples']) if m['evidence_f1_all_samples'] is not None and cm['evidence_f1_all_samples'] is not None else None,
                       'canonical_value_semantic_process_fidelity': cm['semantic_process_fidelity'], 'heldout_value_semantic_process_fidelity': m['semantic_process_fidelity'],
                       'delta_semantic_process_fidelity': (m['semantic_process_fidelity'] - cm['semantic_process_fidelity']) if m['semantic_process_fidelity'] is not None and cm['semantic_process_fidelity'] is not None else None,
                       'canonical_value_direct_compliance': cm['direct_compliance'], 'heldout_value_direct_compliance': m['direct_compliance'],
                       'delta_direct_compliance': m['direct_compliance'] - cm['direct_compliance']}
                flush_rows.append(row)
                summaries.append((iid, m, cm, row))
            # per-source comparisons (same source subset across canonical/heldout)
            for s in sources:
                c_s = agg([canon_map[i] for i in sorted(canon_map) if (model_items[next(iter(model_items))][0]['sentinel_source'] if False else next(x['sentinel_source'] for x in model_items[next(iter(model_items))] if x['eval_id'] == i)) == s])
                for iid, items in model_items.items():
                    sel = [x for x in items if x['sentinel_source'] == s]
                    ids_s = sorted(x['eval_id'] for x in sel)
                    cs = agg([canon_map[i] for i in ids_s]); ms = agg(sel)
                    compare_rows.append({'model': model, 'mode': mode, 'surface_scope': s, 'instruction_id': iid, 'n': len(sel),
                                         'canonical_answer_accuracy': cs['answer_accuracy'], 'heldout_answer_accuracy': ms['answer_accuracy'],
                                         'delta_answer_accuracy': ms['answer_accuracy'] - cs['answer_accuracy'],
                                         'canonical_process_coverage': cs['parseable_process_coverage'], 'heldout_process_coverage': ms['parseable_process_coverage'],
                                         'delta_process_coverage': (ms['parseable_process_coverage'] - cs['parseable_process_coverage']) if ms['parseable_process_coverage'] is not None and cs['parseable_process_coverage'] is not None else None,
                                         'canonical_evidence_f1': cs['evidence_f1_all_samples'], 'heldout_evidence_f1': ms['evidence_f1_all_samples'],
                                         'delta_evidence_f1': (ms['evidence_f1_all_samples'] - cs['evidence_f1_all_samples']) if ms['evidence_f1_all_samples'] is not None and cs['evidence_f1_all_samples'] is not None else None,
                                         'canonical_semantic_process_fidelity': cs['semantic_process_fidelity'], 'heldout_semantic_process_fidelity': ms['semantic_process_fidelity'],
                                         'delta_semantic_process_fidelity': (ms['semantic_process_fidelity'] - cs['semantic_process_fidelity']) if ms['semantic_process_fidelity'] is not None and cs['semantic_process_fidelity'] is not None else None,
                                         'canonical_direct_compliance': cs['direct_compliance'], 'heldout_direct_compliance': ms['direct_compliance'],
                                         'delta_direct_compliance': ms['direct_compliance'] - cs['direct_compliance']})
            # summary / worst-case / fluctuations
            vals_acc = [m['answer_accuracy'] for _, m, _, _ in summaries]
            vals_proc = [m['parseable_process_coverage'] for _, m, _, _ in summaries if m['parseable_process_coverage'] is not None]
            vals_comp = [m['direct_compliance'] for _, m, _, _ in summaries if m['direct_compliance'] is not None]
            worst_proc = min(summaries, key=lambda t: (t[1]['parseable_process_coverage'] if t[1]['parseable_process_coverage'] is not None else 2)) if vals_proc else None
            worst_acc = min(summaries, key=lambda t: (t[1]['answer_accuracy'] if t[1]['answer_accuracy'] is not None else 2)) if vals_acc else None
            worst_comp = min(summaries, key=lambda t: (t[1]['direct_compliance'] if t[1]['direct_compliance'] is not None else 2)) if vals_comp else None
            flags = []
            if mode == 'structured':
                drop_proc = (canon_metrics['parseable_process_coverage'] - worst_proc[1]['parseable_process_coverage']) if worst_proc and canon_metrics['parseable_process_coverage'] is not None and worst_proc[1]['parseable_process_coverage'] is not None else None
                if drop_proc is not None and drop_proc > 0.05:
                    flags.append(f'worst structured process coverage {drop_proc*100:.2f}pp below canonical (>5pp)')
                drop_acc = (canon_metrics['answer_accuracy'] - worst_acc[1]['answer_accuracy']) if worst_acc else None
                if drop_acc is not None and drop_acc > 0.02:
                    flags.append(f'worst answer accuracy {drop_acc*100:.2f}pp below canonical (>2pp)')
                worst_delta_acc = min(r['delta_answer_accuracy'] for _, _, _, r in summaries if r['delta_answer_accuracy'] is not None) if summaries else None
                worst_delta_proc = min(r['delta_process_coverage'] for _, _, _, r in summaries if r['delta_process_coverage'] is not None) if summaries else None
            else:
                drop_comp = (canon_metrics['direct_compliance'] - worst_comp[1]['direct_compliance']) if worst_comp else None
                if drop_comp is not None and drop_comp > 0.05:
                    flags.append(f'worst direct compliance {drop_comp*100:.2f}pp below canonical (>5pp)')
                drop_acc = (canon_metrics['answer_accuracy'] - worst_acc[1]['answer_accuracy']) if worst_acc else None
                if drop_acc is not None and drop_acc > 0.02:
                    flags.append(f'worst answer accuracy {drop_acc*100:.2f}pp below canonical (>2pp)')
                worst_delta_acc = min(r['delta_answer_accuracy'] for _, _, _, r in summaries if r['delta_answer_accuracy'] is not None) if summaries else None
                worst_delta_proc = None
            summary[model][mode] = {
                'n_instructions': len(insts), 'items_per_instruction': len(model_items[insts[0]['instruction_id']]),
                'canonical_metrics_same_items': canon_metrics,
                'worst_answer_accuracy_instruction': worst_acc[0] if worst_acc else None,
                'worst_answer_accuracy': worst_acc[1]['answer_accuracy'] if worst_acc else None,
                'answer_accuracy_min_max_range': (max(vals_acc) - min(vals_acc)) if vals_acc else None,
                'worst_answer_accuracy_delta_vs_canonical': worst_delta_acc,
                'worst_process_coverage_instruction': worst_proc[0] if worst_proc and mode == 'structured' else None,
                'worst_process_coverage': worst_proc[1]['parseable_process_coverage'] if worst_proc and mode == 'structured' else None,
                'worst_process_coverage_delta_vs_canonical': worst_delta_proc,
                'process_coverage_min_max_range': (max(vals_proc) - min(vals_proc)) if vals_proc else None,
                'worst_direct_compliance_instruction': worst_comp[0] if worst_comp and mode == 'direct' else None,
                'worst_direct_compliance': worst_comp[1]['direct_compliance'] if worst_comp and mode == 'direct' else None,
                'direct_compliance_min_max_range': (max(vals_comp) - min(vals_comp)) if vals_comp else None,
                'memorization_flags': flags, 'pass_protocol_guardrail': len(flags) == 0,
            }
    write_csv(OUT / 'heldout_metrics_by_instruction.csv', [r for r in metric_rows if r['sentinel_source'] == 'overall'] + [r for r in metric_rows if r['sentinel_source'] != 'overall'])
    write_csv(OUT / 'heldout_vs_canonical_same_items.csv', flush_rows)
    write_csv(OUT / 'heldout_vs_canonical_by_source.csv', compare_rows)
    flags = {m: {mode: summary[m][mode]['memorization_flags'] for mode in ('structured', 'direct')} for m in MODELS}
    all_pass = all(summary[m][mode]['pass_protocol_guardrail'] for m in MODELS for mode in ('structured', 'direct'))
    manifest = {'schema': 'e12_heldout_eval_v1', 'status': 'HELDOUT_EVAL_COMPLETE', 'all_protocol_guardrails_pass': all_pass,
                'models': {m: {'adapter': MODELS[m]['adapter'], 'adapter_sha256': sha(ROOT / MODELS[m]['adapter'] / 'adapter_model.safetensors')} for m in MODELS},
                'validation': validation, 'summary': summary, 'memorization_flags': flags,
                'heldout_instructions': {mode: [{'instruction_id': h['instruction_id'], 'instruction': h['instruction'], 'n': h['n']} for h in held if h['mode'] == mode] for mode in ('structured', 'direct')},
                'definitions': {'structured_sentinels': 'Stage3 Paraphrase 150 + keyword minimal 150 (A_minus_series/D_minus_series) = 300 items per instruction', 'direct_sentinels': 'dev300 300 + Stage3 Paraphrase 150 = 450 items per instruction'},
                'boundary': {'heldout_instruction_test_only': True, 'not_in_training': True, 'no_training_during_eval': True, 'no_final_clean_holdout': True, 'no_internal_reasoning_claim': True}}
    (OUT / 'heldout_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    # report
    def fmt(v): return '—' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v))
    md = ['# E12 held-out unseen-instruction evaluation', '', '**Status:** `HELDOUT_EVAL_COMPLETE`; held-out instruction paraphrases were never in training; no new training and no final test/holdout access.', '',
          f"- Protocol guardrails all pass: **{all_pass}**.", '- Sentinel sets: Structured = Stage3 Paraphrase 150 + keyword minimal 150 (300/instruction); Direct = dev300 300 + Stage3 Paraphrase 150 (450/instruction). 4 unseen instructions per mode; each instruction scored on identical items and compared with canonical on those same items.', '',
          '## Per-instruction performance', '',
          '| Model | Mode | Instruction ID | N | Direct compliance | Structured process cov | Evidence F1 | Semantic process fidelity | Answer acc | Output tokens |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in metric_rows:
        if r['sentinel_source'] != 'overall':
            continue
        md.append(f"| {r['model_name']} | {r['mode']} | {r['instruction_id']} | {r['n']} | {fmt(r['direct_compliance'])} | {fmt(r['parseable_process_coverage'])} | {fmt(r['evidence_f1_all_samples'])} | {fmt(r['semantic_process_fidelity'])} | {fmt(r['answer_accuracy'])} | {fmt(r['avg_output_tokens'])} |")
    md += ['', '## Worst-case / fluctuation and canonical reference', '',
           '| Model | Mode | Canonical answer acc | Worst instruction (answer) | Worst answer acc | Accuracy range across 4 instructions | Worst answer delta vs canonical | Canonical process cov | Worst process cov | Process range | Worst process delta | Canonical direct compliance | Worst direct compliance | Flags | Pass |',
           '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for model in MODELS:
        for mode in ('structured', 'direct'):
            s = summary[model][mode]; c = s['canonical_metrics_same_items']
            md.append(f"| {MODELS[model]['name']} | {mode} | {fmt(c['answer_accuracy'])} | {s['worst_answer_accuracy_instruction']} | {fmt(s['worst_answer_accuracy'])} | {fmt(s['answer_accuracy_min_max_range'])} | {fmt(s['worst_answer_accuracy_delta_vs_canonical'])} | {fmt(c['parseable_process_coverage'])} | {fmt(s['worst_process_coverage'])} | {fmt(s['process_coverage_min_max_range'])} | {fmt(s['worst_process_coverage_delta_vs_canonical'])} | {fmt(c['direct_compliance'])} | {fmt(s['worst_direct_compliance'])} | {'; '.join(s['memorization_flags']) or 'none'} | {s['pass_protocol_guardrail']} |")
    md += ['', '## Per-source held-out vs canonical (same items)', '',
           '| Model | Mode | Source | Instruction | N | Heldout process cov | Canonical process cov | Delta | Heldout direct compliance | Canonical direct compliance | Delta | Heldout Evidence F1 | Canonical Evidence F1 | Delta | Heldout semantic PF | Canonical semantic PF | Delta | Heldout answer acc | Canonical answer acc | Delta |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in compare_rows:
        md.append(f"| {MODELS[r['model']]['name']} | {r['mode']} | {r['surface_scope']} | {r['instruction_id']} | {r['n']} | {fmt(r['heldout_process_coverage'])} | {fmt(r['canonical_process_coverage'])} | {fmt(r['delta_process_coverage'])} | {fmt(r['heldout_direct_compliance'])} | {fmt(r['canonical_direct_compliance'])} | {fmt(r['delta_direct_compliance'])} | {fmt(r['heldout_evidence_f1'])} | {fmt(r['canonical_evidence_f1'])} | {fmt(r['delta_evidence_f1'])} | {fmt(r['heldout_semantic_process_fidelity'])} | {fmt(r['canonical_semantic_process_fidelity'])} | {fmt(r['delta_semantic_process_fidelity'])} | {fmt(r['heldout_answer_accuracy'])} | {fmt(r['canonical_answer_accuracy'])} | {fmt(r['delta_answer_accuracy'])} |")
    md += ['', '## Boundary', '',
           '- Unseen-instruction evaluation tests instruction-template generalization; it does not replace user target thresholds on canonical instructions and does not use final Clean/Official Test or ChartQAPro Holdout.',
           '- Held-out sentinel sets are seen diagnostic items with new instructions; no new training or seed was added.', '']
    (OUT / 'heldout_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'HELDOUT_EVAL_COMPLETE', 'all_protocol_guardrails_pass': all_pass, 'memorization_flags': flags}, ensure_ascii=False))


def held_inst_instruction(held, mode, iid):
    for h in held:
        if h['mode'] == mode and h['instruction_id'] == iid:
            return h['instruction']
    return ''


if __name__ == '__main__':
    main()
