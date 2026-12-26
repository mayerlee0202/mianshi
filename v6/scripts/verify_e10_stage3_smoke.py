#!/usr/bin/env python3
import json, sys
from datetime import datetime
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v6/reports/e10_stage3/paired_eval'
sys.path.insert(0, str(ROOT / 'v6/scripts'))
from e10_stage3_metrics import score_raw_item, aggregate_items

def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

def sha(p):
    import hashlib
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

man = load(OUT / 'manifests/smoke_6_direct.jsonl')
man_by = {r['pair_id']: r for r in man}
final = {r['pair_id']: r for r in load(ROOT / 'v6/data/e10_stage3/final/paired_eval_150.jsonl')}
res = {'schema': 'v6_e10_stage3_smoke_validation_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'), 'models': {}}
all_ok = True
for mk, job in [('E10_A', 'smoke_e10a'), ('E10_B', 'smoke_e10b')]:
    d = ROOT / f'v6/runs/e10_stage3_eval/{job}'
    preds = load(d / 'predictions.jsonl')
    rc = json.loads((d / 'run_config.json').read_text())
    by = {p['id']: p for p in preds}
    checks = {
        'n_6': len(preds) == 6,
        'ids_exact': set(by) == set(man_by),
        'lookup_3_calculate_3': sum(man_by[i]['task_type'] == 'lookup' for i in by) == 3 and sum(man_by[i]['task_type'] == 'calculate' for i in by) == 3,
        'no_errors': all(p.get('error') is None for p in preds),
        'raw_output_saved': all(bool(str(p.get('raw_output') or '').strip()) for p in preds),
        'direct_prompt_exact': all(man_by[i]['prompt'] == final[i]['final_paraphrase'] + '\nAnswer the question using the chart.' for i in man_by) and rc.get('record_prompt') is True,
        'model_base_match': rc.get('model') == '/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct',
        'adapter_match': rc.get('adapter') == ('v6/runs/full_e10_a_s42/checkpoint-432' if mk == 'E10_A' else 'v6/runs/full_e10_b_s42/checkpoint-432'),
        'decode_config_match': rc.get('max_new_tokens') == 512 and rc.get('do_sample') is False and rc.get('attn_implementation') == 'sdpa' and rc.get('image_max_pixels') == 16777216 and rc.get('image_min_pixels') == 65536,
        'no_abnormal_truncation': all(p.get('truncated') is False and (p.get('output_tokens') or 0) < 512 for p in preds),
        'id_alignment_prompt_sha': all(p.get('image') == final[i]['image'] and p.get('question') == final[i]['final_paraphrase'] and p.get('gold') == final[i]['gold_answer'] for i, p in by.items()),
    }
    scored = []
    for i in [x['pair_id'] for x in man]:
        rec = {'id': i, 'question': final[i]['final_paraphrase'], 'answer': final[i]['gold_answer'], 'evidence': final[i]['gold_evidence'], 'expression': final[i]['gold_expression'], '_task_label': final[i]['task_type']}
        scored.append(score_raw_item(rec, by[i].get('raw_output') or '', 'D2_training_prompt'))
    agg = aggregate_items(scored)
    checks['parser_and_metric_calculable'] = isinstance(agg, dict) and agg['n'] == 6 and all(x['raw_output'] for x in preds)
    checks['labeled_states_present'] = all('plan_state' in s and 'expression_state' in s and 'answer_correct' in s for s in scored)
    ok = all(checks.values())
    all_ok = all_ok and ok
    res['models'][mk] = {'job_dir': str(d.relative_to(ROOT)), 'checks': checks, 'all_pass': ok,
                         'raw_outputs': [{'id': i, 'task_type': final[i]['task_type'], 'raw_output': by[i]['raw_output'], 'output_tokens': by[i].get('output_tokens'), 'truncated': by[i].get('truncated')} for i in [x['pair_id'] for x in man]],
                         'smoke_metrics': {'answer_accuracy': agg['answer_accuracy'], 'evidence_coverage': agg['evidence_coverage'], 'expression_coverage': agg['expression_coverage'], 'evidence_expression_answer_coverage': agg['evidence_expression_answer_coverage'], 'plan_coverage': agg['plan_coverage'], 'plan_aware_process_fidelity': agg['plan_aware_process_fidelity']},
                         'note': 'Smoke only verifies engineering; smoke accuracy did not alter frozen questions or prompt.'}
res['all_pass'] = all_ok
(OUT / 'smoke_validation.json').write_text(json.dumps(res, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'all_pass': all_ok, 'models': {k: {'all_pass': v['all_pass'], 'checks': v['checks'], 'smoke_metrics': v['smoke_metrics']} for k, v in res['models'].items()}}, ensure_ascii=False, indent=2))
if not all_ok: raise SystemExit(1)
