#!/usr/bin/env python3
"""Export all 600 Stage-3 item-level Metric v2 scores (with full fields) from frozen raw predictions."""
import json, sys
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi'); sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import metric_v2 as mv
OUT = ROOT / 'v7/reports/metric_v2'
final = {r['pair_id']: r for r in [json.loads(l) for l in open(ROOT / 'v6/data/e10_stage3/final/paired_eval_150.jsonl', encoding='utf-8')]}
out = []
for model in ['E10_A', 'E10_B']:
    for variant in ['original', 'paraphrase']:
        rows = [json.loads(l) for l in open(ROOT / f'v6/reports/e10_stage3/paired_eval/predictions/{model}_{variant}.jsonl', encoding='utf-8')]
        for r in rows:
            f = final[r['pair_id']]
            rec = {'id': f['pair_id'], 'question': r['question'], 'answer': f['gold_answer'], 'evidence': f['gold_evidence'], 'expression': f['gold_expression'], '_task_label': f['task_type']}
            s = mv.score_raw_v2(rec, r['raw_output'], 'D2_training_prompt')
            item = {'model': model, 'variant': variant, 'pair_id': f['pair_id'], 'original_id': f['original_id'], 'parent_chart_id': f['parent_chart_id'],
                    'question': r['question'], 'raw_output': r['raw_output'], 'gold_answer': f['gold_answer'], 'gold_evidence': f['gold_evidence'],
                    'gold_expression': f['gold_expression'], 'task_type': f['task_type'], 'operation': f['operation'], 'chart_type': f['chart_type'],
                    'review_status': f['review_status'], 'sensitivity_eligible': f['sensitivity_eligible'], **s}
            out.append(item)
with open(OUT / 'stage3_items_v2.jsonl', 'w', encoding='utf-8') as fh:
    for r in out: fh.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(out), 'items written')
