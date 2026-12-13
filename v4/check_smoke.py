#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

from swift.model import get_model_processor
from swift.template import get_template

ROOT = Path('/mnt/hdd/lhy/mianshi')
ARMS = ['E5', 'E6', 'E7']
ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', default=str(ROOT / 'v4/data'))
ap.add_argument('--out', default=str(ROOT / 'v4/runs/smoke_check.json'))
args = ap.parse_args()
DATA_DIR = Path(args.data_dir)
OUT = Path(args.out)

model, processor = get_model_processor(str(ROOT / 'qwen/Qwen3-VL-2B-Instruct'), load_model=False)
template = get_template(processor, max_length=4096)
template.set_mode('train')
tok = processor.tokenizer

report = {}
for arm in ARMS:
    rows = [json.loads(x) for x in open(DATA_DIR / f'{arm}_smoke.jsonl') if x.strip()]
    stats = []
    for r in rows:
        enc = template.encode(r)
        ids = enc['input_ids']
        labels = enc.get('labels') or []
        sup = [x for x in labels if x != -100]
        text = tok.decode(sup) if sup else ''
        stats.append({
            'len': len(ids),
            'supervised': len(sup),
            'has_answer': '<answer>' in text,
            'has_evidence': '<evidence>' in text,
            'has_expression': '<expression>' in text,
            'supervised_head': text[:120],
        })
    report[arm] = {
        'n': len(stats),
        'max_len': max(x['len'] for x in stats),
        'min_len': min(x['len'] for x in stats),
        'max_supervised': max(x['supervised'] for x in stats),
        'min_supervised': min(x['supervised'] for x in stats),
        'answer_tag': sum(x['has_answer'] for x in stats),
        'evidence_tag': sum(x['has_evidence'] for x in stats),
        'expression_tag': sum(x['has_expression'] for x in stats),
        'over_4096': sum(x['len'] > 4096 for x in stats),
        'sample_supervised_head': stats[0]['supervised_head'],
    }
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False))
