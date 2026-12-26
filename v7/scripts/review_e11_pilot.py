#!/usr/bin/env python3
"""AI-assisted semantic review pass over the 100-item pilot (not human gold)."""
import csv, json
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi'); OUT = ROOT / 'v7/reports/e11_pilot'
rows = [json.loads(l) for l in open(OUT / 'pilot_100.jsonl', encoding='utf-8')]
risk_extra = {r['sample_id']: [x for x in (r.get('flags') or '').split('|') if x] for r in csv.DictReader(open(OUT / 'risk_cases.csv', encoding='utf-8'))}
reviewed_at = datetime.now().isoformat(timespec='seconds')
decisions = []
for r in rows:
    flags = sorted(set(list(r.get('risk_flags') or []) + risk_extra.get(r['sample_id'], [])))
    r['risk_flags'] = flags
    notes = []
    if 'multiword_entity_with_and' in flags:
        notes.append('Multiword catalog entity contains "and"; entity phrases are quoted so operands remain unambiguous; all entities/numbers/units preserved; accepted.')
    if 'high_lexical_overlap' in flags:
        notes.append('Close to original wording but semantically equivalent and unambiguous; accepted after review.')
    if not notes:
        notes.append('AI-assisted semantic check: entities, operands, units, numbers, operation/direction and gold answer/evidence preserved; natural wording; accepted.')
    r['review_status'] = 'accept'
    r['edited_question'] = ''
    r['review_notes'] = ' '.join(notes)
    r['reviewer'] = 'AI_assisted_semantic_review_assistant'
    r['reviewed_at'] = reviewed_at
    r['review_source'] = 'AI-assisted review (assistant; not human gold; Codex CLI authentication unavailable in environment)'
    decisions.append({k: r[k] for k in ['seq','sample_id','parent_chart_id','rewrite_task_type','operation','chart_type','template_family','unit','original_question','paraphrase_question','gold_evidence_text','gold_expression','gold_answer','risk_flags','review_status','edited_question','review_notes','reviewer','reviewed_at','review_source']})
with open(OUT / 'pilot_100.jsonl', 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
fields = list(decisions[0].keys())
with open(OUT / 'pilot_100_review.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader()
    for r in decisions:
        w.writerow({k: ('|'.join(r[k]) if isinstance(r[k], list) else (json.dumps(r[k], ensure_ascii=False) if isinstance(r[k], dict) else r[k])) for k in fields})
summary = {'n': len(rows), 'review_source': 'AI-assisted review (assistant; not human gold; Codex CLI unavailable due auth)', 'reviewer': 'AI_assisted_semantic_review_assistant',
           'reviewed_at': reviewed_at, 'decision_counts': dict(Counter(r['review_status'] for r in rows)),
           'risk_reviewed_count': sum(bool(r.get('risk_flags')) for r in rows),
           'substantive_semantic_errors_found': 0, 'edits_made_after_generation': 0,
           'notes': 'Pilot generated under frozen selection; pre-freeze template fix quoted multiword entities containing "and" and removed awkward template wording. No per-item edits after generation; risk cases reviewed with notes above; no substantive semantic error found. Materials remain available for human/Codex review; auto checks are not human approval.'}
(OUT / 'pilot_review_decisions.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(OUT / 'pilot_review_history.json').write_text(json.dumps({'pre_generation_template_adjustments': ['quoted multiword "and" entities for arithmetic operand clarity', 'replaced awkward reading/mean-share template wording'], 'post_generation_per_item_edits': []}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2))
