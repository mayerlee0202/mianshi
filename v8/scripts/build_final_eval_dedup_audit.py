#!/usr/bin/env python3
"""Audit cross-set duplicate evaluation items and freeze the final deduplicated evaluation-unit ledger."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v8/reports/final_archive'


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold = loadl(ROOT / 'v7/reports/e11_eval/gold_eval_1050.jsonl')
    kw2 = loadl(ROOT / 'v7/reports/e11_keyword_experiment/questions_300.jsonl')
    kwm = loadl(ROOT / 'v7/reports/e11_keyword_minimal/questions_150.jsonl')
    kw = kw2 + kwm
    held = loadl(ROOT / 'v8/reports/e12_eval/manifests/heldout/structured_heldout_structured_01.jsonl')
    sets = ['stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup', 'dev300']
    by_ds = {ds: [g for g in gold if g['dataset'] == ds] for ds in sets}
    iq = {(g['image'], g['question']) for g in gold}
    # duplicate groups in gold
    groups = defaultdict(list)
    for g in gold:
        groups[(g['image'], g['question'])].append(g)
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    dedup = []
    seen = set()
    for g in gold:
        k = (g['image'], g['question'])
        if k not in seen:
            seen.add(k); dedup.append(g)
    process = [g for g in gold if g['dataset'] in ('stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup')]
    process_dedup = []
    seenp = set()
    for g in process:
        k = (g['image'], g['question'])
        if k not in seenp:
            seenp.add(k); process_dedup.append(g)
    data = {
        'schema': 'final_eval_dedup_audit_v1',
        'status': 'DEDUP_AUDIT_COMPLETE',
        'gold_eval_1050': {
            'raw_records': len(gold), 'unique_eval_ids': len({g['eval_id'] for g in gold}),
            'unique_image_question': len(iq), 'unique_parent_charts': len({g['parent_chart_id'] for g in gold}),
            'duplicate_image_question_groups': len(dup_groups),
            'duplicate_records_beyond_first': len(gold) - len(iq),
            'by_dataset': {ds: {'n': len(by_ds[ds]), 'unique_iq': len({(g['image'], g['question']) for g in by_ds[ds]}), 'unique_parents': len({g['parent_chart_id'] for g in by_ds[ds]})} for ds in sets},
            'pairwise_exact_iq_overlap': {f'{a}|{b}': len({(g['image'], g['question']) for g in by_ds[a]} & {(g['image'], g['question']) for g in by_ds[b]}) for i, a in enumerate(sets) for b in sets[i+1:]},
            'pairwise_parent_overlap': {f'{a}|{b}': len({g['parent_chart_id'] for g in by_ds[a]} & {g['parent_chart_id'] for g in by_ds[b]}) for i, a in enumerate(sets) for b in sets[i+1:]},
            'dedup_unique_900_rule': 'first occurrence by (image, question) in gold file order',
            'dedup_unique_900_n': len(dedup), 'process_750_raw': len(process), 'process_dedup_iq_n': len(process_dedup),
            'duplicate_example_pairs': [{'image': k[0], 'question': k[1], 'datasets': [x['dataset'] for x in v], 'eval_ids': [x['eval_id'] for x in v]} for k, v in list(dup_groups.items())[:10]],
        },
        'keyword_controls': {
            'raw_records_300_plus_150': len(kw), 'unique_ids': len({r['id'] for r in kw}),
            'unique_image_question': len({(r['image'], r['question']) for r in kw}),
            'unique_parent_charts': len({r['parent_chart_id'] for r in kw}),
            'exact_iq_overlap_with_gold1050': len({(r['image'], r['question']) for r in kw} & iq),
            'parent_overlap_with_gold1050': len({r['parent_chart_id'] for r in kw} & {g['parent_chart_id'] for g in gold}),
            'parent_overlap_with_h_lookup': len({r['parent_chart_id'] for r in kw} & {g['parent_chart_id'] for g in by_ds['h_lookup']}),
            'note': 'Keyword variants are distinct question texts on 75 parent charts that are the same parent set used by 75 H-lookup parents; they are not independent of those parent charts for clustered inference.',
        },
        'heldout_instruction_sentinels': {
            'items_per_instruction': len(held),
            'unique_eval_ids': len({r['eval_id'] for r in held}),
            'unique_image_question': len({(r['image'], r['question']) for r in held}),
            'unique_parent_charts': len({r['parent_chart_id'] for r in held}),
            'repeat_across_4_instructions': '2 models x 4 instructions x 300 records = 2,400 model outputs / 300 unique items / 150 parent charts; treat as repeated measures, not independent rows.',
            'repeated_across_S1_S2': 'S0/S1/S2 each reuse the same 300 sentinel items x 4 instructions; never pool across instructions as independent samples.',
        },
        'final_freeze_guidance': {
            'seen_diagnostic_sets': ['stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup', 'dev300', 'keyword_control_450', 'heldout_instruction_sentinels', 'S1/S2_sentinels'],
            'previously_viewed_project_test_sets': ['ChartQA Clean/Official (v4/v5/v6 reports)', 'ChartQAPro Holdout (v5 report)'],
            'fresh_blind_test_sets': [],
            'raw_metric_counts_preserved': True,
            'final_aggregate_rule': 'Report raw per-dataset metrics and deduplicated item-level metrics separately; cluster inference by parent_chart_id; never claim the 2,400 repeated instruction outputs are independent.',
        },
    }
    (OUT / 'eval_dedup_audit.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    md = ['# Final evaluation deduplication audit', '', f"- Main eval gold: {len(gold)} records, {len(iq)} unique `(image, question)` pairs, {len({g['parent_chart_id'] for g in gold})} unique parent charts.", f"- Duplicate content: {len(gold)-len(iq)} extra records in {len(dup_groups)} duplicate groups (H-full/H-lookup overlap with Stage3 Original); deduplicated unique set = {len(dedup)} items; process-750 deduplicated = {len(process_dedup)} items.", f"- Keyword controls: {len(kw)} records, {len({r['id'] for r in kw})} unique IDs/questions, {len({r['parent_chart_id'] for r in kw})} parent charts; zero exact `(image, question)` overlap with eval1050, but 75 parent charts overlap H-lookup.", f"- Held-out instruction sentinels: {len(held)} distinct items per instruction, {len({r['parent_chart_id'] for r in held})} parent charts; 4 instructions x 2 models = 2,400 outputs are repeated measures, not 2,400 independent samples.", '', '## Rules frozen for final archival reporting', '',
           '- Raw per-dataset metrics remain unchanged; deduplicated item-level summaries are labeled separately.',
           '- Inference intervals must cluster by parent_chart_id; repeated instruction/S1/S2 outputs never counted as independent samples.',
           '- All listed evaluation sets are seen diagnostic/development sets; no fresh blind test set was available. ChartQA Clean/Official and ChartQAPro Holdout were previously viewed in earlier project stages and remain marked as such.', '',
           'Artifact: `eval_dedup_audit.json`.']
    (OUT / 'eval_dedup_audit.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'gold_raw': len(gold), 'gold_unique_iq': len(iq), 'dup_extra': len(gold)-len(iq), 'process_dedup': len(process_dedup), 'kw_unique': len(kw), 'heldout_unique': len(held)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
