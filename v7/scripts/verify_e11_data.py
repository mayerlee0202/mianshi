#!/usr/bin/env python3
"""Independent data validation for E11 construction (no training/inference)."""
import csv, hashlib, json, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi'); DATA = ROOT / 'v7/data/e11'; AUD = ROOT / 'v7/reports/e11_data_audit'
sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'scripts'))
import e11_rewrite_lib as L

def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def loadl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

def main():
    checks = []
    def add(n, ok, detail=None): checks.append({'name': n, 'pass': bool(ok), 'detail': detail})
    e10 = loadl(ROOT / 'v6/data/e10_a.jsonl'); e10i = loadl(ROOT / 'v6/manifests/e10_a_index.jsonl')
    e11 = loadl(DATA / 'e11_train.jsonl'); e11i = loadl(DATA / 'e11_train_index.jsonl')
    rw = loadl(DATA / 'e11_rewrite_pairs.jsonl'); sel = loadl(DATA / 'rewrite_selection.jsonl')
    cfg = json.loads((DATA / 'rewrite_selection_config.json').read_text())
    dm = json.loads((DATA / 'e11_data_manifest.json').read_text())
    add('counts_3448_974', len(e10) == len(e11) == len(e11i) == 3448 and len(rw) == len(sel) == 974)
    add('selection_487_lookup_487_calculate_unique_parents', Counter(r['rewrite_task_type'] for r in sel) == {'lookup': 487, 'calculate': 487} and len({r['parent_chart_id'] for r in sel}) == 974 and len({r['sample_id'] for r in sel}) == 974)
    add('pilot_and_full_review', len(cfg['pilot_ids']) == 100 and sum(1 for r in rw if r['sample_id'] in set(cfg['pilot_ids'])) == 100)
    # target/images/order only user change for selected
    target_ok = all(e11[i]['messages'][1]['content'] == e10[i]['messages'][1]['content'] and e11[i]['images'] == e10[i]['images'] for i in range(3448))
    order_ok = [r['sample_id'] for r in e11i] == [r['sample_id'] for r in e10i]
    rwmap = {r['sample_id']: r for r in rw}
    sel_idx_ok = all(e11i[i]['question'] == (rwmap[r['sample_id']]['paraphrase_question'] if r['sample_id'] in rwmap else r['question']) for i, r in enumerate(e10i))
    only_user_ok = True; natural_ok = True
    for i, r in enumerate(e10i):
        d0, d1 = e10[i], e11[i]
        if r['task_type'] == 'natural' and d0 != d1: natural_ok = False
        if r['sample_id'] in rwmap:
            exp_u = f"<image>\n{rwmap[r['sample_id']]['paraphrase_question']}\nAnswer the question using the chart."
            if d1['messages'][0]['content'] != exp_u or d1['messages'][1]['content'] != d0['messages'][1]['content']:
                only_user_ok = False
        else:
            if d1 != d0: only_user_ok = False
    add('targets_images_order_unchanged', target_ok and order_ok, None)
    add('only_974_user_questions_changed', only_user_ok, None)
    add('natural_1500_unchanged', natural_ok, None)
    add('supervised_loss_tokens_unchanged', all(all(e11i[i].get(k) == e10i[i].get(k) for k in ['supervised_tokens','evidence_tokens','expression_tokens','answer_tokens','plan_tokens']) for i in range(3448)))
    add('all_rewrites_validate_no_flags', all(not r['validation_flags'] for r in rw), sum(1 for r in rw if r['validation_flags']))
    add('rewrites_unique_974', len({L.norm_space(r['paraphrase_question']).lower() for r in rw}) == 974)
    add('pilot_review_100_accept', all(r.get('review_status') == 'accept' for r in loadl(ROOT / 'v7/reports/e11_pilot/pilot_100.jsonl')))
    add('final_review_n100_accept', all(r.get('review_status') == 'accept' for r in loadl(AUD / 'final_review_sample.jsonl')) and len(loadl(AUD / 'final_review_sample.jsonl')) == 100)
    # no parent overlap with eval sets
    po = json.loads((AUD / 'parent_overlap.json').read_text())
    add('no_eval_parent_overlap', all(po['overlap_with_eval_sets'][k]['overlap'] == 0 for k in ['H-full','H-lookup','dev300','Stage3_150']), {k: po['overlap_with_eval_sets'][k]['overlap'] for k in ['H-full','H-lookup','dev300','Stage3_150']})
    add('candidate_pool_available', po['candidate_pool']['sufficient_for_future_independent_eval'] and po['candidate_pool']['strict_exclusion_also_v3_allocated']['n_with_table_file'] >= 300, po['candidate_pool']['strict_exclusion_also_v3_allocated']['n_candidates'])
    # checksums
    ck_ok = True; ck_detail = {}
    for line in (DATA / 'checksums.sha256').read_text().splitlines():
        if not line.strip(): continue
        expected, rel = line.split('  ', 1)
        actual = sha(ROOT / rel); ck_detail[rel] = actual == expected; ck_ok = ck_ok and actual == expected
    add('data_checksums_match', ck_ok, ck_detail)
    tc = json.loads((AUD / 'target_consistency.json').read_text())
    add('target_consistency_all_pass', tc['all_pass'], None)
    all_pass = all(c['pass'] for c in checks)
    res = {'schema': 'v7_e11_independent_data_check_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'), 'all_pass': all_pass,
           'n_checks': len(checks), 'n_failed': sum(not c['pass'] for c in checks), 'checks': checks,
           'counts': {'train_rows': len(e11), 'rewritten': len(rw), 'pilot': 100, 'final_review': len(loadl(AUD / 'final_review_sample.jsonl'))}}
    (AUD / 'independent_data_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': all_pass, 'n_checks': len(checks), 'failed': [c for c in checks if not c['pass']]}, ensure_ascii=False, indent=2))
    if not all_pass: raise SystemExit(1)

if __name__ == '__main__':
    main()
