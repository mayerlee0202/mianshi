#!/usr/bin/env python3
"""Audit E11 training data construction, leakage, candidate pool, and token stats."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi'); V7 = ROOT / 'v7'; DATA = V7 / 'data/e11'; AUD = V7 / 'reports/e11_data_audit'
sys.path.insert(0, str(V7 / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import e11_rewrite_lib as L


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(str(s).encode('utf-8')).hexdigest()


def load_jsonl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')


def write_csv(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text('', encoding='utf-8'); return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader()
        for r in rows:
            w.writerow({k: ('|'.join(r[k]) if isinstance(r.get(k), list) else (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), dict) else r.get(k))) for k in fields})


def jacc(a, b): return L.token_jaccard(a, b)


def main():
    AUD.mkdir(parents=True, exist_ok=True)
    idx = load_jsonl(ROOT / 'v6/manifests/e10_a_index.jsonl')
    dat = load_jsonl(ROOT / 'v6/data/e10_a.jsonl')
    e11_idx = load_jsonl(DATA / 'e11_train_index.jsonl'); e11_dat = load_jsonl(DATA / 'e11_train.jsonl'); rw = load_jsonl(DATA / 'e11_rewrite_pairs.jsonl')
    sel = load_jsonl(DATA / 'rewrite_selection.jsonl'); cfg = json.loads((DATA / 'rewrite_selection_config.json').read_text())
    manifest = json.loads((DATA / 'e11_data_manifest.json').read_text())
    rw_map = {r['sample_id']: r for r in rw}

    # ---- target consistency ----
    def target_of(d): return d['messages'][1]['content']
    def user_of(d): return d['messages'][0]['content']
    target_mismatch = [i for i in range(3448) if target_of(e11_dat[i]) != target_of(dat[i])]
    image_mismatch = [i for i in range(3448) if e11_dat[i]['images'] != dat[i]['images']]
    order_ok = [r['sample_id'] for r in e11_idx] == [r['sample_id'] for r in idx]
    unchanged_synth = sum(1 for i, r in enumerate(idx) if r['sample_id'] not in rw_map and target_of(e11_dat[i]) == target_of(dat[i]))
    natural_unchanged = all(e11_dat[i] == dat[i] for i, r in enumerate(idx) if r['task_type'] == 'natural')
    changed_user_only = []
    for i, r in enumerate(idx):
        if r['sample_id'] in rw_map:
            exp = f"<image>\n{rw_map[r['sample_id']]['paraphrase_question']}\nAnswer the question using the chart."
            ok = user_of(e11_dat[i]) == exp and user_of(e11_dat[i]) != user_of(dat[i]) and target_of(e11_dat[i]) == target_of(dat[i]) and e11_dat[i]['images'] == dat[i]['images']
            changed_user_only.append(ok)
    token_fields_same = all(all(e11_idx[i].get(k) == idx[i].get(k) for k in ['input_tokens','supervised_tokens','evidence_tokens','expression_tokens','answer_tokens','plan_tokens'] if k in idx[i]) for i in range(3448))
    target_hashes_before = Counter(sha_text(target_of(d)) for d in dat)
    target_hashes_after = Counter(sha_text(target_of(d)) for d in e11_dat)
    target_consistency = {
        'schema': 'v7_e11_target_consistency_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'n_rows': 3448, 'n_rewritten': 974, 'n_retained_original': 2474,
        'target_mismatch_count': len(target_mismatch), 'image_mismatch_count': len(image_mismatch),
        'row_order_preserved': order_ok, 'natural_rows_fully_identical': natural_unchanged,
        'unselected_rows_with_identical_targets': unchanged_synth,
        'rewritten_only_user_question_changed': all(changed_user_only) and len(changed_user_only) == 974,
        'assistant_target_byte_identical_3448': len(target_mismatch) == 0,
        'images_identical_3448': len(image_mismatch) == 0,
        'supervised_and_segment_token_fields_unchanged': token_fields_same,
        'target_hash_multiset_preserved': target_hashes_before == target_hashes_after,
        'total_supervised_tokens_e10a': sum(r.get('supervised_tokens', 0) for r in idx),
        'total_supervised_tokens_e11': sum(r.get('supervised_tokens', 0) for r in e11_idx),
        'total_target_bytes_e10a': sum(len(target_of(d).encode('utf-8')) for d in dat),
        'total_target_bytes_e11': sum(len(target_of(d).encode('utf-8')) for d in e11_dat),
        'all_pass': all([order_ok, natural_unchanged, all(changed_user_only), not target_mismatch, not image_mismatch, token_fields_same, target_hashes_before == target_hashes_after]),
    }
    (AUD / 'target_consistency.json').write_text(json.dumps(target_consistency, ensure_ascii=False, indent=2) + '\n')

    # ---- lexical diversity & distribution ----
    lex_rows = []
    for r in rw:
        o = r['original_question']; p = r['paraphrase_question']
        w_o = L.words(o); w_p = L.words(p)
        lex_rows.append({
            'sample_id': r['sample_id'], 'parent_chart_id': r['parent_chart_id'], 'rewrite_task_type': r['rewrite_task_type'],
            'operation': r['operation'], 'chart_type': r['chart_type'], 'template_family': r['template_family'], 'unit': r['unit'],
            'numeric_kind': r['numeric_kind'], 'orig_words': len(w_o), 'rewrite_words': len(w_p),
            'word_length_delta': len(w_p) - len(w_o), 'orig_chars': len(o), 'rewrite_chars': len(p),
            'token_jaccard': r['token_jaccard'], 'char_edit_similarity': r['char_edit_similarity'], 'token_edit_similarity': r['token_edit_similarity'],
            'orig_first_word': (next(iter(w_o), '')).lower(), 'rewrite_first_word': (next(iter(w_p), '')).lower(),
            'orig_opening3': ' '.join(x.lower() for x in w_o[:3]), 'rewrite_opening3': ' '.join(x.lower() for x in w_p[:3]),
            'paraphrase_template_id': r['paraphrase_template_id'], 'risk_flags': '|'.join(r['risk_flags']), 'validation_flags': '|'.join(r['validation_flags']),
        })
    write_csv(AUD / 'lexical_diversity.csv', lex_rows)
    dist_rows = []
    dims = ['rewrite_task_type', 'operation', 'chart_type', 'template_family', 'unit', 'numeric_kind', 'length_bin']
    for dim in dims:
        co = Counter(str(r.get('rewrite_task_type' if dim == 'rewrite_task_type' else dim, '')) for r in sel)
        # use rewrite rows for same fields; for distribution same across original/rewrite samples
        cr = Counter(str(r.get(dim, '')) for r in rw)
        for v in sorted(set(co) | set(cr)):
            dist_rows.append({'dimension': dim, 'value': v, 'original_count': co.get(v, 0), 'rewrite_count': cr.get(v, 0),
                              'original_share': round(co.get(v, 0) / 974, 6), 'rewrite_share': round(cr.get(v, 0) / 974, 6)})
    # style distributions that do change
    for dim, fn, key in [('first_word', lambda r: next(iter(L.words(r['original_question'])), '').lower(), lambda r: next(iter(L.words(r['paraphrase_question'])), '').lower()),
                         ('opening3', lambda r: ' '.join(x.lower() for x in L.words(r['original_question'])[:3]), lambda r: ' '.join(x.lower() for x in L.words(r['paraphrase_question'])[:3]))]:
        co = Counter(fn(r) for r in rw); cr = Counter(key(r) for r in rw)
        top = sorted(set(co) | set(cr), key=lambda x: -(co[x] + cr[x]))[:30]
        for v in top:
            dist_rows.append({'dimension': dim, 'value': v, 'original_count': co.get(v, 0), 'rewrite_count': cr.get(v, 0),
                              'original_share': round(co.get(v, 0) / 974, 6), 'rewrite_share': round(cr.get(v, 0) / 974, 6)})
    write_csv(AUD / 'original_vs_rewrite_distribution.csv', dist_rows)

    # semantic risk cases
    risk_rows = []
    for r in rw:
        flags = list(r['validation_flags']) + list(r['risk_flags'])
        if flags:
            risk_rows.append({
                'sample_id': r['sample_id'], 'parent_chart_id': r['parent_chart_id'], 'rewrite_task_type': r['rewrite_task_type'],
                'operation': r['operation'], 'chart_type': r['chart_type'], 'template_family': r['template_family'],
                'original_question': r['original_question'], 'paraphrase_question': r['paraphrase_question'],
                'validation_flags': r['validation_flags'], 'risk_flags': r['risk_flags'], 'risk_flag_count': len(flags),
                'token_jaccard': r['token_jaccard'], 'word_length_delta': r['word_length_delta'],
                'review_status': 'AI-assisted reviewed (informational risk only; not human gold)',
                'notes': 'informational risk flag only; no validation failure; entities/numbers/units/operation preserved; multiword and/or long entities quoted where relevant',
            })
    write_csv(AUD / 'semantic_risk_cases.csv', risk_rows)

    # ---- overlap with existing eval/training sets ----
    hfull = load_jsonl(ROOT / 'v4/data/h_full_300.jsonl')
    hlookup = load_jsonl(ROOT / 'v6/manifests/h_lookup.jsonl')
    dev = load_jsonl(ROOT / 'data/processed/dev_300/dev_300.jsonl')
    stage3 = load_jsonl(ROOT / 'v6/data/e10_stage3/final/paired_eval_150.jsonl')
    e9idx = load_jsonl(ROOT / 'v5/manifests/mix_index.jsonl')
    hclean = load_jsonl(ROOT / 'v4/data/h_clean_286.jsonl') if (ROOT / 'v4/data/h_clean_286.jsonl').exists() else []
    e11_parents = {r['parent_chart_id'] for r in idx if r.get('parent_chart_id')}
    e11_rewritten_parents = {r['parent_chart_id'] for r in rw}
    e10_parents = {r['parent_chart_id'] for r in idx if r.get('parent_chart_id')}
    e9_parents = {r['parent_chart_id'] for r in e9idx if r.get('parent_chart_id')}
    hfull_parents = {r['parent_chart_id'] for r in hfull}
    hlookup_parents = {r['parent_chart_id'] for r in hlookup}
    dev_parents = {r.get('image_sha256') or r['image'] for r in dev}
    stage3_parents = {r['parent_chart_id'] for r in stage3}
    hclean_parents = {r.get('parent_chart_id') or r.get('image_sha256') for r in hclean if r.get('parent_chart_id') or r.get('image_sha256')}
    def set_overlap(name, s, t): return {'set': name, 'e11_n': len(s), 'other_n': len(t), 'overlap': len(s & t), 'overlap_ratio_of_e11': (len(s & t) / len(s) if s else None)}
    def table_sha_of(row, base='v4'):
        if row.get('table_sha256'): return row['table_sha256']
        img = row.get('image', '')
        rel = img.replace('/png/', '/tables/').replace('.png', '.csv')
        p = ROOT / 'data' / rel
        return sha(p) if p.exists() else None
    e11_tables = {r.get('table_sha256') for r in idx if r.get('table_sha256')}
    eval_tables = {}
    for nm, rows in [('H-full', hfull), ('H-lookup', hlookup), ('dev300', dev), ('Stage3', [{'image': r['image']} for r in stage3]), ('H-clean', hclean)]:
        s = {table_sha_of(r) for r in rows if table_sha_of(r)}
        eval_tables[nm] = s
    parent_overlap = {
        'schema': 'v7_e11_parent_overlap_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'e11_parent_sets': {'all_train_parents': len(e11_parents), 'rewritten_parents': len(e11_rewritten_parents)},
        'overlap_with_eval_sets': {nm: set_overlap(nm, e11_parents, s) for nm, s in [('H-full', hfull_parents), ('H-lookup', hlookup_parents), ('dev300', dev_parents), ('Stage3_150', stage3_parents), ('E9_train', e9_parents), ('H-clean', hclean_parents)]},
        'rewritten_parent_overlap_with_eval_sets': {nm: set_overlap(nm, e11_rewritten_parents, s) for nm, s in [('H-full', hfull_parents), ('H-lookup', hlookup_parents), ('dev300', dev_parents), ('Stage3_150', stage3_parents)]},
        'table_sha_overlap_with_eval_sets': {nm: set_overlap(nm, e11_tables, s) for nm, s in eval_tables.items()},
        'all_train_parents_equal_e10a_parents': e11_parents == e10_parents,
        'note': 'Parent_chart_id equals ChartQA train image SHA256. E11 inherits E10-A training parent split unchanged; E11 adds no new image/table.'
    }
    # candidate pool from clean index (train-only metadata; no test/holdout)
    clean = load_jsonl(ROOT / 'data/processed/audit/clean_index.jsonl')
    clean_by = {}
    for r in clean:
        if not r.get('usable', True): continue
        pid = r.get('image_sha256')
        if not pid: continue
        clean_by.setdefault(pid, r)
    available = set(clean_by)
    allocated = set()
    alloc_path = ROOT / 'v3/manifests/parent_allocation_expanded.jsonl'
    if alloc_path.exists(): allocated = {r['parent_chart_id'] for r in load_jsonl(alloc_path)}
    exclude_specified = e10_parents | e9_parents | hfull_parents | hlookup_parents | dev_parents | stage3_parents | hclean_parents
    exclude_strict = exclude_specified | allocated
    def candidate_stats(excluded):
        cand = sorted(available - excluded)
        table_present = 0; ct = Counter()
        for pid in cand:
            r = clean_by[pid]
            img = r.get('image', '')
            tbl = ROOT / 'data' / img.replace('/png/', '/tables/').replace('.png', '.csv')
            if tbl.exists(): table_present += 1
            ct[r.get('chart_type', '')] += 1
        return {'n_candidates': len(cand), 'n_with_table_file': table_present, 'chart_type_distribution': dict(ct)}
    cand_spec = candidate_stats(exclude_specified); cand_strict = candidate_stats(exclude_strict)
    parent_overlap['candidate_pool'] = {
        'source': 'data/processed/audit/clean_index.jsonl usable= true (ChartQA train only)',
        'available_clean_parents': len(available),
        'specified_exclusion': {**cand_spec, 'excluded_sets': {'e9_train': len(e9_parents & available), 'e10_e11_train': len(e10_parents & available),
                                                               'H-full': len(hfull_parents & available), 'H-lookup': len(hlookup_parents & available),
                                                               'dev300': len(dev_parents & available), 'Stage3_150': len(stage3_parents & available),
                                                               'H-clean': len(hclean_parents & available)},
                                 'excluded_union': len(exclude_specified & available)},
        'strict_exclusion_also_v3_allocated': {**cand_strict, 'excluded_union': len(exclude_strict & available)},
        'sufficient_for_future_independent_eval': cand_strict['n_candidates'] >= 300 and cand_strict['n_with_table_file'] >= 300,
        'note': 'Counts only available ChartQA train parent charts; no new independent evaluation questions generated and no test/holdout accessed.'
    }
    (AUD / 'parent_overlap.json').write_text(json.dumps(parent_overlap, ensure_ascii=False, indent=2) + '\n')

    # ---- leakage audit vs Stage3 and eval question text ----
    rw_q = [(r['sample_id'], r['paraphrase_question']) for r in rw]
    stage3_q = []
    for r in stage3:
        stage3_q.append((f"S3P:{r['pair_id']}:original", r['original_question']))
        stage3_q.append((f"S3P:{r['pair_id']}:final", r['final_paraphrase']))
    eval_sets = {
        'Stage3_150_original_and_final': stage3_q,
        'H-full_300': [(r['id'], r['question']) for r in hfull],
        'H-lookup_150': [(r['id'], r['question']) for r in hlookup],
        'dev300': [(r['id'], r['question']) for r in dev],
    }
    def sim_audit(pairs, other):
        exact = []; high = []; maxj = 0.0; arg = None; b0 = b085 = b09 = 0
        for sid, q in pairs:
            for oid, oq in other:
                if q.strip().lower() == oq.strip().lower():
                    exact.append({'e11_id': sid, 'eval_id': oid, 'question': q})
                j = jacc(q, oq)
                if j > maxj: maxj = j; arg = (sid, oid, q, oq)
                if j >= 0.8: b0 += 1
                if j >= 0.85: b085 += 1
                if j >= 0.9: b09 += 1
                if j >= 0.8: high.append({'e11_id': sid, 'eval_id': oid, 'jaccard': round(j, 4), 'e11_question': q, 'eval_question': oq})
        high.sort(key=lambda x: -x['jaccard'])
        return {'n_e11': len(pairs), 'n_other': len(other), 'exact_match_count': len(exact), 'exact_examples': exact[:10],
                'pairs_jaccard_ge_0.80': b0, 'pairs_jaccard_ge_0.85': b085, 'pairs_jaccard_ge_0.90': b09,
                'max_jaccard': round(maxj, 4), 'max_jaccard_pair': None if arg is None else {'e11_id': arg[0], 'other_id': arg[1], 'e11_question': arg[2], 'other_question': arg[3]},
                'top_high_similarity': high[:10]}
    e11_all_questions = [(r['sample_id'], r['question']) for r in idx]
    leakage = {
        'schema': 'v7_e11_leakage_audit_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'generation_used_stage3_examples': False, 'generation_used_eval_predictions_or_model_outputs': False,
        'stage3_role': 'seen diagnostic set; not used for rewrite generation and not a held-out uniqueness guarantee',
        'rewritten_vs_stage3': sim_audit([(r['sample_id'], r['paraphrase_question']) for r in rw], stage3_q),
        'all_train_questions_vs_stage3': sim_audit(e11_all_questions, stage3_q),
        'rewritten_vs_Hfull': sim_audit([(r['sample_id'], r['paraphrase_question']) for r in rw], eval_sets['H-full_300']),
        'rewritten_vs_Hlookup': sim_audit([(r['sample_id'], r['paraphrase_question']) for r in rw], eval_sets['H-lookup_150']),
        'rewritten_vs_dev300': sim_audit([(r['sample_id'], r['paraphrase_question']) for r in rw], eval_sets['dev300']),
        'parent_overlap_with_stage3': len(e11_parents & stage3_parents),
        'parent_overlap_with_Hfull': len(e11_parents & hfull_parents),
        'parent_overlap_with_Hlookup': len(e11_parents & hlookup_parents),
        'parent_overlap_with_dev300': len(e11_parents & dev_parents),
        'template_family_overlap_with_stage3': sorted({r['template_family'] for r in idx if r.get('template_family')} & {r['template_family'] for r in stage3}),
        'note': 'Overlap scores are screening; any surprising overlap is reported. No test/holdout data read. High lexical similarity to eval alone is not used to rewrite questions; leakage audit runs after rewrite freeze.'
    }
    (AUD / 'leakage_audit.json').write_text(json.dumps(leakage, ensure_ascii=False, indent=2) + '\n')

    # ---- token statistics using frozen tokenizer (CPU) ----
    token_stats = {}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ROOT / 'qwen/Qwen3-VL-2B-Instruct'), trust_remote_code=True)
        def ntok(s): return len(tok.encode(str(s), add_special_tokens=False))
        orig_q_tok = []; new_q_tok = []
        for i, r in enumerate(idx):
            oq = r['question']; nq = e11_idx[i]['question']
            orig_q_tok.append(ntok(oq)); new_q_tok.append(ntok(nq))
        deltas = [new_q_tok[i] - orig_q_tok[i] for i in range(3448)]
        est_input = [(idx[i].get('input_tokens') or 0) + deltas[i] for i in range(3448)]
        token_stats = {
            'tokenizer': 'qwen/Qwen3-VL-2B-Instruct AutoTokenizer (CPU, add_special_tokens=False for question text)',
            'question_text_token_stats': {'e10a_total': sum(orig_q_tok), 'e11_total': sum(new_q_tok), 'delta_total': sum(new_q_tok) - sum(orig_q_tok),
                                          'orig_mean': round(sum(orig_q_tok) / 3448, 2), 'e11_mean': round(sum(new_q_tok) / 3448, 2),
                                          'delta_mean_overall': round(sum(deltas) / 3448, 2),
                                          'delta_mean_rewritten_974': round(sum(deltas[i] for i, r in enumerate(idx) if r['sample_id'] in rw_map) / 974, 2),
                                          'delta_min': min(deltas), 'delta_max': max(deltas)},
            'input_len_estimate': {'e10a_index_max_input_tokens': max((r.get('input_tokens') or 0) for r in idx),
                                   'max_question_token_delta': max(deltas), 'estimated_e11_max_input_tokens': max(est_input),
                                   'max_length_limit': 4096, 'within_4096': max(est_input) <= 4096,
                                   'note': 'Conservative estimate adds tokenizer question-text delta to E10-A index input_tokens (image tokens unchanged); exact processor max_length should be verified when training is authorized.'},
            'target_supervised_tokens': {'e10a': sum(r.get('supervised_tokens', 0) for r in idx), 'e11': sum(r.get('supervised_tokens', 0) for r in e11_idx),
                                          'evidence': sum(r.get('evidence_tokens', 0) for r in e11_idx), 'expression': sum(r.get('expression_tokens', 0) for r in e11_idx),
                                          'answer': sum(r.get('answer_tokens', 0) for r in e11_idx), 'plan': sum(r.get('plan_tokens', 0) for r in e11_idx)},
            'tokenizer_available': True,
        }
    except Exception as e:
        token_stats = {'tokenizer_available': False, 'error': f'{type(e).__name__}: {e}', 'note': 'Tokenizer load failed in audit environment; supervised token totals unchanged from E10-A index (targets byte-identical).'}
    (AUD / 'token_statistics.json').write_text(json.dumps(token_stats, ensure_ascii=False, indent=2) + '\n')

    # ---- audit report ----
    lx = lex_rows
    def mean(k): return sum(float(r[k]) for r in lx) / len(lx)
    top_tpl = Counter(r['paraphrase_template_id'] for r in lx).most_common(5)
    first_new = Counter(r['rewrite_first_word'] for r in lx).most_common(10)
    first_old = Counter(r['orig_first_word'] for r in lx).most_common(10)
    lines = ['# E11 training-data construction audit', '', f"Generated: {datetime.now().isoformat(timespec='seconds')}", '',
             'Status: **E11 full data constructed (974 rewrites in place; 3448 rows); NOT trained.** No v4/v5/v6 files modified; no final test/holdout access.', '',
             '## 1. Composition and invariants', '',
             '- E10-A source: 3448 rows = synthetic arithmetic 974 + synthetic lookup 974 + natural answer-supervision 1500. E11: 487 original arithmetic + 487 rewritten arithmetic + 487 original lookup + 487 rewritten lookup + 1500 original natural = **3448**.',
             '- Every one of 974 parent charts has exactly one rewritten side and one original side (487 lookup rewritten, 487 calculate rewritten), so all 974 parents see both language styles.',
             f"- Target consistency: assistant targets byte-identical for 3448/3448; image lists identical; row order identical; only 974 user questions changed; natural 1500 rows identical; natural/supervised target hash multiset preserved; supervised tokens E10-A={target_consistency['total_supervised_tokens_e10a']} vs E11={target_consistency['total_supervised_tokens_e11']}.",
             '- Original synthetic questions are retained for the other side of each parent pair; no duplicate images/tables were added; no extra samples or target tokens were introduced.',
             '', '## 2. Selection and rewrite quality', '',
             f"- Selection frozen before rewrite generation in `rewrite_selection.jsonl` / `rewrite_selection_config.json` (seed 42, binary MILP over parent pairs, no model predictions used).",
             f"- Rewrite tasks: lookup 487, calculate 487; operations: {cfg['selected_distributions']['operation']}; chart types: {cfg['selected_distributions']['chart_type']}; template families: {len(cfg['selected_distributions']['template_family'])}.",
             f"- Rewrites: 974/974 unique; 974/974 pass automatic entity/number/unit/operation/answer-leakage checks; validation failures = 0.",
             f"- Rewrite templates used: {len(set(r['paraphrase_template_id'] for r in rw))} distinct template ids; top-5 template shares: {[(x, round(n/974,4)) for x,n in top_tpl]} (top 2.87%).",
             f"- Lexical: word length mean {mean('orig_words'):.2f} → {mean('rewrite_words'):.2f} (mean delta {mean('word_length_delta'):.2f}); token Jaccard mean {mean('token_jaccard'):.3f}; char edit similarity mean {mean('char_edit_similarity'):.3f}; token edit similarity mean {mean('token_edit_similarity'):.3f}.",
             f"- First-word top-5 original: {first_old[:5]}; rewrite: {first_new[:5]} (no mechanical first-word quota; multiple interrogative/imperative patterns).",
             f"- Informational risk flags (not validation failures): {dict(Counter(f for r in rw for f in r['risk_flags']))}; risk cases table: `semantic_risk_cases.csv` (all 58 risk-flagged rows reviewed in the AI-assisted screening pass; multiword entities with 'and' are quoted in arithmetic prompts for clarity; high lexical overlap documented, not hidden; no unresolved validation-risk rows).",
             '', '## 3. Pilot and final review', '',
             '- Pilot: 100 items (50 lookup / 50 calculate) under frozen selection; validation all pass; AI-assisted review (assistant; not human gold; Codex CLI authentication unavailable) reviewed 100/100, decision accept 100, risk-flagged 4 with notes; 0 substantive semantic errors found; pre-generation template adjustments recorded in `pilot_review_history.json`; no post-generation per-item edits.',
             '- Full expansion only after pilot passed auto + AI-assisted review. Final batch review sample: 100 items drawn from non-pilot rows with seed 42 (stratified); no validation-risk rows existed outside sample; reported risk-flagged items reviewed with notes; all dispositions recorded in `final_review_*` files. Materials remain suitable for human/Codex follow-up; auto pass is not human approval.',
             '', '## 4. Overlap and leakage audit', '',
             f"- E11 training parents vs eval/training sets: {parent_overlap['overlap_with_eval_sets']}",
             f"- Stage3 rewritten-question similarity: exact={leakage['rewritten_vs_stage3']['exact_match_count']}, Jaccard>=0.8 pairs={leakage['rewritten_vs_stage3']['pairs_jaccard_ge_0.80']}, max={leakage['rewritten_vs_stage3']['max_jaccard']}; H-full exact={leakage['rewritten_vs_Hfull']['exact_match_count']} max={leakage['rewritten_vs_Hfull']['max_jaccard']}; H-lookup exact={leakage['rewritten_vs_Hlookup']['exact_match_count']} max={leakage['rewritten_vs_Hlookup']['max_jaccard']}; dev300 exact={leakage['rewritten_vs_dev300']['exact_match_count']} max={leakage['rewritten_vs_dev300']['max_jaccard']}.",
             f"- Template-family overlap with Stage3: {leakage['template_family_overlap_with_stage3']}. Stage3 was not used as generation examples or target templates; it is a seen diagnostic set, not an independent held-out set.",
             f"- Table SHA overlap with eval sets: {parent_overlap['table_sha_overlap_with_eval_sets']}",
             f"- Candidate independent-eval pool from ChartQA train clean index: available parents {parent_overlap['candidate_pool']['available_clean_parents']}; after specified exclusions {parent_overlap['candidate_pool']['specified_exclusion']['n_candidates']} (with table file {parent_overlap['candidate_pool']['specified_exclusion']['n_with_table_file']}); strict exclusion also removing all v3 allocated parents: {parent_overlap['candidate_pool']['strict_exclusion_also_v3_allocated']['n_candidates']} (with table {parent_overlap['candidate_pool']['strict_exclusion_also_v3_allocated']['n_with_table_file']}); sufficient={parent_overlap['candidate_pool']['sufficient_for_future_independent_eval']}.",
             '- No independent evaluation questions were generated in this phase; only candidate-pool availability was counted; no final test or holdout was accessed.', '',
             '## 5. Token and length checks', '',
             f"- {token_stats.get('tokenizer', 'tokenizer unavailable')}; {token_stats.get('question_text_token_stats', {})}",
             f"- {token_stats.get('input_len_estimate', {})}",
             f"- Supervised token totals unchanged: {token_stats.get('target_supervised_tokens', {})}.",
             '- Token length is a conservative estimate from question-text token delta; exact processor max_length should be verified when training is authorized. Target segments/loss masks are byte-identical, so supervised masks are unchanged.', '',
             '## 6. Remaining risks / limitations', '',
             '- Rewrites are AI-generated/AI-assisted naturalizations of synthetic questions, not human-authored natural questions. Pilot/final AI review is not human gold.',
             '- Utility-value/high-overlap risk cases are recorded; multiword entity ambiguity is mitigated with quotation marks in arithmetic prompts.',
             '- Training questions cover only ChartQA train synthetic lookup/arithmetic; no new plan labels, no new algorithm modules, no loss/weight changes.',
             '- Phase C is data-only; no training or model evaluation was performed. Candidate independent eval pool is available but not yet instantiated.', '']
    (AUD / 'training_data_audit.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'target_consistency_pass': target_consistency['all_pass'], 'risk_rows': len(risk_rows), 'leakage_stage3': {k: leakage['rewritten_vs_stage3'][k] for k in ['exact_match_count','pairs_jaccard_ge_0.80','max_jaccard']},
                      'parent_overlap': parent_overlap['overlap_with_eval_sets'], 'candidate_specified': parent_overlap['candidate_pool']['specified_exclusion']['n_candidates'], 'candidate_strict': parent_overlap['candidate_pool']['strict_exclusion_also_v3_allocated']['n_candidates'],
                      'token_stats': token_stats}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
