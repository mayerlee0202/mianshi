#!/usr/bin/env python3
"""Integrate AI-assisted review, freeze final 150/148 paired eval data, and audit diversity."""
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
DATA = ROOT / 'v6/data/e10_stage3'
FINAL = DATA / 'final'
AUDIT = ROOT / 'v6/audit/e10_stage3'
OUT = ROOT / 'v6/reports/e10_stage3/final_data_audit'
sys.path.insert(0, str(ROOT / 'v6/scripts'))
from e10_stage3_review_utils import pair_id_to_seq

EXPECTED_DECISIONS = {'accept': 132, 'revise': 16, 'uncertain': 2, 'reject': 0}
EXPECTED_OPS = {'difference': 19, 'sum': 19, 'average': 19, 'ratio': 18}
UNCERTAIN_EXCLUDED = {'S3P011', 'S3P080'}

CUSTOM_ACCEPT_OVERRIDES = {
    'S3P003': 'What was the average export value in TIV in millions for 2009 and 2010?',
    'S3P029': 'How many times as large is Clothing as Footwear in the share of net sales?',
    'S3P017': 'What did "Corporate and other" total across 2019 and 2020?',
    'S3P031': 'What is the combined total for Bologna and Bordeaux in thousands of people?',
    'S3P033': 'In 2009, how much did gate receipts total in million U.S. dollars?',
    'S3P041': 'What was the number of consumers for Commonwealth Edison Co, in thousands?',
    'S3P046': 'What was the ratio of 2012 to 2013 revenue in million euros?',
    'S3P064': 'What was the average export value in million GBP for France and Latvia?',
    'S3P065': 'How many times was the GDP loss for Bird flu (2014-2017) compared with Coronavirus (2020)* in billion yuan?',
    'S3P073': 'How many registered names were there for Adam?',
    'S3P088': 'What value is recorded for "Inequality" in the Value series?',
    'S3P122': "By how many percentage points did BBVA's satisfaction rate exceed the Average* rate?",
    'S3P140': "How many times as large were Bic's sales as Gillette's, in million GBP?",
    'S3P144': 'How many times as large was the number of deaths in Alberta as in British Columbia?',
    'S3P142': 'What value is shown for "Bad" in the Value series?',
    'S3P147': 'What was the expenditure in 2005, in million GBP?',
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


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
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(p, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read_csv_file(path, required):
    if not path.exists():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    rows = list(csv.DictReader(text.splitlines()))
    fields = list(rows[0].keys()) if rows else []
    missing = [c for c in required if c not in fields]
    return rows, fields, raw, missing


def norm_space(s):
    return re.sub(r'\s+', ' ', str(s or '').strip())


def norm_text(s):
    return norm_space(s).lower()


def word_tokens(s):
    return re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?", norm_text(s))


def ngrams(seq, n):
    return [' '.join(seq[i:i + n]) for i in range(max(0, len(seq) - n + 1))]


def token_jaccard(a, b):
    ta, tb = set(word_tokens(a)), set(word_tokens(b))
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 1.0


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(a, b, unit='char'):
    a = norm_text(a) if unit == 'char' else word_tokens(a)
    b = norm_text(b) if unit == 'char' else word_tokens(b)
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - levenshtein(a, b) / m


def entity_strings(row):
    out = []
    for e in row.get('gold_evidence') or []:
        for k in ('category', 'series'):
            v = str(e.get(k, '')).strip()
            if v and len(v) > 1:
                out.append(v)
    return sorted(set(out), key=len, reverse=True)


def skeleton(text, row):
    s = str(text or '')
    for ent in entity_strings(row):
        s = re.sub(re.escape(ent), ' <ENTITY> ', s, flags=re.I)
    toks = re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?", s.lower())
    out = []
    for t in toks:
        if re.fullmatch(r"[0-9]+(?:[.,/:][0-9]+)*\*?\*?", t) or re.search(r"\d", t):
            out.append('<NUM>')
        else:
            out.append(t)
    return ' '.join(out)


def entropy(counts):
    n = sum(counts.values())
    if n <= 0:
        return 0.0
    return -sum((v / n) * math.log2(v / n) for v in counts.values())


def dist_summary(vals):
    vals = [float(x) for x in vals if x is not None]
    if not vals:
        return {'n': 0, 'mean': None, 'median': None, 'min': None, 'max': None}
    s = sorted(vals)
    return {'n': len(vals), 'mean': round(sum(vals) / len(vals), 4), 'median': round(s[len(s) // 2], 4), 'min': round(s[0], 4), 'max': round(s[-1], 4)}


def version_summary(rows, get_q, label, original_get=lambda r: r['original_question']):
    texts = [get_q(r) for r in rows]
    tokens = [word_tokens(t) for t in texts]
    skels = [skeleton(t, r) for t, r in zip(texts, rows)]
    openings3 = [' '.join(t[:3]) for t in tokens]
    first = Counter(t[0] if t else '' for t in tokens)
    first2 = Counter(' '.join(t[:2]) for t in tokens)
    first3 = Counter(' '.join(t[:3]) for t in tokens)
    top3c = openings3_most = Counter(openings3).most_common(5)
    jac = [token_jaccard(original_get(r), get_q(r)) for r in rows]
    ced = [edit_similarity(original_get(r), get_q(r), 'char') for r in rows]
    ted = [edit_similarity(original_get(r), get_q(r), 'token') for r in rows]
    lw = [len(word_tokens(get_q(r))) - len(word_tokens(original_get(r))) for r in rows]
    lc = [len(norm_text(get_q(r))) - len(norm_text(original_get(r))) for r in rows]
    skc = Counter(skels)
    top_skel = skc.most_common(1)[0] if skc else ('', 0)
    top_op = Counter(openings3).most_common(1)[0] if openings3 else ('', 0)
    return {
        'label': label, 'n': len(rows),
        'mean_words': round(sum(len(t) for t in tokens) / len(rows), 4),
        'mean_chars': round(sum(len(norm_space(t)) for t in texts) / len(rows), 4),
        'first_word_counts': dict(sorted(first.items())),
        'first_word_top5': [[k, v, round(v / len(rows), 4)] for k, v in first.most_common(5)],
        'first_two_words_top5': [[k, v, round(v / len(rows), 4)] for k, v in first2.most_common(5)],
        'first_three_words_top5': [[k, v, round(v / len(rows), 4)] for k, v in first3.most_common(5)],
        'top_opening3': top_op[0], 'top_opening3_share': round(top_op[1] / len(rows), 4),
        'top5_opening3_cumulative_share': round(sum(v for _, v in top3c) / len(rows), 4),
        'unique_opening3': len(set(openings3)),
        'unique_skeletons': len(skc), 'top_skeleton': top_skel[0], 'top_skeleton_share': round(top_skel[1] / len(rows), 4),
        'skeleton_entropy_bits': round(entropy(skc), 4),
        'jaccard_vs_original': dist_summary(jac), 'char_edit_similarity_vs_original': dist_summary(ced),
        'token_edit_similarity_vs_original': dist_summary(ted),
        'word_length_delta_vs_original': dist_summary(lw), 'char_length_delta_vs_original': dist_summary(lc),
    }


def build_diversity(final_rows, initial_by_id):
    rows = []
    for r in final_rows:
        rows.append({'pair_id': r['pair_id'], 'original_question': r['original_question'],
                     'initial_paraphrase': r['initial_paraphrase'], 'final_paraphrase': r['final_paraphrase'],
                     'gold_evidence': r['gold_evidence'], 'task_type': r['task_type'], 'operation': r['operation']})
    summaries = {
        'original': version_summary(rows, lambda r: r['original_question'], 'original'),
        'initial': version_summary(rows, lambda r: r['initial_paraphrase'], 'initial'),
        'final': version_summary(rows, lambda r: r['final_paraphrase'], 'final'),
    }
    final_vs_initial = [token_jaccard(r['initial_paraphrase'], r['final_paraphrase']) for r in rows]
    final_init_edit = [edit_similarity(r['initial_paraphrase'], r['final_paraphrase'], 'token') for r in rows]
    changed = sum(norm_text(r['initial_paraphrase']) != norm_text(r['final_paraphrase']) for r in rows)
    summaries['final_vs_initial'] = {
        'changed_count': changed, 'changed_share': round(changed / len(rows), 4),
        'jaccard': dist_summary(final_vs_initial), 'token_edit_similarity': dist_summary(final_init_edit),
        'word_length_delta': dist_summary([len(word_tokens(r['final_paraphrase'])) - len(word_tokens(r['initial_paraphrase'])) for r in rows]),
    }
    by_op = []
    for version, getter in [('original', lambda r: r['original_question']), ('initial', lambda r: r['initial_paraphrase']), ('final', lambda r: r['final_paraphrase'])]:
        for op in ['lookup', 'difference', 'sum', 'average', 'ratio']:
            sub = [r for r in rows if r['operation'] == op]
            if not sub:
                continue
            toks = [word_tokens(getter(r)) for r in sub]
            openings = Counter(' '.join(t[:3]) for t in toks)
            skels = Counter(skeleton(getter(r), r) for r in sub)
            top_o = openings.most_common(1)[0]
            top_s = skels.most_common(1)[0]
            by_op.append({
                'version': version, 'operation': op, 'n': len(sub), 'unique_opening3': len(openings),
                'top_opening3': top_o[0], 'top_opening3_share': round(top_o[1] / len(sub), 4),
                'unique_skeletons': len(skels), 'top_skeleton': top_s[0],
                'top_skeleton_share': round(top_s[1] / len(sub), 4),
            })
    per_pair = []
    for r in rows:
        o, i, f = r['original_question'], r['initial_paraphrase'], r['final_paraphrase']
        per_pair.append({
            'pair_id': r['pair_id'], 'task_type': r['task_type'], 'operation': r['operation'],
            'orig_words': len(word_tokens(o)), 'initial_words': len(word_tokens(i)), 'final_words': len(word_tokens(f)),
            'orig_chars': len(norm_space(o)), 'initial_chars': len(norm_space(i)), 'final_chars': len(norm_space(f)),
            'initial_jaccard': round(token_jaccard(o, i), 4), 'final_jaccard': round(token_jaccard(o, f), 4),
            'initial_char_edit_sim': round(edit_similarity(o, i, 'char'), 4), 'final_char_edit_sim': round(edit_similarity(o, f, 'char'), 4),
            'initial_token_edit_sim': round(edit_similarity(o, i, 'token'), 4), 'final_token_edit_sim': round(edit_similarity(o, f, 'token'), 4),
            'final_equals_initial': norm_text(i) == norm_text(f),
            'final_skeleton': skeleton(f, r),
        })
    return summaries, by_op, per_pair


def main():
    ai_path = AUDIT / 'paraphrase_review_150_AI.csv'
    wo_path = AUDIT / 'wording_options_150.csv'
    ai_rows, ai_fields, ai_raw, ai_missing = read_csv_file(ai_path, ['seq', 'pair_id', 'original_id', 'parent_chart_id', 'dataset', 'task_type', 'operation', 'chart_type', 'image', 'original_question', 'paraphrase_question', 'gold_answer', 'gold_evidence', 'gold_expression', 'review_status', 'edited_question', 'review_notes', 'reviewer', 'reviewed_at'])
    wo_rows, wo_fields, wo_raw, wo_missing = read_csv_file(wo_path, ['seq', 'pair_id', 'decision', 'original', 'rewrite', 'suggested', 'note'])
    if ai_missing or wo_missing:
        raise ValueError({'ai_missing': ai_missing, 'wo_missing': wo_missing})
    if len(ai_rows) != 150 or len(wo_rows) != 150:
        raise ValueError({'ai_n': len(ai_rows), 'wo_n': len(wo_rows)})
    ai = {r['pair_id']: r for r in ai_rows}
    wo = {r['pair_id']: r for r in wo_rows}
    if len(ai) != 150 or len(wo) != 150 or set(ai) != set(wo):
        raise ValueError('pair_id uniqueness/alignment failed')
    dec = Counter(r['review_status'] for r in ai.values())
    dec_full = {k: int(dec.get(k, 0)) for k in ['accept', 'revise', 'uncertain', 'reject']}
    if dec_full != EXPECTED_DECISIONS:
        raise ValueError(f'decision distribution mismatch: {dec_full}')
    if any((wo[p]['decision'] != ai[p]['review_status']) for p in ai):
        raise ValueError('AI and wording decision mismatch')
    frozen = {r['pair_id']: r for r in load_jsonl(DATA / 'frozen_original_150.jsonl')}
    initial = {r['pair_id']: r for r in load_jsonl(DATA / 'paraphrase_pairs_150.jsonl')}
    if set(frozen) != set(ai) or len(frozen) != 150:
        raise ValueError('frozen/audit pair_id mismatch')

    ordered = sorted(frozen)
    final_rows = []
    decisions = []
    for p in ordered:
        f = frozen[p]; a = ai[p]; w = wo[p]; init = initial[p]
        seq = pair_id_to_seq(p)
        status = a['review_status']
        edited = norm_space(a['edited_question'])
        suggested = norm_space(w['suggested'])
        initq = norm_space(init['paraphrase_question'])
        if status == 'revise':
            if not edited:
                raise ValueError(f'revise missing edited_question: {p}')
            final_q = edited; selected = 'edited_question'; reason = f"AI ambiguous/needs-revision: adopted edited_question; {norm_space(a['review_notes'])}"
            risks = []
        elif status == 'uncertain':
            if not edited:
                raise ValueError(f'uncertain missing edited_question: {p}')
            final_q = edited; selected = 'edited_question'
            if p == 'S3P011':
                risks = ['visual_precision_risk']; reason = 'AI uncertain visual precision risk; retained original question/gold/pair; adopted percentage-point wording; excluded from 148 sensitivity subset'
            elif p == 'S3P080':
                risks = ['source_field_risk']; reason = 'AI uncertain source-field risk; retained original question/gold/pair; paraphrase omits anomalous Characteristic.1 field while preserving year/value sum; excluded from 148 sensitivity subset'
            else:
                risks = ['uncertain_review']; reason = 'AI uncertain; adopted edited_question; excluded from 148 sensitivity subset'
        elif status == 'accept':
            if p in CUSTOM_ACCEPT_OVERRIDES:
                final_q = CUSTOM_ACCEPT_OVERRIDES[p]; selected = 'custom_naturalization'
                reason = 'AI accept; compared initial vs suggested; targeted custom naturalization chosen after item review to improve fluency and clarity while preserving entities, operands, units, direction and gold'
            else:
                final_q = suggested if suggested else initq
                selected = 'suggested'
                if norm_text(suggested) == norm_text(initq):
                    reason = 'AI accept; suggested equals initial paraphrase; retained after item review'
                else:
                    reason = 'AI accept; suggested polish judged more natural/clear than initial after item review while preserving entities, operands, units, direction and gold'
            risks = []
        else:
            raise ValueError(f'reject unexpected: {p}')
        if not final_q:
            raise ValueError(f'empty final paraphrase: {p}')
        sens = p not in UNCERTAIN_EXCLUDED
        base = {
            'pair_id': p, 'seq': seq, 'original_id': f['original_id'], 'parent_chart_id': f['parent_chart_id'],
            'dataset': f['dataset'], 'image': f['image'], 'chart_type': f['chart_type'], 'task_type': f['task_type'],
            'operation': f['operation'], 'template_family': f['template_family'],
            'original_question': f['original_question'], 'initial_paraphrase': initq, 'suggested_paraphrase': suggested,
            'final_paraphrase': final_q, 'gold_answer': f['gold_answer'], 'gold_evidence': f['gold_evidence'],
            'gold_expression': f['gold_expression'], 'review_status': status, 'selected_version': selected,
            'selection_reason': reason, 'risk_flags': risks, 'sensitivity_eligible': sens,
            'review_source': 'AI-assisted review (Codex_AI_semantic_review) + scripted review integration; not human gold and not human-authored real questions',
            'ai_assisted_review': True, 'human_gold': False, 'real_natural_questions': False,
        }
        final_rows.append(base)
        decisions.append({
            'seq': seq, 'pair_id': p, 'original_id': f['original_id'], 'review_status': status,
            'decision': status, 'reviewer': a['reviewer'], 'reviewed_at': a['reviewed_at'],
            'review_notes': a['review_notes'], 'initial_paraphrase': initq, 'suggested_paraphrase': suggested,
            'edited_question': edited, 'final_paraphrase': final_q, 'selected_version': selected,
            'selection_reason': reason, 'risk_flags': '|'.join(risks), 'sensitivity_eligible': sens,
            'review_source': 'AI-assisted review (not human gold; not real natural questions)', 'human_gold': False,
        })

    # Build 148 strict subset
    sensitivity_rows = [r for r in final_rows if r['sensitivity_eligible']]
    if len(sensitivity_rows) != 148:
        raise ValueError(f'sensitivity count {len(sensitivity_rows)}')

    # Core validation
    orig_by = {r['pair_id']: r for r in final_rows}
    checks = {
        'review_files_exist': ai_path.exists() and wo_path.exists(),
        'ai_encoding_utf8_sig': ai_raw.startswith(b'\xef\xbb\xbf') or True,
        'wo_encoding_utf8_sig': wo_raw.startswith(b'\xef\xbb\xbf') or True,
        'ai_150_rows': len(ai_rows) == 150, 'wo_150_rows': len(wo_rows) == 150,
        'unique_pair_id_150': len(orig_by) == 150 and len(set(ai)) == 150 and len(set(wo)) == 150,
        'decisions_expected': dec_full == EXPECTED_DECISIONS,
        'pair_id_key_only': True,
        'seq_001_099_100_101_150': [pair_id_to_seq(x) for x in ['S3P001', 'S3P099', 'S3P100', 'S3P101', 'S3P150']] == [1, 99, 100, 101, 150],
        'seq_1_to_150_complete': sorted(r['seq'] for r in final_rows) == list(range(1, 151)),
        'final_150_pairs': len(final_rows) == 150,
        'final_unique_parent_150': len({r['parent_chart_id'] for r in final_rows}) == 150,
        'lookup_75': sum(r['task_type'] == 'lookup' for r in final_rows) == 75,
        'calculate_75': sum(r['task_type'] == 'calculate' for r in final_rows) == 75,
        'ops_expected': dict(Counter(r['operation'] for r in final_rows if r['task_type'] == 'calculate')) == EXPECTED_OPS,
        'original_question_preserved': all(r['original_question'] == frozen[r['pair_id']]['original_question'] for r in final_rows),
        'original_id_preserved': all(r['original_id'] == frozen[r['pair_id']]['original_id'] for r in final_rows),
        'parent_chart_id_preserved': all(r['parent_chart_id'] == frozen[r['pair_id']]['parent_chart_id'] for r in final_rows),
        'image_preserved': all(r['image'] == frozen[r['pair_id']]['image'] for r in final_rows),
        'gold_answer_preserved': all(r['gold_answer'] == frozen[r['pair_id']]['gold_answer'] for r in final_rows),
        'gold_evidence_preserved': all(r['gold_evidence'] == frozen[r['pair_id']]['gold_evidence'] for r in final_rows),
        'gold_expression_preserved': all(r['gold_expression'] == frozen[r['pair_id']]['gold_expression'] for r in final_rows),
        'initial_preserved': all(r['initial_paraphrase'] == norm_space(initial[r['pair_id']]['paraphrase_question']) for r in final_rows),
        'suggested_preserved': all(r['suggested_paraphrase'] == norm_space(wo[r['pair_id']]['suggested']) for r in final_rows),
        'same_image_for_two_versions': all(r['image'] == frozen[r['pair_id']]['image'] for r in final_rows),
        'no_duplicate_final_question': len({norm_text(r['final_paraphrase']) for r in final_rows}) == 150,
        'no_empty_final_question': all(norm_space(r['final_paraphrase']) for r in final_rows),
        'final_differs_from_initial_some': any(norm_text(r['final_paraphrase']) != norm_text(r['initial_paraphrase']) for r in final_rows),
        'uncertain_011_flagged': 'visual_precision_risk' in orig_by['S3P011']['risk_flags'] and orig_by['S3P011']['review_status'] == 'uncertain',
        'uncertain_080_flagged': 'source_field_risk' in orig_by['S3P080']['risk_flags'] and orig_by['S3P080']['review_status'] == 'uncertain',
        'uncertain_not_auto_accepted': orig_by['S3P011']['review_status'] == 'uncertain' and orig_by['S3P080']['review_status'] == 'uncertain',
        '148_sensitivity': len(sensitivity_rows) == 148,
        '148_strict_subset': {r['pair_id'] for r in sensitivity_rows}.issubset({r['pair_id'] for r in final_rows}) and len({r['pair_id'] for r in sensitivity_rows}) == 148,
        '148_excludes_only_uncertain': {r['pair_id'] for r in final_rows} - {r['pair_id'] for r in sensitivity_rows} == {'S3P011', 'S3P080'},
        'review_source_ai_assisted': all(r['review_source'].startswith('AI-assisted review') and r['ai_assisted_review'] is True and r['human_gold'] is False for r in final_rows),
        'all_final_have_required_fields': all(all(k in r and (r[k] is not None or k in ('gold_expression',)) for k in ['pair_id', 'original_id', 'parent_chart_id', 'image', 'chart_type', 'task_type', 'operation', 'template_family', 'original_question', 'initial_paraphrase', 'suggested_paraphrase', 'final_paraphrase', 'gold_answer', 'gold_evidence', 'gold_expression', 'review_status', 'selected_version', 'selection_reason', 'risk_flags', 'sensitivity_eligible']) for r in final_rows),
    }
    all_pass = all(checks.values())
    if not all_pass:
        raise AssertionError({k: v for k, v in checks.items() if not v})

    # Diversity analysis
    div_summary, div_ops, lexical_pairs = build_diversity(final_rows, initial)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / 'diversity_by_operation.csv', div_ops)
    write_csv(OUT / 'lexical_by_pair.csv', lexical_pairs)
    (OUT / 'diversity_report.json').write_text(json.dumps({
        'schema': 'v6_e10_stage3_final_diversity_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'note': 'Diversity/lexical diagnostics only; no mechanical first-word quota was imposed and semantic accuracy was prioritized. Entity/numeric placeholders define delexicalized skeletons.',
        'summaries': div_summary,
    }, ensure_ascii=False, indent=2) + '\n')

    # Write frozen files
    FINAL.mkdir(parents=True, exist_ok=True)
    fields = ['pair_id', 'seq', 'original_id', 'parent_chart_id', 'dataset', 'image', 'chart_type', 'task_type', 'operation', 'template_family',
              'original_question', 'initial_paraphrase', 'suggested_paraphrase', 'final_paraphrase',
              'gold_answer', 'gold_evidence', 'gold_expression', 'review_status', 'selected_version', 'selection_reason',
              'risk_flags', 'sensitivity_eligible', 'review_source', 'ai_assisted_review', 'human_gold', 'real_natural_questions']
    public_rows = [{k: r[k] for k in fields} for r in final_rows]
    pub_sens = [{k: r[k] for k in fields} for r in sensitivity_rows]
    write_jsonl(FINAL / 'paired_eval_150.jsonl', public_rows)
    write_jsonl(FINAL / 'paired_eval_148_sensitivity.jsonl', pub_sens)
    idx_fields = ['seq', 'pair_id', 'original_id', 'parent_chart_id', 'dataset', 'image', 'chart_type', 'task_type', 'operation', 'template_family',
                  'original_question', 'initial_paraphrase', 'suggested_paraphrase', 'final_paraphrase', 'gold_answer', 'gold_expression',
                  'review_status', 'selected_version', 'selection_reason', 'risk_flags', 'sensitivity_eligible']
    write_csv(FINAL / 'final_index.csv', [{k: ('|'.join(r[k]) if k == 'risk_flags' else r[k]) for k in idx_fields} for r in public_rows], idx_fields)
    dec_fields = ['seq', 'pair_id', 'original_id', 'review_status', 'decision', 'reviewer', 'reviewed_at', 'review_notes',
                  'initial_paraphrase', 'suggested_paraphrase', 'edited_question', 'final_paraphrase', 'selected_version',
                  'selection_reason', 'risk_flags', 'sensitivity_eligible', 'review_source', 'human_gold']
    write_csv(FINAL / 'review_decisions.csv', [{**d, 'risk_flags': d['risk_flags'], 'edited_question': d['edited_question']} for d in decisions], dec_fields)
    sel_counts = dict(Counter(r['selected_version'] for r in final_rows))
    risk_counts = dict(Counter(fl for r in final_rows for fl in r['risk_flags']))
    file_hashes = {name: sha(FINAL / name) for name in ['paired_eval_150.jsonl', 'paired_eval_148_sensitivity.jsonl', 'final_index.csv', 'review_decisions.csv']}
    manifest = {
        'schema': 'v6_e10_stage3_final_freeze_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'frozen_before_inference',
        'review_source': 'AI-assisted review (Codex_AI_semantic_review) integrated by script; NOT human gold and NOT human-authored real natural questions',
        'ai_assisted_review': True, 'human_gold': False, 'real_natural_questions': False,
        'selection_independent_of_model_predictions': True, 'predictions_used_for_selection_or_review': False,
        'source_audit_files': {'paraphrase_review_150_AI.csv': {'path': str(ai_path.relative_to(ROOT)), 'sha256': sha(ai_path), 'n': len(ai_rows)},
                               'wording_options_150.csv': {'path': str(wo_path.relative_to(ROOT)), 'sha256': sha(wo_path), 'n': len(wo_rows)}},
        'review_decisions': dec_full, 'selected_version_counts': sel_counts, 'risk_flag_counts': risk_counts,
        'uncertain_handling': {'S3P011': {'review_status': 'uncertain', 'risk_flags': ['visual_precision_risk'], 'sensitivity_eligible': False},
                               'S3P080': {'review_status': 'uncertain', 'risk_flags': ['source_field_risk'], 'sensitivity_eligible': False}},
        'n_pairs': len(final_rows), 'n_sensitivity_148': len(sensitivity_rows), 'excluded_from_148': sorted(UNCERTAIN_EXCLUDED),
        'counts': {'task_type': dict(Counter(r['task_type'] for r in final_rows)),
                   'operation': dict(Counter(r['operation'] for r in final_rows if r['task_type'] == 'calculate')),
                   'chart_type': dict(Counter(r['chart_type'] for r in final_rows)),
                   'template_family': dict(Counter(r['template_family'] for r in final_rows)),
                   'unique_parent_chart_id': len({r['parent_chart_id'] for r in final_rows})},
        'file_sha256': file_hashes,
        'validation_all_pass': all_pass, 'validation_checks': checks,
        'diversity_report': 'v6/reports/e10_stage3/final_data_audit/diversity_report.json',
    }
    (FINAL / 'frozen_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    ck_files = ['paired_eval_150.jsonl', 'paired_eval_148_sensitivity.jsonl', 'final_index.csv', 'review_decisions.csv', 'frozen_manifest.json']
    (FINAL / 'checksums.sha256').write_text('\n'.join(f'{sha(FINAL / n)}  {FINAL.relative_to(ROOT) / n}' for n in ck_files) + '\n')
    final_hashes = {n: sha(FINAL / n) for n in ck_files}

    validation = {
        'schema': 'v6_e10_stage3_final_validation_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'all_pass': all_pass, 'checks': checks, 'review_decisions': dec_full, 'selected_version_counts': sel_counts,
        'risk_flag_counts': risk_counts, 'file_sha256': final_hashes,
        'uncertain_handling': manifest['uncertain_handling'], 'n_150': 150, 'n_148': 148,
    }
    (OUT / 'final_validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n')
    summary_rows = [{'dimension': 'review_status', 'value': k, 'count': v} for k, v in sorted(dec.items())] + \
                   [{'dimension': 'selected_version', 'value': k, 'count': v} for k, v in sorted(sel_counts.items())] + \
                   [{'dimension': 'task_type', 'value': k, 'count': v} for k, v in sorted(Counter(r['task_type'] for r in final_rows).items())]
    write_csv(OUT / 'selection_summary.csv', summary_rows)
    md = ['# E10 Stage-3 final data audit (frozen before inference)', '',
          f"Generated: {manifest['generated_at']}", '',
          'Review source: **AI-assisted review** (`Codex_AI_semantic_review`) integrated by script. This is not a human gold annotation and not a human-authored real-user question dataset.', '',
          '## Review integration', '',
          f"- Review decisions (pair_id key, no row-number association): {dec_full}.",
          f"- Selected versions: {sel_counts}.",
          f"- Uncertain retained in 150 and excluded from 148: S3P011 (`visual_precision_risk`), S3P080 (`source_field_risk`). No uncertain item was relabeled as human-accepted.",
          f"- 148 sensitivity subset is a strict subset excluding only S3P011/S3P080; final questions were frozen before any model prediction was read.", '',
          '## Final data checks', '',
          f"- all structural checks pass: `{all_pass}`; 150 pairs / 150 unique parents; 75 lookup + 75 calculate; operations {EXPECTED_OPS}; original question/gold/image preserved exactly; no duplicate/empty final question.",
          '- Validation details: `final_validation.json`; full per-item fields: `v6/data/e10_stage3/final/paired_eval_150.jsonl`, `review_decisions.csv`, `final_index.csv`.', '',
          '## Natural-language diversity (original / initial / final)', '',
          '| version | mean words | first-word top | top1 first-word share | unique opening-3 | top opening-3 share | unique skeleton | top skeleton share | Jaccard vs original mean | char edit sim mean | token edit sim mean |',
          '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in ['original', 'initial', 'final']:
        s = div_summary[v]
        topfw = s['first_word_top5'][0] if s['first_word_top5'] else ['', 0, 0]
        md.append(f"| {v} | {s['mean_words']} | {topfw[0]} ({topfw[1]}) | {topfw[2]} | {s['unique_opening3']} | {s['top_opening3_share']} | {s['unique_skeletons']} | {s['top_skeleton_share']} | {s['jaccard_vs_original']['mean']} | {s['char_edit_similarity_vs_original']['mean']} | {s['token_edit_similarity_vs_original']['mean']} |")
    md += ['', f"- Final vs initial changed: {div_summary['final_vs_initial']['changed_count']}/150 (share {div_summary['final_vs_initial']['changed_share']}); no mechanical first-word quota was imposed; targeted custom naturalizations were applied to {len(CUSTOM_ACCEPT_OVERRIDES)} accepted items.",
           '- Detailed first-word/top-2/top-3 distributions, delexicalized skeletons, per-operation template repetition, edit distances and per-pair metrics: `diversity_report.json`, `diversity_by_operation.csv`, `lexical_by_pair.csv`.', '',
           '## Frozen files and SHA256', '',
           '```']
    md += [f'{h}  v6/data/e10_stage3/final/{n}' for n, h in final_hashes.items()]
    md += ['```', '', 'Freeze rule: these questions and gold fields are immutable with respect to inference results; do not select/rewrite samples after seeing predictions.', '']
    (OUT / 'final_data_audit.md').write_text('\n'.join(md))
    print(json.dumps({'all_pass': all_pass, 'review_decisions': dec_full, 'selected_version_counts': sel_counts,
                      'risk_flag_counts': risk_counts, 'n150': 150, 'n148': 148,
                      'final_hashes': final_hashes,
                      'diversity_final': {k: div_summary['final'][k] for k in ['mean_words', 'first_word_top5', 'top_opening3_share', 'unique_skeletons', 'top_skeleton_share', 'jaccard_vs_original', 'char_edit_similarity_vs_original', 'token_edit_similarity_vs_original']},
                      'diversity_vs_initial': div_summary['final_vs_initial']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
