#!/usr/bin/env python3
"""Deterministic, multi-pattern semantic naturalization of E11 synthetic questions.

Only question wording changes. Evidence/category/series identifiers, operands, operation,
direction (for ratio), numbers and target are preserved; no answer/supervision is generated.
"""
import hashlib, json, math, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'scripts'))
from chart_eval import get_tag, parse_evidence, norm_unit

NUM_RE = re.compile(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?')
UNIT_PAT = re.compile(r'\b(?:thousand|million|billion|percent|percentage|dollars?|euros?|pounds?|gbp|usd|pp|percentage points?|kilogram|tonnes?|tons?|terawatt|metric tons?|people|years?)\b', re.I)
DIRECTIONAL_RE = re.compile(r'\b(more|less|higher|lower|larger|smaller|greater|exceed|exceeds|above|below|increase|decrease|than)\b', re.I)

LOOKUP_PATTERNS = [
    'For {C}, what value is listed in {S} series?',
    'What figure appears for {C} in {S} series?',
    'In {S} series, what value corresponds to {C}?',
    'Looking at {S} series, what is the value for {C}?',
    'What value does the chart report for {C} under {S} series?',
    'For {C}, what figure does the chart show for {S} series?',
    'Reading {S} series, what value do you find for {C}?',
    'What is the value for {C} when reading {S} series?',
    'Under {S} series, what value is assigned to {C}?',
    'What value is associated with {C} in {S} series?',
    'Could you give the value for {C} in {S} series?',
    'What figure is given for {C} in {S} series?',
    'From {S} series, what value is reported for {C}?',
    'When looking at {S} series, what value is shown for {C}?',
    'What does {S} series show for {C}?',
    'What value is recorded for {C} in {S} series?',
    'What value can be read for {C} from {S} series?',
    'In the chart, what value is shown for {C} under {S} series?',
    'What value corresponds to {C} in {S} series?',
    'For {C}, report the value shown in {S} series.',
    'Tell me the value for {C} in {S} series.',
    'What value belongs to {C} in {S} series?',
    'Using {S} series, what is the value for {C}?',
    'What does {C} show in {S} series?',
    'For {S} series, what value goes with {C}?',
]
ARITH_PATTERNS = {
    'sum': [
        'What is the combined total of {o1} and {o2} {ctx}?',
        'How much do {o1} and {o2} add up to {ctx}?',
        'If you add {o1} and {o2}, what total do you get {ctx}?',
        'What total results from adding {o1} and {o2} {ctx}?',
        'What do {o1} and {o2} sum to {ctx}?',
        'Compute the sum of {o1} and {o2} {ctx}.',
        'Taking {o1} and {o2} together, what is the total {ctx}?',
        'What combined value do {o1} and {o2} give {ctx}?',
    ],
    'difference': [
        'What is the absolute difference between {o1} and {o2} {ctx}?',
        'By how much do {o1} and {o2} differ {ctx}?',
        'How far apart are the values for {o1} and {o2} {ctx}?',
        'What is the gap between {o1} and {o2} {ctx}?',
        'What is the difference between the values for {o1} and {o2} {ctx}?',
        'Find the absolute difference between {o1} and {o2} {ctx}.',
        'What is the size of the difference between {o1} and {o2} {ctx}?',
        'What is the difference in value between {o1} and {o2} {ctx}?',
    ],
    'average': [
        'What is the average of {o1} and {o2} {ctx}?',
        'What is the mean of the values for {o1} and {o2} {ctx}?',
        'On average, what value do {o1} and {o2} have {ctx}?',
        'Taking the values for {o1} and {o2}, what is their average {ctx}?',
        'What value do you get by averaging {o1} and {o2} {ctx}?',
        'For {o1} and {o2}, what is the average value {ctx}?',
        'Calculate the average of {o1} and {o2} {ctx}.',
        'What mean value do {o1} and {o2} have {ctx}?',
    ],
    'ratio': [
        'What is the ratio of {o1} to {o2} {ctx}?',
        'How many times is {o1} compared with {o2} {ctx}?',
        'What is the quotient of {o1} divided by {o2} {ctx}?',
        'How many times as large is {o1} as {o2} {ctx}?',
        'What multiple of {o2} is {o1} {ctx}?',
        'What value do you get by dividing {o1} by {o2} {ctx}?',
        'What is {o1} divided by {o2} {ctx}?',
        'Express {o1} as a multiple of {o2} {ctx}.',
        'If you divide {o1} by {o2}, what is the result {ctx}?',
        'How many times does {o2} fit into {o1} {ctx}?',
    ],
}
SERIES_CLAUSES = [
    'in {NP} series',
    'for {NP} series',
    'from {NP} series',
    'using {NP} series',
    'according to {NP} series',
    'as shown in {NP} series',
]
YEAR_CATEGORY_CLAUSES = [
    'in {ctx}',
    'for {ctx}',
    'during {ctx}',
    'for the {ctx} period',
    'in the {ctx} data',
    'from the {ctx} data',
]
OTHER_CATEGORY_CLAUSES = [
    'in {ctx}',
    'for {ctx}',
    'within {ctx}',
    'for the {ctx} group',
    'under {ctx}',
    'when looking at {ctx}',
]


def stable_hash(*parts):
    s = '|'.join(str(x) for x in parts)
    return int(hashlib.sha256(s.encode('utf-8')).hexdigest()[:16], 16)


def norm_space(s):
    return re.sub(r'\s+', ' ', str(s or '').strip())


def words(s):
    return re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", str(s or ''))


def article_np(s):
    s = str(s).strip()
    return s if re.match(r'^(?:the|a|an)\b', s, flags=re.I) else 'the ' + s


def year_like(s):
    s = str(s).strip()
    return bool(re.match(r'^(?:(?:19|20)\d{2}(?:[/\-]\d{2,4})?|Q[1-4]\s*(?:19|20)\d{2}|[A-Z][a-z]{2,8}\s+\d{2,4}|\d{4}/\d{2,4})$', s, flags=re.I) or re.search(r'(?:19|20)\d{2}', s))


def occurrence_pos(text, needle):
    if not needle:
        return -1
    pat = r'(?<![A-Za-z0-9])' + re.escape(needle) + r'(?![A-Za-z0-9])'
    m = re.search(pat, text, flags=re.I)
    if m:
        return m.start()
    return text.find(needle)


def extract_slots(index_row, target):
    q = index_row['question']
    ev_text = get_tag(target, 'evidence')
    ev = parse_evidence(ev_text, allow_empty=False) if ev_text is not None else []
    task = index_row['task_type']
    if task == 'lookup':
        if len(ev) != 1:
            raise ValueError(f'lookup evidence count {len(ev)}')
        e = ev[0]
        C = e['category']; S = e['series']
        if C not in q or S not in q:
            raise ValueError(f'lookup slot missing in question: {index_row["sample_id"]} {C!r} {S!r} {q!r}')
        return {'task_type': 'lookup', 'category': C, 'series': S, 'operands': [C], 'context': S,
                'context_style': 'series', 'evidence': ev, 'original_question': q}
    if task == 'calculate':
        if len(ev) != 2:
            raise ValueError(f'calculate evidence count {len(ev)}')
        e0, e1 = ev
        if e0['category'] != e1['category'] and e0['series'] == e1['series']:
            operands_raw = [e0['category'], e1['category']]; ctx = e0['series']; style = 'series'
        elif e0['series'] != e1['series'] and e0['category'] == e1['category']:
            operands_raw = [e0['series'], e1['series']]; ctx = e0['category']; style = 'category'
        else:
            raise ValueError(f'ambiguous evidence structure {index_row["sample_id"]}: {e0} / {e1}')
        # preserve the order in which operands appear in the original question
        pos = [(occurrence_pos(q, x), x) for x in operands_raw]
        if any(p < 0 for p, _ in pos):
            raise ValueError(f'operand missing from original question {index_row["sample_id"]}: {pos} {q}')
        pos.sort(key=lambda t: (t[0], len(t[1])))
        operands = [x for _, x in pos]
        if operands[0] == operands[1]:
            raise ValueError(f'identical operands {index_row["sample_id"]}')
        if ctx not in q:
            raise ValueError(f'context missing from original question {index_row["sample_id"]}: {ctx}')
        return {'task_type': 'calculate', 'operation': index_row['operation'], 'operands': operands,
                'context': ctx, 'context_style': style, 'evidence': ev, 'original_question': q}
    raise ValueError(task)


def context_clauses(context, style):
    if style == 'series':
        np = article_np(context)
        return [c.format(NP=np) for c in SERIES_CLAUSES]
    return [c.format(ctx=context) for c in (YEAR_CATEGORY_CLAUSES if year_like(context) else OTHER_CATEGORY_CLAUSES)]


def build_pool(slots):
    if slots['task_type'] == 'lookup':
        C = slots['category']; S = article_np(slots['series'])
        return [{'template_id': f'lookup_v{i:02d}', 'pattern': p, 'question': p.format(C=C, S=S)} for i, p in enumerate(LOOKUP_PATTERNS)]
    op = slots['operation']; o1, o2 = slots['operands']
    if any(re.search(r'\band\b', str(x), flags=re.I) for x in (o1, o2)):
        o1 = '"' + o1 + '"'; o2 = '"' + o2 + '"'
    clauses = context_clauses(slots['context'], slots['context_style'])
    pool = []
    for pi, pat in enumerate(ARITH_PATTERNS[op]):
        for ci, clause in enumerate(clauses):
            tid = f'{op}_p{pi:02d}_c{ci:02d}'
            q = pat.format(o1=o1, o2=o2, ctx=clause)
            pool.append({'template_id': tid, 'pattern_id': f'{op}_p{pi:02d}', 'clause_id': f'{op}_c{ci:02d}', 'question': q})
    return pool


def token_jaccard(a, b):
    ta = set(w.lower() for w in words(a)); tb = set(w.lower() for w in words(b))
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 1.0


def levenshtein(a, b):
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalized_edit_similarity(a, b, unit='char'):
    a = norm_space(a).lower() if unit == 'char' else words(norm_space(a).lower())
    b = norm_space(b).lower() if unit == 'char' else words(norm_space(b).lower())
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - levenshtein(a, b) / m


def numeric_tokens(s):
    return NUM_RE.findall(str(s or ''))


def unit_tokens(s):
    return set(m.group(0).lower() for m in UNIT_PAT.finditer(str(s or '')))


def validate_rewrite(slots, rewrite, question_policy='strict'):
    orig = slots['original_question']
    flags = []
    r = norm_space(rewrite)
    if not r:
        flags.append('empty')
    if re.sub(r'\s+', ' ', r).lower() == re.sub(r'\s+', ' ', orig).lower():
        flags.append('identical_to_original')
    # all evidence entities must appear in the rewrite (category and series)
    for e in slots['evidence']:
        for k in ('category', 'series'):
            v = str(e.get(k, '') or '')
            if v and v not in r:
                flags.append(f'missing_{k}:{v}')
    # number multiset preserved (no new/removed numbers)
    on = Counter(numeric_tokens(orig)); rn = Counter(numeric_tokens(r))
    if on != rn:
        flags.append('number_multiset_changed')
    # unit words preserved (no new/removed unit cues)
    ou = unit_tokens(orig); ru = unit_tokens(r)
    if ou != ru:
        flags.append(f'unit_cue_changed:{sorted(ou)}->{sorted(ru)}')
    # answer leakage
    ans = str(slots.get('gold_answer', '') or '').strip()
    if ans and re.search(r'\d', ans):
        if ans in r and ans not in orig and not any(ans in str(e.get(k, '')) for e in slots['evidence'] for k in ('category', 'series', 'unit')):
            flags.append('answer_leakage')
    # operation-specific cues / direction
    if slots['task_type'] == 'calculate':
        op = slots['operation']
        if op == 'difference':
            # absolute difference wording only; no directional more/less/than introduced
            extra = [m.group(0) for m in DIRECTIONAL_RE.finditer(r) if m.group(0).lower() not in orig.lower()]
            if extra:
                flags.append('directional_cue_introduced:' + '|'.join(sorted(set(extra))))
            if not re.search(r'\b(difference|differ|gap|far apart)\b', r, flags=re.I):
                flags.append('missing_difference_cue')
        elif op == 'average':
            if re.search(r'\b(midpoint|halfway|weighted)\b', r, flags=re.I):
                flags.append('average_midpoint_or_weighted_cue')
            if not re.search(r'\b(average|mean|averaging)\b', r, flags=re.I):
                flags.append('missing_average_cue')
        elif op == 'sum':
            if not re.search(r'\b(sum|total|add|adding|combined|together)\b', r, flags=re.I):
                flags.append('missing_sum_cue')
        elif op == 'ratio':
            if re.search(r'\b(percent|percentage|growth|increase|decrease)\b', r, flags=re.I) and not re.search(r'\b(percent|percentage|growth|increase|decrease)\b', orig, flags=re.I):
                flags.append('ratio_extra_percent_growth_cue')
            if not re.search(r'\b(ratio|quotient|times|multiple|dividing|divided|fit into)\b', r, flags=re.I):
                flags.append('missing_ratio_cue')
            # operand order (numerator first) must be preserved
            p1 = occurrence_pos(r, slots['operands'][0]); p2 = occurrence_pos(r, slots['operands'][1])
            if p1 < 0 or p2 < 0 or p1 >= p2:
                flags.append('ratio_operand_order_changed')
    # length/Jaccard risk flags (diagnostic, not hard failure)
    j = token_jaccard(orig, r)
    wd = len(words(r)) - len(words(orig))
    return {'flags': sorted(set(flags)), 'token_jaccard': round(j, 4),
            'word_length_delta': wd, 'orig_words': len(words(orig)), 'rewrite_words': len(words(r)),
            'char_edit_similarity': round(normalized_edit_similarity(orig, r, 'char'), 4),
            'token_edit_similarity': round(normalized_edit_similarity(orig, r, 'token'), 4)}


def generate_for_sample(index_row, target, gold_answer, seed=42, used_questions=None, start_offset=0):
    slots = extract_slots(index_row, target)
    slots['gold_answer'] = gold_answer
    pool = build_pool(slots)
    sid = index_row['sample_id']
    base = stable_hash(seed, sid, slots['task_type'], slots.get('operation', '')) % len(pool)
    last = None
    for k in range(len(pool)):
        idx = (base + start_offset + k) % len(pool)
        cand = pool[idx]['question']
        val = validate_rewrite(slots, cand)
        if val['flags']:
            last = (cand, val, pool[idx]); continue
        if used_questions is not None and norm_space(cand).lower() in used_questions:
            last = (cand, val, pool[idx]); continue
        return {'sample_id': sid, 'template_id': pool[idx]['template_id'], 'rewrite_question': cand,
                'slots': slots, 'validation': val, 'attempts': k + 1}
    raise ValueError(f'no valid rewrite for {sid}: {last}')
