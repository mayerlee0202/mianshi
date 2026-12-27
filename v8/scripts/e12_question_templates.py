#!/usr/bin/env python3
"""Deterministic four-style E12 question generation with exact series-keyword pairing."""
import re, sys
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT / 'v7/scripts'))
from e11_rewrite_lib import (
    LOOKUP_PATTERNS, ARITH_PATTERNS, SERIES_CLAUSES,
    YEAR_CATEGORY_CLAUSES, OTHER_CATEGORY_CLAUSES,
    stable_hash, article_np, year_like, numeric_tokens, norm_space,
)

CATEGORY_ARITH_PATTERNS = {
    'difference': [
        'How far apart are the {o1} and {o2} series values {ctx}?',
        'By how much do the {o1} and {o2} series values differ {ctx}?',
        'What is the gap between the {o1} and {o2} series values {ctx}?',
        'What size difference is there between the {o1} and {o2} series values {ctx}?',
    ],
    'sum': [
        'How much do the {o1} and {o2} series values add up to {ctx}?',
        'What combined total do the {o1} and {o2} series values give {ctx}?',
        'What total results from adding the {o1} and {o2} series values {ctx}?',
    ],
    'average': [
        'What is the mean of the {o1} and {o2} series values {ctx}?',
        'What value do you get by averaging the {o1} and {o2} series values {ctx}?',
        'Taking the {o1} and {o2} series values together, what is their average {ctx}?',
    ],
    'ratio': [
        'What is the ratio of the {o1} to {o2} series values {ctx}?',
        'How many times does the {o2} series value fit into the {o1} value {ctx}?',
        'What multiple of the {o2} series value is the {o1} {ctx}?',
        'What is the quotient of the {o1} series value divided by {o2} {ctx}?',
    ],
}


def operand_text(x):
    s = str(x)
    if re.search(r'\band\b', s, flags=re.I):
        return '"' + s + '"'
    return s


def series_clause(ctx):
    return f'{article_np(ctx)} series'


def category_clauses(ctx):
    if year_like(ctx):
        return [c.format(ctx=ctx) for c in YEAR_CATEGORY_CLAUSES]
    return [c.format(ctx=ctx) for c in OTHER_CATEGORY_CLAUSES]


def synthetic_kw(slots):
    if slots['task_type'] == 'lookup':
        return f"What is the value for {slots['category']} in {series_clause(slots['series'])}?"
    op = slots['operation']
    o1, o2 = (operand_text(x) for x in slots['operands'])
    ctx = slots['context']
    if slots['context_style'] == 'series':
        cl = f'in {series_clause(ctx)}'
        if op == 'difference':
            return f'What is the absolute difference between {o1} and {o2} {cl}?'
        if op == 'sum':
            return f'What is the sum of {o1} and {o2} {cl}?'
        if op == 'average':
            return f'What is the average of {o1} and {o2} {cl}?'
        if op == 'ratio':
            return f'What is the ratio of {o1} to {o2} {cl}?'
    cl = f'in {ctx}'
    if op == 'difference':
        return f'What is the absolute difference between the {o1} and {o2} series values {cl}?'
    if op == 'sum':
        return f'What is the sum of the {o1} and {o2} series values {cl}?'
    if op == 'average':
        return f'What is the average of the {o1} and {o2} series values {cl}?'
    if op == 'ratio':
        return f'What is the ratio of the {o1} to {o2} series values {cl}?'
    raise ValueError(op)


def natural_kw_candidates(slots):
    out = []
    if slots['task_type'] == 'lookup':
        C = str(slots['category'])
        S = article_np(slots['series'])
        for i, pat in enumerate(LOOKUP_PATTERNS):
            out.append((f'nat_lookup_{i:02d}', pat.format(C=C, S=S)))
        return out
    op = slots['operation']
    o1, o2 = (operand_text(x) for x in slots['operands'])
    ctx = slots['context']
    if slots['context_style'] == 'series':
        np = article_np(ctx)
        clauses = [c.format(NP=np) for c in SERIES_CLAUSES]
        for pi, pat in enumerate(ARITH_PATTERNS[op]):
            for ci, cl in enumerate(clauses):
                out.append((f'nat_{op}_p{pi:02d}_c{ci:02d}', pat.format(o1=o1, o2=o2, ctx=cl)))
        return out
    clauses = category_clauses(ctx)
    for pi, pat in enumerate(CATEGORY_ARITH_PATTERNS[op]):
        for ci, cl in enumerate(clauses):
            out.append((f'nat_{op}_cat_p{pi:02d}_c{ci:02d}', pat.format(o1=o1, o2=o2, ctx=cl)))
    return out


def delete_series(kwq):
    return kwq.replace(' series', '', 1)


def build_four(slots, sample_id):
    synth = synthetic_kw(slots)
    synth_nokw = delete_series(synth)
    candidates = natural_kw_candidates(slots)
    start = stable_hash(sample_id, 'e12-natural') % len(candidates)
    nat = None
    for k in range(len(candidates)):
        tid, q = candidates[(start + k) % len(candidates)]
        if q == synth:
            continue
        nq = delete_series(q)
        if re.search(r'\bseries\b', q, flags=re.I) and not re.search(r'\bseries\b', nq, flags=re.I):
            nat = (tid, q, nq)
            break
    if nat is None:
        raise ValueError(f'no natural candidate for {sample_id}')
    items = [
        ('synth_kw', 'synthetic', True, synth, 'synth_canonical'),
        ('synth_nokw', 'synthetic', False, synth_nokw, 'synth_canonical_minus_series'),
        ('natural_kw', 'natural', True, nat[1], nat[0]),
        ('natural_nokw', 'natural', False, nat[2], nat[0] + '_minus_series'),
    ]
    for key, style, kp, q, tid in items:
        cnt = len(re.findall(r'\bseries\b', q, flags=re.I))
        ccol = len(re.findall(r'\bcolumn\b', q, flags=re.I))
        if ccol:
            raise ValueError(f'column keyword in {sample_id} {key}: {q}')
        if kp and cnt != 1:
            raise ValueError(f'keyword count {cnt} in {sample_id} {key}: {q}')
        if not kp and cnt != 0:
            raise ValueError(f'no-keyword count {cnt} in {sample_id} {key}: {q}')
    if delete_series(synth) != synth_nokw or delete_series(nat[1]) != nat[2]:
        raise ValueError('deletion mismatch')
    return items
