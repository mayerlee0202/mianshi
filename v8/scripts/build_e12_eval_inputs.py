#!/usr/bin/env python3
"""Freeze E12 evaluation manifests for canonical direct/structured, keyword controls, and held-out instruction sentinels. No inference."""
import hashlib, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v8/reports/e12_eval'
sys.path.insert(0, str(ROOT))

GOLD = ROOT / 'v7/reports/e11_eval/gold_eval_1050.jsonl'
KW_2X2 = ROOT / 'v7/reports/e11_keyword_experiment/questions_300.jsonl'
KW_MIN = ROOT / 'v7/reports/e11_keyword_minimal/questions_150.jsonl'
INSTR = ROOT / 'v8/data/e12/instructions.json'
DIRECT = 'Return only the final answer.'
STRUCTURED = 'Provide the supporting evidence, expression and answer.'
PROCESS_SETS = {'stage3_original', 'stage3_paraphrase', 'h_full', 'h_lookup'}


def loadl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def sha(s):
    return hashlib.sha256(str(s).encode('utf-8')).hexdigest()


def sha_file(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def base_row(r, mode, instruction, instruction_id, id_prefix=''):
    q = r['question']
    prompt = q + '\n\n' + instruction
    eid = r.get('eval_id') or r.get('id')
    return {
        'id': id_prefix + eid,
        'eval_id': eid,
        'base_id': r.get('base_id'),
        'pair_id': r.get('pair_id'),
        'dataset_group': r.get('dataset_group', r.get('dataset')),
        'parent_chart_id': r.get('parent_chart_id'),
        'chart_id': r.get('parent_chart_id'),
        'image': r['image'],
        'question': q,
        'answer': r.get('gold_answer', r.get('answer')),
        'gold_answer': r.get('gold_answer', r.get('answer')),
        'gold_evidence': r.get('gold_evidence'),
        'gold_expression': r.get('gold_expression'),
        'source': r.get('source', ''),
        'chart_type': r.get('chart_type', ''),
        'task_type': r.get('task_type', ''),
        'operation': r.get('operation', ''),
        'variant': r.get('variant', ''),
        'mode': mode,
        'instruction_id': instruction_id,
        'instruction': instruction,
        'prompt': prompt,
        'prompt_sha256': sha(prompt),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold = loadl(GOLD)
    kw2 = loadl(KW_2X2)
    kwm = loadl(KW_MIN)
    instr = json.loads(INSTR.read_text())
    if len(gold) != 1050 or Counter(g['dataset'] for g in gold) != {'stage3_original': 150, 'stage3_paraphrase': 150, 'h_full': 300, 'h_lookup': 150, 'dev300': 300}:
        raise ValueError(Counter(g['dataset'] for g in gold))
    direct = [base_row(g, 'direct', DIRECT, 'direct_canonical', 'e12eval:') for g in gold]
    for r in direct:
        r['prompt_name'] = 'e12_canonical_direct_1050'
        r['manifest_group'] = r['dataset_group']
    structured = [base_row(g, 'structured', STRUCTURED, 'structured_canonical', 'e12eval:') for g in gold if g['dataset'] in PROCESS_SETS]
    for r in structured:
        r['prompt_name'] = 'e12_canonical_structured_750'
        r['manifest_group'] = r['dataset_group']
    if len(structured) != 750:
        raise ValueError(len(structured))

    kw_rows = []
    seen = set()
    for r in kw2 + kwm:
        if r['id'] in seen:
            raise ValueError(f'duplicate keyword id {r["id"]}')
        seen.add(r['id'])
        row = base_row(r, 'structured', STRUCTURED, 'structured_canonical', 'e12eval:')
        row['prompt_name'] = 'e12_keyword_structured_450'
        row['manifest_group'] = 'keyword_control'
        row['keyword_variant'] = r['variant']
        row['keyword_present'] = r.get('keyword_present')
        row['keyword_style'] = r.get('style')
        row['gold_evidence_text'] = r.get('gold_evidence_text')
        # keep original keyword id as eval_id, not prefixed
        row['id'] = r['id']
        row['eval_id'] = r['id']
        kw_rows.append(row)
    if len(kw_rows) != 450 or Counter(r['keyword_variant'] for r in kw_rows) != {'A': 75, 'B': 75, 'C': 75, 'D': 75, 'A_minus_series': 75, 'D_minus_series': 75}:
        raise ValueError(Counter(r['keyword_variant'] for r in kw_rows))

    held_manifests = []
    held = instr['heldout_unseen']
    s3_para = [g for g in gold if g['dataset'] == 'stage3_paraphrase']
    if len(s3_para) != 150:
        raise ValueError(len(s3_para))
    dev300 = [g for g in gold if g['dataset'] == 'dev300']
    kwmin_rows = [r for r in kwm]
    for mode_key, source_rows in [('structured', s3_para + kwmin_rows), ('direct', dev300 + s3_para)]:
        for item in held[mode_key]:
            iid = item['id']; inst = item['instruction']
            rows = []
            for src in source_rows:
                row = base_row(src, mode_key, inst, iid, 'heldout:')
                row['prompt_name'] = f"heldout_{mode_key}_{iid}"
                row['manifest_group'] = f"{mode_key}_sentinel"
                row['heldout_instruction_id'] = iid
                rows.append(row)
            path = OUT / 'manifests' / 'heldout' / f'{mode_key}_{iid}.jsonl'
            write_jsonl(path, rows)
            held_manifests.append({'path': str(path.relative_to(ROOT)), 'sha256': sha_file(path), 'mode': mode_key, 'instruction_id': iid, 'instruction': inst, 'n': len(rows), 'sentinel_sources': ['stage3_paraphrase', 'keyword_minimal_150'] if mode_key == 'structured' else ['dev300', 'stage3_paraphrase']})

    paths = {
        'canonical_direct_1050': (OUT / 'manifests/canonical_direct_1050.jsonl', direct),
        'canonical_structured_750': (OUT / 'manifests/canonical_structured_750.jsonl', structured),
        'keyword_structured_450': (OUT / 'manifests/keyword_structured_450.jsonl', kw_rows),
    }
    for name, (p, rows) in paths.items():
        write_jsonl(p, rows)
    files = {name: {'path': str(p.relative_to(ROOT)), 'sha256': sha_file(p), 'n': len(rows), 'first_id': rows[0]['id'], 'last_id': rows[-1]['id']} for name, (p, rows) in paths.items()}
    for hm in held_manifests:
        files[Path(hm['path']).stem] = hm
    freeze = {
        'schema': 'e12_eval_manifest_freeze_v1',
        'status': 'EVAL_INPUTS_FROZEN_NO_INFERENCE_YET',
        'instructions_source': 'v8/data/e12/instructions.json',
        'instructions_sha256': sha_file(INSTR),
        'gold_source': 'v7/reports/e11_eval/gold_eval_1050.jsonl',
        'gold_source_sha256': sha_file(GOLD),
        'keyword_sources': [str(KW_2X2.relative_to(ROOT)), str(KW_MIN.relative_to(ROOT))],
        'keyword_source_sha256': [sha_file(KW_2X2), sha_file(KW_MIN)],
        'direct_instruction': DIRECT, 'structured_instruction': STRUCTURED,
        'files': files,
        'heldout_manifests': held_manifests,
        'scope': 'Canonical direct 1050, canonical structured 750 process sets, keyword structured 450 (2x2 300 + minimal150 new variants), held-out instruction sentinel manifests; no inference or training; no final/holdout clean access.',
    }
    (OUT / 'manifest_freeze.json').write_text(json.dumps(freeze, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    checksum_lines = [f"{sha_file(ROOT / v['path'])}  {v['path']}" for v in files.values()]
    checksum_lines.append(f"{sha_file(OUT / 'manifest_freeze.json')}  manifest_freeze.json")
    (OUT / 'checksums.sha256').write_text('\n'.join(sorted(checksum_lines, key=lambda x: x.split('  ', 1)[1])) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'ok', 'files': {k: v['n'] for k, v in files.items()}, 'freeze_sha256': sha_file(OUT / 'manifest_freeze.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
