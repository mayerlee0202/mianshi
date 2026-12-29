#!/usr/bin/env python3
"""Build Phase-2 explicit-schema intervention manifests for the four unseen Structured instructions (no training)."""
import hashlib, json
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
E = ROOT / 'v8/reports/e12_eval'
OUT = E / 'schema_intervention'
SCHEMA_SUFFIX = """Use exactly these XML tags in this order:

<evidence>...</evidence>
<expression>...</expression>
<answer>...</answer>

Always include the answer tag.
For lookup questions, leave the expression empty."""


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def sha_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha_file(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def main():
    freeze = json.loads((E / 'manifest_freeze.json').read_text())
    held = [h for h in freeze['heldout_manifests'] if h['mode'] == 'structured']
    files = {}
    for h in held:
        iid = h['instruction_id']
        src = ROOT / h['path']
        rows = loadl(src)
        out_rows = []
        for r in rows:
            nr = dict(r)
            prompt = r['question'] + '\n\n' + r['instruction'] + '\n\n' + SCHEMA_SUFFIX
            nr['original_instruction_id'] = iid
            nr['original_instruction'] = r['instruction']
            nr['schema_suffix'] = SCHEMA_SUFFIX
            nr['instruction_id'] = f'schema_{iid}'
            nr['prompt'] = prompt
            nr['prompt_sha256'] = sha_text(prompt)
            nr['prompt_name'] = f'schema_{iid}'
            nr['schema_intervention'] = True
            out_rows.append(nr)
        p = OUT / 'manifests' / f'schema_{iid}.jsonl'
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
        files[f'schema_{iid}'] = {'path': str(p.relative_to(ROOT)), 'sha256': sha_file(p), 'n': len(out_rows),
                                  'original_instruction_id': iid, 'original_instruction': h['instruction'],
                                  'schema_suffix': SCHEMA_SUFFIX, 'first_id': out_rows[0]['id'], 'last_id': out_rows[-1]['id']}
    manifest = {'schema': 'e12_schema_intervention_manifests_v1',
                'status': 'SCHEMA_INTERVENTION_MANIFESTS_FROZEN_NO_INFERENCE_YET',
                'source_heldout_manifest_freeze_sha256': sha_file(E / 'manifest_freeze.json'),
                'schema_suffix': SCHEMA_SUFFIX,
                'files': files,
                'scope': '4 unseen Structured instructions x 300 sentinel items (Stage3 Paraphrase 150 + keyword minimal 150); both E12 models; no training; no change to original heldout results.'}
    (OUT / 'manifest_freeze.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    lines = [f"{v['sha256']}  {v['path']}" for v in files.values()] + [f"{sha_file(OUT / 'manifest_freeze.json')}  manifest_freeze.json"]
    (OUT / 'checksums.sha256').write_text('\n'.join(sorted(lines, key=lambda x: x.split('  ', 1)[1])) + '\n', encoding='utf-8')
    print(json.dumps({'files': {k: v['n'] for k, v in files.items()}, 'freeze_sha256': sha_file(OUT / 'manifest_freeze.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
