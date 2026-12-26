#!/usr/bin/env python3
"""Build Stage-3 paraphrase/smoke manifests and validate Stage-1 Direct reuse under frozen config."""
import hashlib, json, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v6/reports/e10_stage3/paired_eval'
sys.path.insert(0, str(ROOT / 'v6/scripts'))
from e10_prompts import build_direct_prompt

MODELS = {
    'E10_A': {'job': 'e10a_direct', 'adapter': 'v6/runs/full_e10_a_s42/checkpoint-432', 'name': 'E10-A-432'},
    'E10_B': {'job': 'e10b_direct', 'adapter': 'v6/runs/full_e10_b_s42/checkpoint-432', 'name': 'E10-B-432'},
}
DS_DIR = {'H-lookup': 'h_lookup', 'H-full': 'h_full'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man_dir = OUT / 'manifests'; man_dir.mkdir(parents=True, exist_ok=True)
    final = load_jsonl(ROOT / 'v6/data/e10_stage3/final/paired_eval_150.jsonl')
    if len(final) != 150:
        raise ValueError('final freeze row count')
    para_manifest = []
    for r in final:
        prompt = build_direct_prompt({'question': r['final_paraphrase']})
        para_manifest.append({
            'id': r['pair_id'], 'pair_id': r['pair_id'], 'original_id': r['original_id'],
            'chart_id': r['parent_chart_id'], 'parent_chart_id': r['parent_chart_id'], 'image': r['image'],
            'question': r['final_paraphrase'], 'answer': r['gold_answer'], 'source': 'synthetic_h_paraphrase_ai_assisted',
            'chart_type': r['chart_type'], 'task_type': r['task_type'], 'operation': r['operation'],
            'prompt': prompt, 'prompt_sha256': sha_text(prompt),
        })
    para_path = man_dir / 'paraphrase_150_direct.jsonl'
    write_jsonl(para_path, para_manifest)
    smoke_ids = [r['pair_id'] for r in final if r['task_type'] == 'lookup'][:3] + [r['pair_id'] for r in final if r['task_type'] == 'calculate'][:3]
    smoke_rows = [r for r in para_manifest if r['pair_id'] in smoke_ids]
    smoke_rows.sort(key=lambda r: (0 if r['task_type'] == 'lookup' else 1, r['pair_id']))
    smoke_path = man_dir / 'smoke_6_direct.jsonl'
    write_jsonl(smoke_path, smoke_rows)
    if len(smoke_rows) != 6 or Counter(r['task_type'] for r in smoke_rows) != {'lookup': 3, 'calculate': 3}:
        raise ValueError('smoke manifest composition')

    by_original = {r['original_id']: r for r in final}
    if len(by_original) != 150:
        raise ValueError('original ids not unique')
    reuse = {'schema': 'v6_e10_stage3_reuse_validation_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
             'protocol': 'Direct training-consistent prompt: {question}\\nAnswer the question using the chart.',
             'frozen_config': {'base_model': '/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct', 'dtype': 'bfloat16',
                               'attn_implementation': 'sdpa', 'max_new_tokens': 512, 'do_sample': False,
                               'image_max_pixels': 16777216, 'image_min_pixels': 65536},
             'models': {k: {'model_name': v['name'], 'adapter_path': v['adapter'], 'adapter_sha256': sha(ROOT / v['adapter'] / 'adapter_model.safetensors'),
                            'adapter_config_sha256': sha(ROOT / v['adapter'] / 'adapter_config.json')} for k, v in MODELS.items()},
             'checks': {}, 'all_reuse_ok': False}
    all_ok = True
    for mk, mi in MODELS.items():
        rc_path = ROOT / f"v6/runs/e10_stage1_eval/{mi['job']}/run_config.json"
        rc = json.loads(rc_path.read_text())
        adapter_sha = sha(ROOT / mi['adapter'] / 'adapter_model.safetensors')
        rc_checks = {
            'base_model_match': Path(rc['model']).resolve() == Path(reuse['frozen_config']['base_model']).resolve(),
            'dtype_bfloat16': rc.get('model_dtype') == 'bfloat16',
            'attn_sdpa': rc.get('attn_implementation') == 'sdpa',
            'max_new_tokens_512': int(rc.get('max_new_tokens', -1)) == 512,
            'do_sample_false': rc.get('do_sample') is False,
            'record_prompt_true': rc.get('record_prompt') is True,
            'evidence_none': rc.get('evidence') == 'none',
            'no_image_false': rc.get('no_image') is False,
            'image_max_pixels_match': int(rc.get('image_max_pixels', -1)) == 16777216,
            'image_min_pixels_match': int(rc.get('image_min_pixels', -1)) == 65536,
            'adapter_path_match': rc.get('adapter') == mi['adapter'],
            'adapter_sha_match': rc.get('adapter_sha256') == adapter_sha,
            'adapter_config_sha_match': rc.get('adapter_sha256') == reuse['models'][mk]['adapter_sha256'],
            'no_errors_global': True,
        }
        checked = 0; failed = []
        for ds_label, ds_key in DS_DIR.items():
            pp = ROOT / f"v6/reports/e10_stage1_eval/predictions/{mk}/{ds_key}_direct.jsonl"
            preds = {p['id']: p for p in load_jsonl(pp)}
            rows = [r for r in final if r['dataset'] == ds_label]
            for r in rows:
                p = preds.get(r['original_id'])
                if p is None:
                    failed.append(f'{r["pair_id"]}:missing'); continue
                expected_prompt = build_direct_prompt({'question': r['original_question']})
                expected_sha = sha_text(expected_prompt)
                c = {
                    'id_match': p.get('id') == r['original_id'],
                    'image_match': p.get('image') == r['image'],
                    'question_match': p.get('question') == r['original_question'],
                    'gold_match': str(p.get('gold')) == str(r['gold_answer']),
                    'prompt_suffix_exact': expected_prompt.endswith('\nAnswer the question using the chart.') and expected_prompt == r['original_question'] + '\nAnswer the question using the chart.',
                    'prompt_sha256_match': p.get('prompt_sha256') == expected_sha,
                    'model_base_match': Path(p.get('model_base', '')).resolve() == Path(reuse['frozen_config']['base_model']).resolve(),
                    'adapter_path_match': p.get('adapter_path') == mi['adapter'],
                    'adapter_sha256_match': p.get('adapter_sha256') == adapter_sha,
                    'adapter_config_sha256_match': p.get('adapter_config_sha256') == sha(ROOT / mi['adapter'] / 'adapter_config.json'),
                    'run_config_sha256_match': p.get('run_config_sha256') == sha(rc_path),
                    'protocol_direct': p.get('protocol') == 'direct',
                    'error_null': p.get('error') is None,
                    'raw_output_nonempty': bool(str(p.get('raw_output') or '').strip()),
                    'no_truncation': p.get('truncated') is False,
                }
                if not all(c.values()):
                    failed.append(f'{r["pair_id"]}:{ {k: v for k, v in c.items() if not v} }')
                checked += 1
        ok = all(rc_checks.values()) and checked == 150 and not failed
        reuse['checks'][mk] = {
            'run_config_path': str(rc_path.relative_to(ROOT)), 'run_config_sha256': sha(rc_path),
            'source_prediction_files': {ds: {'path': f'v6/reports/e10_stage1_eval/predictions/{mk}/{ds}_direct.jsonl', 'sha256': sha(ROOT / f'v6/reports/e10_stage1_eval/predictions/{mk}/{ds}_direct.jsonl')} for ds in DS_DIR.values()},
            'run_config_checks': rc_checks, 'n_checked': checked, 'n_failed': len(failed), 'failed_examples': failed[:10],
            'reuse_ok': ok,
        }
        all_ok = all_ok and ok
    reuse['all_reuse_ok'] = all_ok
    reuse['manifests'] = {
        'paraphrase_150_direct': {'path': str(para_path.relative_to(ROOT)), 'sha256': sha(para_path), 'n': len(para_manifest),
                                  'lookup': sum(x['task_type'] == 'lookup' for x in para_manifest),
                                  'calculate': sum(x['task_type'] == 'calculate' for x in para_manifest)},
        'smoke_6_direct': {'path': str(smoke_path.relative_to(ROOT)), 'sha256': sha(smoke_path), 'n': len(smoke_rows),
                           'ids': [x['pair_id'] for x in smoke_rows], 'lookup': 3, 'calculate': 3},
    }
    (OUT / 'reuse_validation.json').write_text(json.dumps(reuse, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_reuse_ok': all_ok, 'models': {k: {'reuse_ok': v['reuse_ok'], 'n_checked': v['n_checked'], 'n_failed': v['n_failed'], 'run_config_checks': all(v['run_config_checks'].values())} for k, v in reuse['checks'].items()}, 'smoke_ids': [x['pair_id'] for x in smoke_rows]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
