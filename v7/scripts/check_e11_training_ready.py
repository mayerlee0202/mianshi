#!/usr/bin/env python3
"""Phase D static preflight + data-loading test + loss unit tests + dry-run (NO training/GPU optimization)."""
import csv, hashlib, json, os, re, shutil, subprocess, sys, types
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi'); V7 = ROOT / 'v7'; OUT = V7 / 'reports/e11_preflight'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import train_e11


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def load_jsonl(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def parse_argv(argv):
    return {argv[i]: argv[i + 1] for i in range(0, len(argv), 2)}


def norm_cmp(key, val):
    if key == 'target_modules':
        return ([val] if isinstance(val, str) else list(val))
    if key == 'dataset':
        return [val] if isinstance(val, str) else list(val)
    if key in ('report_to',) and isinstance(val, list) and len(val) == 1:
        return val[0]
    if isinstance(val, bool):
        return bool(val)
    if isinstance(val, str) and val.lower() in ('true', 'false'):
        return val.lower() == 'true'
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    try:
        if isinstance(val, str) and re.fullmatch(r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?', val, flags=re.I):
            return float(val)
    except Exception:
        pass
    return val


def val_equal(a, b, key=''):
    a = norm_cmp(key, a); b = norm_cmp(key, b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-12
    return a == b


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    def add(name, ok, detail=None):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})

    # 1. environment
    env_info = {'python': sys.version, 'python_executable': sys.executable, 'platform': sys.platform, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    for mod in ['torch', 'transformers', 'peft', 'accelerate', 'swift', 'qwen_vl_utils']:
        try:
            m = __import__(mod); env_info[mod] = getattr(m, '__version__', 'unknown')
        except Exception as e:
            env_info[mod] = f'ERROR:{type(e).__name__}:{e}'
    add('environment_imports', all(not str(v).startswith('ERROR:') for k, v in env_info.items() if k in ['torch', 'transformers', 'peft', 'accelerate', 'swift']), env_info)
    (OUT / 'environment.json').write_text(json.dumps(env_info, ensure_ascii=False, indent=2) + '\n')

    # 2. paths / disk / output
    model_dir = ROOT / 'qwen/Qwen3-VL-2B-Instruct'
    model_files_ok = all((model_dir / x).exists() for x in ['config.json', 'model.safetensors', 'tokenizer.json', 'chat_template.json'])
    add('model_path_and_files', model_dir.is_dir() and model_files_ok, {'path': str(model_dir), 'files_ok': model_files_ok})
    disk = shutil.disk_usage(ROOT)
    out_dir = V7 / 'runs/full_e11_a_s42'
    parent = out_dir.parent
    env_info['disk_free_gb'] = round(disk.free / 1024 ** 3, 2); env_info['disk_total_gb'] = round(disk.total / 1024 ** 3, 2)
    (OUT / 'environment.json').write_text(json.dumps(env_info, ensure_ascii=False, indent=2) + '\n')
    add('disk_space_sufficient', disk.free > 50 * 1024 ** 3, {'free_gb': round(disk.free / 1024 ** 3, 2), 'total_gb': round(disk.total / 1024 ** 3, 2)})
    add('checkpoint_output_dir_fresh', not out_dir.exists() or (out_dir.is_dir() and not any(out_dir.iterdir())), {'output_dir': str(out_dir), 'exists': out_dir.exists(), 'parent_writable': os.access(V7, os.W_OK)})

    # 3. data hashes / counts / images / targets
    e11_path = V7 / 'data/e11/e11_train.jsonl'; e11_idx_path = V7 / 'data/e11/e11_train_index.jsonl'
    dm = json.loads((V7 / 'data/e11/e11_data_manifest.json').read_text())
    data = load_jsonl(e11_path); idx = load_jsonl(e11_idx_path); e10 = load_jsonl(ROOT / 'v6/data/e10_a.jsonl'); e10i = load_jsonl(ROOT / 'v6/manifests/e10_a_index.jsonl')
    add('data_file_hashes_match_manifest', sha(e11_path) == dm['files']['e11_train']['sha256'] and sha(e11_idx_path) == dm['files']['e11_train_index']['sha256'],
        {'e11_train': sha(e11_path), 'e11_index': sha(e11_idx_path)})
    add('row_counts_3448_974_2474', len(data) == len(idx) == 3448 and dm['counts']['rewritten'] == 974 and dm['counts']['retained_original'] == 2474,
        {'rows': len(data), 'rewritten': sum(1 for r in idx if r.get('rewritten'))})
    add('natural_1500_and_targets_unchanged', sum(1 for r in idx if r['task_type'] == 'natural') == 1500 and all(data[i]['messages'][1]['content'] == e10[i]['messages'][1]['content'] for i in range(3448)))
    add('order_ids_unchanged', [r['sample_id'] for r in idx] == [r['sample_id'] for r in e10i])
    missing_images = [r['images'][0] for r in data if not (ROOT / r['images'][0]).exists()]
    missing_data_imgs = [i for i, r in enumerate(data) if len(r['images']) != 1 or len(r['messages']) != 2]
    add('all_3448_images_exist', len(missing_images) == 0 and not missing_data_imgs, {'missing_count': len(missing_images), 'examples': missing_images[:5]})
    add('message_structure_ok_and_target_tags_present', all(data[i]['messages'][0]['role'] == 'user' and data[i]['messages'][1]['role'] == 'assistant' and data[i]['messages'][0]['content'].startswith('<image>\n') and data[i]['messages'][0]['content'].endswith('\nAnswer the question using the chart.') and '<answer>' in data[i]['messages'][1]['content'] and '</answer>' in data[i]['messages'][1]['content'] for i in range(3448)))
    add('supervised_tokens_unchanged', all(all(idx[i].get(k) == e10i[i].get(k) for k in ['input_tokens','supervised_tokens','evidence_tokens','expression_tokens','answer_tokens','plan_tokens'] if k in e10i[i]) for i in range(3448)),
        {'e10a_supervised_total': sum(r.get('supervised_tokens', 0) for r in e10i), 'e11_supervised_total': sum(r.get('supervised_tokens', 0) for r in idx)})
    # data loading test: decode first few images via PIL, load 2 samples with tokenizer chat template
    image_load_ok = True; first_image_info = None
    try:
        from PIL import Image
        for row in data[:5]:
            with Image.open(ROOT / row['images'][0]) as im:
                im.verify()
        with Image.open(ROOT / data[0]['images'][0]) as im:
            first_image_info = {'size': im.size, 'mode': im.mode}
    except Exception as e:
        image_load_ok = False; first_image_info = f'{type(e).__name__}:{e}'
    tok_info = {'loaded': False}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        q = idx[0]['question']; t = data[0]['messages'][1]['content']
        ids = tok.encode(f"<image>\n{q}\nAnswer the question using the chart.", add_special_tokens=False)
        tok_info = {'loaded': True, 'sample_input_ids': len(ids), 'sample_question': q, 'chat_template': bool(getattr(tok, 'chat_template', None))}
    except Exception as e:
        tok_info = {'loaded': False, 'error': f'{type(e).__name__}:{e}'}
    add('data_loading_test_image_and_tokenizer', image_load_ok and tok_info.get('loaded'), {'first_image': first_image_info, 'tokenizer': tok_info})

    # 4. actual E10-A args comparison vs E11 build args
    e10_args = json.loads((ROOT / 'v6/runs/full_e10_a_s42/args.json').read_text())
    argv = train_e11.build_e11_args(types.SimpleNamespace(phase='full', dataset=None, output_dir=str(out_dir), epochs=None, max_steps=None, save_steps=None, seed=42, data_seed=42))
    ad = parse_argv(argv)
    compare_map = {
        '--model': 'model', '--dataset': 'dataset', '--split_dataset_ratio': 'split_dataset_ratio', '--tuner_type': 'tuner_type',
        '--torch_dtype': 'torch_dtype', '--num_train_epochs': 'num_train_epochs', '--per_device_train_batch_size': 'per_device_train_batch_size',
        '--gradient_accumulation_steps': 'gradient_accumulation_steps', '--learning_rate': 'learning_rate', '--optim': 'optim',
        '--lr_scheduler_type': 'lr_scheduler_type', '--warmup_ratio': 'warmup_ratio', '--weight_decay': 'weight_decay',
        '--max_grad_norm': 'max_grad_norm', '--lora_rank': 'lora_rank', '--lora_alpha': 'lora_alpha', '--lora_dropout': 'lora_dropout',
        '--target_modules': 'target_modules', '--freeze_vit': 'freeze_vit', '--freeze_aligner': 'freeze_aligner',
        '--gradient_checkpointing': 'gradient_checkpointing', '--vit_gradient_checkpointing': 'vit_gradient_checkpointing',
        '--max_length': 'max_length', '--packing': 'packing', '--attn_impl': 'attn_impl', '--seed': 'seed', '--data_seed': 'data_seed',
        '--dataset_shuffle': 'dataset_shuffle', '--train_dataloader_shuffle': 'train_dataloader_shuffle', '--dataset_num_proc': 'dataset_num_proc',
        '--dataloader_num_workers': 'dataloader_num_workers', '--logging_steps': 'logging_steps', '--save_strategy': 'save_strategy',
        '--save_steps': 'save_steps', '--save_total_limit': 'save_total_limit', '--report_to': 'report_to', '--loss_type': 'loss_type',
        '--output_dir': 'output_dir', '--add_version': 'add_version',
    }
    diffs = []; compare_rows = []
    for flag, key in compare_map.items():
        if flag not in ad:
            continue
        ev = ad[flag]; e10v = e10_args.get(key)
        same = val_equal(ev, e10v, key)
        allowed = key in ('dataset', 'output_dir')
        compare_rows.append({'key': key, 'e10_a_value': json.dumps(e10v, ensure_ascii=False), 'e11_value': json.dumps(ev, ensure_ascii=False),
                             'same': same, 'allowed_difference': allowed})
        if not same and not allowed:
            diffs.append({'key': key, 'e10_a': e10v, 'e11': ev})
    with open(OUT / 'config_diff.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'e10_a_value', 'e11_value', 'same', 'allowed_difference'], lineterminator='\n'); w.writeheader(); w.writerows(compare_rows)
    add('e11_args_match_e10a_except_dataset_and_output_dir', not diffs, {'unexpected_differences': diffs, 'n_compared': len(compare_rows)})
    add('e11_loss_is_e10a_unmodified', ad.get('--loss_type') == 'v10_e10_a')
    add('e11_no_shuffle_controls', ad.get('--dataset_shuffle') == 'false' and ad.get('--train_dataloader_shuffle') == 'false')
    add('e11_full_epochs_2_no_max_steps_override', ad.get('--num_train_epochs') == '2' and '--max_steps' not in ad)
    add('e11_fresh_lora_not_resume', not any(x in ad for x in ['--resume_from_checkpoint', '--resume_only_model', '--adapter', '--model_type']) and not (out_dir.exists() and any(out_dir.iterdir())))
    # config JSON consistency
    cfg = json.loads((V7 / 'configs/e11_s42.json').read_text())
    hp = cfg['hyperparameters']
    cfg_ok = (hp['epochs'] == 2 and hp['per_device_train_batch_size'] == 2 and hp['gradient_accumulation_steps'] == 8 and
              abs(hp['learning_rate'] - 1e-4) < 1e-15 and hp['lora_rank'] == 16 and hp['lora_alpha'] == 32 and hp['lora_dropout'] == 0.05 and
              hp['max_length'] == 4096 and hp['seed'] == 42 and hp['data_seed'] == 42 and hp['save_steps'] == 54 and
              cfg['loss']['type'] == 'v10_e10_a' and cfg['loss']['weights_modified'] is False)
    add('config_json_matches_e10a_hyperparameters', cfg_ok, None)
    # step arithmetic
    samples = 3448; batch = 2; accum = 8
    micro_per_epoch = samples // batch
    total_micro = micro_per_epoch * 2
    opt_per_epoch = (micro_per_epoch + accum - 1) // accum
    total_steps = opt_per_epoch * 2
    tail_micro = micro_per_epoch - (opt_per_epoch - 1) * accum
    add('step_arithmetic_432', micro_per_epoch == 1724 and total_micro == 3448 and opt_per_epoch == 216 and total_steps == 432 and tail_micro == 4,
        {'microbatches_per_epoch': micro_per_epoch, 'total_microbatches': total_micro, 'optimizer_steps_total': total_steps, 'tail_microbatches_per_epoch': tail_micro})

    # 5. tokenizer/max_length conservative check
    token_stats = json.loads((V7 / 'reports/e11_data_audit/token_statistics.json').read_text())
    max_est = token_stats.get('input_len_estimate', {}).get('estimated_e11_max_input_tokens')
    add('max_length_within_4096_estimate', max_est is not None and max_est <= 4096, token_stats.get('input_len_estimate'))
    add('data_target_consistency_audit_pass', json.loads((V7 / 'reports/e11_data_audit/target_consistency.json').read_text())['all_pass'])
    add('independent_data_check_pass', json.loads((V7 / 'reports/e11_data_audit/independent_data_check.json').read_text())['all_pass'])

    # 6. loss / training unit tests (CPU) and dry-run
    py = sys.executable
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = ''
    loss_cmd = [py, '-m', 'unittest', 'v6.tests.test_e10_training', 'v6.tests.test_loss_compat', '-v']
    r = subprocess.run(loss_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    loss_log = r.stdout + r.stderr
    (OUT / 'loss_unit_test_results.txt').write_text(loss_log, encoding='utf-8')
    add('loss_and_training_unit_tests_pass', r.returncode == 0 and 'OK' in loss_log, {'returncode': r.returncode, 'tail': '\n'.join(loss_log.splitlines()[-6:])})
    v7_test_cmd = [py, '-m', 'unittest', 'discover', '-s', 'v7/tests', '-v']
    r2 = subprocess.run(v7_test_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    v7_log = r2.stdout + r2.stderr
    (OUT / 'v7_unit_test_results.txt').write_text(v7_log, encoding='utf-8')
    add('v7_all_unit_tests_pass', r2.returncode == 0 and 'OK' in v7_log, {'returncode': r2.returncode, 'tail': '\n'.join(v7_log.splitlines()[-6:])})
    dry_cmd = [py, str(V7 / 'scripts/train_e11.py'), '--dry-run', '--output-dir', str(out_dir)]
    r3 = subprocess.run(dry_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    dry_log = r3.stdout + r3.stderr
    (OUT / 'dry_run_stdout.txt').write_text(dry_log, encoding='utf-8')
    dry_ok = False; dry_json = None
    try:
        # stdout includes possible Swift logs; parse last JSON object starting with {"dry_run"
        m = re.search(r'\{\s*"dry_run".*\}\s*$', r3.stdout, flags=re.S)
        if m:
            dry_json = json.loads(m.group(0)); dry_ok = dry_json.get('dry_run') is True and dry_json.get('phase') == 'full'
    except Exception:
        dry_ok = False
    if dry_json:
        (OUT / 'dry_run_args.json').write_text(json.dumps(dry_json, ensure_ascii=False, indent=2) + '\n')
    add('train_e11_dry_run_ok_no_training_dir_created', r3.returncode == 0 and dry_ok and not out_dir.exists(), {'returncode': r3.returncode, 'dry_ok': dry_ok, 'out_dir_exists': out_dir.exists()})

    all_pass = all(c['pass'] for c in checks)
    report = {
        'schema': 'v7_e11_preflight_report_v1', 'generated_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'READY_FOR_TRAINING_PREFLIGHT_REVIEW_NOT_TRAINED' if all_pass else 'PREFLIGHT_FAILED',
        'scope': 'static checks + CPU data-loading test + loss unit tests + dry-run only; NO GPU optimization step, NO smoke/formal training, NO inference',
        'all_pass': all_pass, 'n_checks': len(checks), 'n_failed': sum(not c['pass'] for c in checks),
        'checks': checks, 'failures': [c for c in checks if not c['pass']],
        'environment': env_info,
        'data': {'e11_train_sha256': sha(e11_path), 'e11_train_index_sha256': sha(e11_idx_path), 'n_rows': len(data), 'n_rewritten': sum(1 for r in idx if r.get('rewritten')), 'n_natural': 1500,
                 'all_images_exist': len(missing_images) == 0, 'supervised_tokens_e10a': sum(r.get('supervised_tokens', 0) for r in e10i), 'supervised_tokens_e11': sum(r.get('supervised_tokens', 0) for r in idx)},
        'config_comparison': {'n_compared': len(compare_rows), 'unexpected_differences': diffs, 'allowed_differences': [r for r in compare_rows if not r['same']]},
        'step_arithmetic': {'samples': 3448, 'per_device_batch': 2, 'gradient_accumulation': 8, 'microbatches_per_epoch': 1724, 'microbatches_total': 3448, 'optimizer_steps_per_epoch': 216, 'optimizer_steps_total': 432, 'tail_steps': [216, 432], 'tail_microbatches': 4},
        'token_statistics': token_stats,
        'output_dir': {'path': str(out_dir), 'exists': out_dir.exists(), 'checkpoint_steps': [54, 108, 162, 216, 270, 324, 378, 432]},
        'unit_tests': {'loss_training_returncode': r.returncode, 'v7_returncode': r2.returncode, 'loss_log': 'v7/reports/e11_preflight/loss_unit_test_results.txt', 'v7_log': 'v7/reports/e11_preflight/v7_unit_test_results.txt'},
        'dry_run': {'returncode': r3.returncode, 'ok': dry_ok, 'log': 'v7/reports/e11_preflight/dry_run_stdout.txt', 'args': 'v7/reports/e11_preflight/dry_run_args.json', 'note': 'dry-run only prints args; does not load model or run optimizer'},
        'no_training_started': True, 'no_gpu_optimization_performed': True, 'model_weights_uploaded': False,
    }
    (OUT / 'preflight_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    md = ['# E11 preflight report (Phase D)', '', f"Generated: {report['generated_at']}", '',
          f"Status: **{report['status']}**", '',
          '- Scope: static config/path/environment checks, CPU data loading test, loss unit tests, and dry-run only. **No GPU optimization step, no smoke training, no formal training, no inference.**',
          f"- All checks passed: `{all_pass}` ({len(checks) - sum(not c['pass'] for c in checks)}/{len(checks)}).", '',
          '## E10-A consistency', '',
          f"- E11 build_args compared against real `v6/runs/full_e10_a_s42/args.json` on {len(compare_rows)} keys; unexpected differences: {diffs}.",
          '- Allowed differences only: dataset (E11), output_dir (v7/runs/full_e11_a_s42). Loss type `v10_e10_a` (E9 field loss 0.30/0.20/0.50); no Plan; dataset_shuffle=false; train_dataloader_shuffle=false; fresh LoRA rank16/alpha32/dropout0.05/all-linear; freeze ViT/aligner; BF16/SDPA; max_length4096; seed/data_seed42.',
          f"- Step arithmetic: 3448 samples / batch2 = 1724 microbatches/epoch; 2 epochs = 3448 microbatches; accum8 => 216 optimizer steps/epoch, 432 total; tail 4 microbatches at steps 216 and 432 (E10-A/E9 loss uses current denominator; unchanged).", '',
          '## Data loading / checks', '',
          f"- E11 rows: {len(data)} = 974 rewritten + 2474 original (487+487 rewritten sides, 1500 natural). E11 train SHA256 `{sha(e11_path)}`; index SHA256 `{sha(e11_idx_path)}`.",
          f"- All 3448 images exist: {len(missing_images) == 0}; natural rows unchanged; assistant targets identical; supervised token totals E10-A={report['data']['supervised_tokens_e10a']} / E11={report['data']['supervised_tokens_e11']}.",
          f"- Tokenizer/image loading test: image_ok={image_load_ok}, tokenizer_loaded={tok_info.get('loaded')}; max length estimate {max_est} (<=4096).", '',
          '## Unit tests and dry-run', '',
          f"- Existing E10 training/loss unit tests: returncode {r.returncode}; log `v7/reports/e11_preflight/loss_unit_test_results.txt`.",
          f"- All v7 unit tests: returncode {r2.returncode}; log `v7/reports/e11_preflight/v7_unit_test_results.txt`.",
          f"- `train_e11.py --dry-run`: returncode {r3.returncode}, ok={dry_ok}, output dir created={out_dir.exists()}; log `dry_run_stdout.txt`, args `dry_run_args.json`.", '',
          '## Disk and outputs', '',
          f"- Disk available: {report['environment'].get('disk_gb', '')} GiB; output path `{out_dir}` did not exist and was not created by dry-run.",
          '- Launch remains prohibited until explicit authorization. Checkpoints/logs stay under ignored `v7/runs/` and are not uploaded.', '']
    (OUT / 'preflight_report.md').write_text('\n'.join(md), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'all_pass': all_pass, 'n_checks': len(checks), 'failures': report['failures'], 'dry_run_ok': dry_ok, 'config_diffs': diffs}, ensure_ascii=False, indent=2))
    if not all_pass:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
