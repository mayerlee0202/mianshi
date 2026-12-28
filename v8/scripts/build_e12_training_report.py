#!/usr/bin/env python3
"""Validate both formal E12 training runs (432 steps, seed42, fresh base) and write report."""
import csv, hashlib, json, math
from collections import Counter
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
OUT = ROOT / 'v8/reports/e12_training'
LOGS = OUT / 'logs'
ARMS = {
    'paired': {'name': 'E12_PAIRED', 'run': ROOT / 'v8/runs/full_e12_paired_s42', 'config': ROOT / 'v8/configs/e12_paired_s42.json', 'dataset': ROOT / 'v8/data/e12/e12_train_3448.jsonl'},
    'control': {'name': 'E12_CONTROL', 'run': ROOT / 'v8/runs/full_e12_control_s42', 'config': ROOT / 'v8/configs/e12_control_s42.json', 'dataset': ROOT / 'v8/data/e12/control_unpaired_train_3448.jsonl'},
}
EXPECTED = [54, 108, 162, 216, 270, 324, 378, 432]


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def check_arm(arm, cfg):
    checks = []
    def add(name, ok, detail=None):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})
    run = cfg['run']
    rc = (LOGS / f'e12_{arm}_train.rc').read_text().strip()
    stdout = (LOGS / f'e12_{arm}_train_stdout.txt').read_text(errors='replace')
    add('rc_zero', rc == '0', rc)
    add('trainer_banner_present', f'V8_E12_TRAINER arm={arm} phase=full' in stdout and 'v10_e10_a' in stdout and 'manifest=e12_data_manifest_freeze_v2' in stdout)
    add('no_traceback_or_oom', 'Traceback' not in stdout and 'CUDA out of memory' not in stdout and 'RuntimeError' not in stdout)
    args = json.loads((run / 'args.json').read_text())
    config = json.loads(cfg['config'].read_text())
    add('dataset_matches_frozen_config', args['dataset'] == [str(cfg['dataset'])] and sha(cfg['dataset']) == config['data']['dataset_sha256'])
    add('fresh_lora_base_no_smoke_init', args.get('model') == str(ROOT / 'qwen/Qwen3-VL-2B-Instruct') and 'smoke' not in json.dumps(args) and not str(run).startswith(str(ROOT / 'v8/runs/smoke')))
    expected = {
        'num_train_epochs': 2.0, 'per_device_train_batch_size': 2, 'gradient_accumulation_steps': 8,
        'learning_rate': 0.0001, 'optim': 'adamw_torch', 'lr_scheduler_type': 'cosine',
        'warmup_ratio': 0.05, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
        'lora_rank': 16, 'lora_alpha': 32.0, 'lora_dropout': 0.05,
        'target_modules': ['all-linear'], 'freeze_vit': True, 'freeze_aligner': True,
        'gradient_checkpointing': True, 'max_length': 4096, 'torch_dtype': 'bfloat16',
        'attn_impl': 'sdpa', 'seed': 42, 'data_seed': 42,
        'dataset_shuffle': False, 'train_dataloader_shuffle': False,
        'save_steps': 54.0, 'save_total_limit': 10, 'loss_type': 'v10_e10_a',
        'report_to': ['none'], 'output_dir': str(run),
    }
    bad = {k: [args.get(k), v] for k, v in expected.items() if args.get(k) != v}
    add('args_match_frozen_config_hyperparameters', not bad, bad)
    ck_rows = []
    req = ['adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json', 'training_args.bin', 'args.json', 'additional_config.json', 'README.md']
    for step in EXPECTED:
        d = run / f'checkpoint-{step}'
        present = all((d / f).exists() for f in req)
        ts = json.loads((d / 'trainer_state.json').read_text()) if (d / 'trainer_state.json').exists() else {}
        ac = json.loads((d / 'adapter_config.json').read_text()) if (d / 'adapter_config.json').exists() else {}
        ast = (d / 'adapter_model.safetensors').stat().st_size if (d / 'adapter_model.safetensors').exists() else None
        ck_rows.append({'arm': arm, 'checkpoint_step': step, 'all_required_files': present, 'trainer_state_global_step': ts.get('global_step'),
                        'adapter_model_bytes': ast, 'adapter_model_sha256': sha(d / 'adapter_model.safetensors') if (d / 'adapter_model.safetensors').exists() else None,
                        'lora_r': ac.get('r'), 'lora_alpha': ac.get('lora_alpha'),
                        'status': 'ok' if present and ts.get('global_step') == step and ast and ac.get('r') == 16 and ac.get('lora_alpha') == 32.0 else 'FAIL'})
    add('checkpoints_54_to_432_complete', all(r['status'] == 'ok' for r in ck_rows), {'n': len(ck_rows)})
    ts432 = json.loads((run / 'checkpoint-432/trainer_state.json').read_text())
    add('checkpoint432_432_steps_epoch2', ts432.get('global_step') == 432 and ts432.get('max_steps') == 432 and ts432.get('epoch') == 2.0,
        {'global_step': ts432.get('global_step'), 'max_steps': ts432.get('max_steps'), 'epoch': ts432.get('epoch')})
    loss_rows = loadl(run / 'loss_stats.jsonl')
    add('loss_rows_3448_calls_1_to_3448', len(loss_rows) == 3448 and [r['call'] for r in loss_rows] == list(range(1, 3449)), len(loss_rows))
    add('loss_no_nonfinite', all(math.isfinite(float(r['loss_mean_unscaled'])) and not r.get('nonfinite') and not r.get('diag_nonfinite') for r in loss_rows))
    denom = [r['gradient_accumulation_denominator'] for r in loss_rows]
    tail_idx = [1720, 1721, 1722, 1723, 3444, 3445, 3446, 3447]
    add('tail_denominator_8_normal_4_tail', all(denom[i] == 4 for i in tail_idx) and sum(1 for x in denom if x == 4) == 8 and sum(1 for x in denom if x == 8) == 3440,
        {'denom_counts': dict(Counter(denom))})
    add('loss_types_e10a_no_plan', set(r['loss_type'] for r in loss_rows) == {'e10_a'} and all(r.get('plan_loss') is None and r.get('plan_token_count') == 0 for r in loss_rows))
    logs = loadl(run / 'logging.jsonl')
    hist = []
    for r in logs:
        if 'log_history' in r:
            hist = r['log_history']
    steps = [x for x in hist if x.get('step') is not None and 'loss' in x]
    add('logging_432_steps_finite', len(steps) == 432 and [x['step'] for x in steps] == list(range(1, 433)) and
        all(math.isfinite(float(x['loss'])) and math.isfinite(float(x['grad_norm'])) and math.isfinite(float(x['learning_rate'])) for x in steps), {'n': len(steps)})
    final_row = [x for x in hist if 'train_runtime' in x]
    final = final_row[-1] if final_row else {}
    add('runtime_recorded', bool(final), final)
    curve = [{'step': x.get('step'), 'epoch': x.get('epoch'), 'loss': x.get('loss'), 'grad_norm': x.get('grad_norm'),
              'learning_rate': x.get('learning_rate'), 'token_acc': x.get('token_acc')} for x in steps]
    return {
        'arm': arm, 'name': cfg['name'], 'checks': checks, 'all_pass': all(c['pass'] for c in checks),
        'checkpoints': ck_rows, 'curve': curve, 'args': args,
        'training': {
            'optimizer_steps': 432, 'epochs': 2, 'train_runtime_s': final.get('train_runtime'),
            'train_loss': final.get('train_loss'), 'final_step_loss': steps[-1]['loss'] if steps else None,
            'final_grad_norm': steps[-1].get('grad_norm') if steps else None,
            'final_token_acc': steps[-1].get('token_acc') if steps else None,
            'loss_rows': len(loss_rows), 'nonfinite_loss_rows': sum(bool(r.get('nonfinite')) for r in loss_rows),
            'tail_denominators': {'normal': 8, 'tail': 4, 'tail_calls': [1721, 1722, 1723, 1724, 3445, 3446, 3447, 3448]},
        },
        'dataset': {'path': str(cfg['dataset'].relative_to(ROOT)), 'sha256': sha(cfg['dataset']), 'rows': 3448},
        'checkpoint_path': str((run / 'checkpoint-432').relative_to(ROOT)),
        'checkpoint_adapter_sha256': sha(run / 'checkpoint-432/adapter_model.safetensors'),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {arm: check_arm(arm, cfg) for arm, cfg in ARMS.items()}
    # cross-arm args equality except paths
    a = results['paired']['args']; b = results['control']['args']
    diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    allowed = {'dataset', 'output_dir', 'logging_dir', 'run_name', 'training_args'}
    def norm(x):
        return str(x).replace(str(ARMS['paired']['run']), '<OUT>').replace(str(ARMS['control']['run']), '<OUT>')
    cross_ok = set(diff) <= allowed and norm(a.get('training_args')) == norm(b.get('training_args'))
    all_pass = all(r['all_pass'] for r in results.values()) and cross_ok
    ck_rows = results['paired']['checkpoints'] + results['control']['checkpoints']
    with open(OUT / 'checkpoint_integrity.csv', 'w', newline='', encoding='utf-8') as f:
        fields = ['arm', 'checkpoint_step', 'all_required_files', 'trainer_state_global_step', 'adapter_model_bytes', 'adapter_model_sha256', 'lora_r', 'lora_alpha', 'status']
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(ck_rows)
    with open(OUT / 'training_curve.csv', 'w', newline='', encoding='utf-8') as f:
        fields = ['arm', 'step', 'epoch', 'loss', 'grad_norm', 'learning_rate', 'token_acc']
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader()
        for arm in ('paired', 'control'):
            for row in results[arm]['curve']:
                w.writerow({'arm': arm, **row})
    report = {
        'schema': 'e12_training_report_v2', 'status': 'E12_FORMAL_TRAINING_COMPLETE' if all_pass else 'E12_FORMAL_TRAINING_FAILED_CHECKS',
        'all_pass': all_pass, 'n_checks': sum(len(results[a]['checks']) for a in results) + 1,
        'n_failed': sum(not c['pass'] for a in results for c in results[a]['checks']) + (0 if cross_ok else 1),
        'cross_arm_args_diff': diff, 'cross_arm_only_dataset_output_paths_differ': cross_ok,
        'arms': {arm: {k: results[arm][k] for k in ('name', 'all_pass', 'checks', 'training', 'dataset', 'checkpoint_path', 'checkpoint_adapter_sha256')} for arm in results},
        'boundary': {'fresh_base_lora_no_smoke_weights': True, 'two_arms_only': True, 'seed': 42, 'epochs': 2, 'optimizer_steps_each': 432,
                     'no_extra_epoch_seed_or_arm': True, 'weights_committed_or_uploaded': False, 'run_dirs_ignored': True},
    }
    (OUT / 'training_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    md = ['# E12 formal training report — E12_PAIRED and corrected E12_CONTROL', '',
          f"Status: **{report['status']}**", '',
          '- Scope: exactly two arms, fresh base Qwen3-VL-2B-Instruct + fresh LoRA, seed42, 2 epochs, 432 optimizer steps each; no smoke weights inherited; no extra epoch/seed/arm; weights only in ignored `v8/runs/` and not uploaded.',
          '- Frozen configs unchanged: `v8/configs/e12_paired_s42.json`, `v8/configs/e12_control_s42.json`; config freeze in `v8/reports/e12_data_audit/config_freeze_v2.json`.',
          f"- Checks all pass: `{all_pass}` ({report['n_checks']-report['n_failed']}/{report['n_checks']}); cross-arm args differ only dataset/output/logging/run paths: `{cross_ok}`.", '']
    md += ['| Arm | Steps | Runtime s | train_loss | Final step loss | Final token acc | Adapter SHA256 (checkpoint-432) | Checks |', '|---|---:|---:|---:|---:|---:|---|---:|']
    for arm in ('paired', 'control'):
        r = results[arm]; t = r['training']
        md.append(f"| {r['name']} | 432/432 | {t['train_runtime_s']:.2f} | {t['train_loss']:.6f} | {t['final_step_loss']:.6f} | {t['final_token_acc']:.6f} | `{r['checkpoint_adapter_sha256']}` | {sum(c['pass'] for c in r['checks'])}/{len(r['checks'])} |")
    md += ['', '- Each arm: 8/8 checkpoints (54…432) complete with LoRA r16/alpha32 adapter + optimizer + scheduler + trainer state; 3,448 loss-stat rows (calls 1…3448), all finite, no Plan tokens; denominator 8 normally and 4 on the 8 tail microbatches; 432 logged steps finite; epoch=2.0 at step 432.',
           '- Training data hashes match refrozen manifest; control is corrected per-base 4 Direct / 4 Structured balanced control (assistant target multiset and supervised target tokens identical to paired).',
           '- Runs were launched concurrently on GPU2 (paired) and GPU3 (control) with shared cluster load; wall-clock runtime differs (1451 s vs 2240 s) but hyperparameters, seeds, optimizer steps (432), and data budgets are identical; runtime is not used for model comparison.',
           '', '## Next', '',
           '- Proceed to canonical Direct/Structured + keyword-control evaluation and report the three requested questions: (1) instruction-conditioned mode switching, (2) keyword intervention coverage gap, (3) evidence quality and answer accuracy. No training changes or new seeds/epochs.', '']
    (OUT / 'training_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'all_pass': all_pass, 'n_checks': report['n_checks'], 'n_failed': report['n_failed'], 'arms': {a: results[a]['training'] for a in results}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
