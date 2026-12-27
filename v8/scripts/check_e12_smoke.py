#!/usr/bin/env python3
"""Validate 5-step E12 smoke training for paired and corrected control arms (no formal training)."""
import hashlib, json, math, re
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
D = ROOT / 'v8/data/e12'
C = ROOT / 'v8/configs'
LOGS = ROOT / 'v8/reports/e12_smoke/logs'
REP = ROOT / 'v8/reports/e12_smoke'
ARM_DIRS = {'paired': ROOT / 'v8/runs/smoke_e12_paired_s42', 'control': ROOT / 'v8/runs/smoke_e12_control_s42'}
CONF_FILES = {'paired': C / 'e12_paired_s42.json', 'control': C / 'e12_control_s42.json'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def loadl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    checks = {}

    def rec(name, ok, detail=None):
        checks[name] = {'pass': bool(ok), 'detail': detail}

    cf = json.loads((ROOT / 'v8/reports/e12_data_audit/config_freeze_v2.json').read_text())
    rec('config_freeze_hashes_match',
        all(sha(C / n) == h for n, h in cf['configs'].items()) and
        sha(ROOT / cf['trainer_script']['path']) == cf['trainer_script']['sha256'] and
        sha(ROOT / cf['data_manifest']['path']) == cf['data_manifest']['sha256'] and
        sha(ROOT / cf['control_assignment']['path']) == cf['control_assignment']['sha256'] and
        sha(ROOT / cf['audit']['path']) == cf['audit']['sha256'])
    rec('formal_training_not_authorized_in_freeze', cf['authorization']['formal_training'] is False and cf['authorization']['smoke_5_steps'] is True)
    rec('no_formal_run_dirs_created', not any((ROOT / f'v8/runs/full_e12_{a}_s42').exists() for a in ('paired', 'control')))

    arm_summary = {}
    args_maps = {}
    for arm in ('paired', 'control'):
        cfg = json.loads(CONF_FILES[arm].read_text())
        out = ARM_DIRS[arm]
        rc = (LOGS / f'e12_{arm}_smoke.rc').read_text().strip()
        stdout = (LOGS / f'e12_{arm}_smoke_stdout.txt').read_text(errors='replace')
        rec(f'{arm}_rc_zero', rc == '0', rc)
        rec(f'{arm}_trainer_banner_present', f'V8_E12_TRAINER arm={arm} phase=smoke' in stdout and 'v10_e10_a' in stdout)
        rec(f'{arm}_no_traceback_or_oom', ('Traceback' not in stdout and 'CUDA out of memory' not in stdout and 'RuntimeError' not in stdout))
        args = json.loads((out / 'args.json').read_text()); args_maps[arm] = args
        rec(f'{arm}_args_dataset_matches_config', args['dataset'] == [str(ROOT / cfg['data']['dataset'])], args['dataset'])
        rec(f'{arm}_args_dataset_hash_matches_config', sha(Path(args['dataset'][0])) == cfg['data']['dataset_sha256'])
        rec(f'{arm}_args_output_dir_matches', args['output_dir'] == str(out), args['output_dir'])
        expected = {
            'max_steps': 5, 'num_train_epochs': 1.0, 'per_device_train_batch_size': 2,
            'gradient_accumulation_steps': 8, 'learning_rate': 0.0001, 'optim': 'adamw_torch',
            'lr_scheduler_type': 'cosine', 'warmup_ratio': 0.05, 'weight_decay': 0.01,
            'max_grad_norm': 1.0, 'lora_rank': 16, 'lora_alpha': 32.0, 'lora_dropout': 0.05,
            'target_modules': ['all-linear'], 'freeze_vit': True, 'freeze_aligner': True,
            'gradient_checkpointing': True, 'max_length': 4096, 'torch_dtype': 'bfloat16',
            'attn_impl': 'sdpa', 'seed': 42, 'data_seed': 42, 'dataset_shuffle': False,
            'train_dataloader_shuffle': False, 'save_steps': 5.0, 'save_total_limit': 1,
            'loss_type': 'v10_e10_a', 'report_to': ['none'],
        }
        bad = {k: [args.get(k), v] for k, v in expected.items() if args.get(k) != v}
        rec(f'{arm}_args_match_e12_smoke_hyperparameters', not bad, bad)
        raw_logging = loadl(out / 'logging.jsonl')
        logging = [x for x in raw_logging if 'loss' in x and 'global_step/max_steps' in x]
        rec(f'{arm}_logging_5_entries_steps1_to_5',
            len(logging) == 5 and [x['global_step/max_steps'] for x in logging] == [f'{i}/5' for i in range(1, 6)],
            len(logging))
        finite_log = all(all(math.isfinite(float(x[k])) for k in ('loss', 'grad_norm', 'token_acc')) for x in logging)
        rec(f'{arm}_logging_metrics_finite', finite_log,
            {'losses': [x['loss'] for x in logging], 'token_acc': [x['token_acc'] for x in logging]})
        ls = loadl(out / 'loss_stats.jsonl')
        rec(f'{arm}_loss_stats_40_microbatches_5x8', len(ls) == 40, len(ls))
        rec(f'{arm}_loss_stats_all_finite_no_plan_denom8',
            all(x.get('nonfinite') is False and x.get('diag_nonfinite') is False and x.get('gradient_accumulation_denominator') == 8 and
                x.get('plan_token_count') == 0 and x.get('sample_count') == 2 and x.get('loss_type') == 'e10_a' for x in ls))
        ck = out / 'checkpoint-5'
        files = sorted(p.name for p in ck.iterdir()) if ck.exists() else []
        rec(f'{arm}_checkpoint5_has_adapter_optimizer_trainer_state',
            ck.exists() and 'adapter_model.safetensors' in files and 'adapter_config.json' in files and
            'optimizer.pt' in files and 'trainer_state.json' in files and 'scheduler.pt' in files,
            files)
        st = json.loads((ck / 'trainer_state.json').read_text()) if (ck / 'trainer_state.json').exists() else {}
        ac = json.loads((ck / 'adapter_config.json').read_text()) if (ck / 'adapter_config.json').exists() else {}
        rec(f'{arm}_checkpoint5_trainer_step5_and_lora_r16_alpha32',
            st.get('global_step') == 5 and st.get('max_steps') == 5 and ac.get('r') == 16 and ac.get('lora_alpha') == 32.0,
            {'global_step': st.get('global_step'), 'max_steps': st.get('max_steps'), 'r': ac.get('r'), 'lora_alpha': ac.get('lora_alpha')})
        rec(f'{arm}_checkpoint5_adapter_nonzero', (ck / 'adapter_model.safetensors').exists() and (ck / 'adapter_model.safetensors').stat().st_size > 1_000_000)
        adapter_sha = sha(ck / 'adapter_model.safetensors') if (ck / 'adapter_model.safetensors').exists() else None
        arm_summary[arm] = {
            'rc': int(rc), 'global_step': st.get('global_step'), 'max_steps': st.get('max_steps'),
            'epochs': args['num_train_epochs'], 'losses': [x['loss'] for x in logging],
            'final_logged_loss': logging[-1]['loss'], 'mean_logged_loss': sum(x['loss'] for x in logging) / len(logging),
            'final_grad_norm': logging[-1]['grad_norm'], 'final_token_acc': logging[-1]['token_acc'],
            'optimizer_steps': len(logging), 'microbatches': len(ls),
            'loss_stats_all_finite': all(x.get('nonfinite') is False for x in ls),
            'adapter_model_sha256': adapter_sha, 'adapter_model_bytes': (ck / 'adapter_model.safetensors').stat().st_size if (ck / 'adapter_model.safetensors').exists() else None,
            'checkpoint_files': files,
        }
    diff = {k: [args_maps['paired'].get(k), args_maps['control'].get(k)] for k in sorted(set(args_maps['paired']) | set(args_maps['control']))
            if args_maps['paired'].get(k) != args_maps['control'].get(k)}
    allowed_diff = {'dataset', 'output_dir', 'logging_dir', 'run_name', 'training_args'}
    def norm_ta(x):
        return str(x.get('training_args', '')).replace(str(ARM_DIRS['paired']), '<OUT>').replace(str(ARM_DIRS['control']), '<OUT>')
    rec('paired_control_args_identical_except_data_and_output_paths',
        set(diff) <= allowed_diff and norm_ta(args_maps['paired']) == norm_ta(args_maps['control']), diff)
    tracked_bad = [str(p) for p in (ROOT / 'v8').rglob('*') if p.is_file() and p.suffix in {'.safetensors', '.pt', '.pth', '.bin'} and p.relative_to(ROOT / 'v8').parts[0] != 'runs']
    rec('no_weights_tracked_under_v8', not tracked_bad, tracked_bad[:10])
    rec('no_weights_uploaded_or_formal_checkpoint_exists',
        not any((ROOT / f'v8/runs/full_e12_{a}_s42').exists() for a in ('paired', 'control')) and
        all(len([d for d in (ROOT / f'v8/runs/smoke_e12_{a}_s42').glob('checkpoint-*')]) == 1 for a in ('paired', 'control')))
    failed = [k for k, v in checks.items() if not v['pass']]
    val = {
        'schema': 'e12_smoke_validation_v2', 'all_pass': not failed, 'failed': failed, 'checks': checks,
        'status': 'SMOKE_ONLY_COMPLETE_FORMAL_TRAINING_NOT_AUTHORIZED',
        'summary': arm_summary,
        'paired_control_args_diff': diff,
        'config_freeze_sha256': sha(ROOT / 'v8/reports/e12_data_audit/config_freeze_v2.json'),
        'boundary': {'five_steps_per_arm': True, 'formal_training_started': False, 'weight_upload': False},
    }
    (REP / 'smoke_validation.json').write_text(json.dumps(val, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    md = []
    md.append('# E12 smoke training report (5 optimizer steps per arm)')
    md.append('')
    md.append('**Status:** `SMOKE_ONLY_COMPLETE_FORMAL_TRAINING_NOT_AUTHORIZED`')
    md.append('')
    md.append(f"- Validation: **{'ALL PASS' if val['all_pass'] else 'FAILED'}** ({len(checks)-len(failed)}/{len(checks)} checks). Failed: {failed}")
    md.append('- Run scope: exactly 5 optimizer steps per arm on GPU3 (paired then control, sequential), fresh LoRA, E10-A loss `v10_e10_a`, no formal training, no weight upload.')
    md.append('- Config freeze: `v8/reports/e12_data_audit/config_freeze_v2.json` (`e12_paired_s42.json`, `e12_control_s42.json`).')
    md.append('- Logs: `v8/reports/e12_smoke/logs/`; smoke outputs are ignored under `v8/runs/smoke_e12_{paired,control}_s42/`.')
    md.append('')
    md.append('| Arm | RC | Global step | Epochs | Losses (steps 1–5) | Final loss | Final token acc | Microbatches | Adapter bytes |')
    md.append('|---|---:|---:|---:|---|---:|---:|---:|---:|')
    for a in ('paired', 'control'):
        s = arm_summary[a]
        md.append(f"| {a} | {s['rc']} | {s['global_step']}/{s['max_steps']} | {s['epochs']} | {[round(x,4) for x in s['losses']]} | {s['final_logged_loss']:.4f} | {s['final_token_acc']:.4f} | {s['microbatches']} | {s['adapter_model_bytes']:,} |")
    md.append('')
    md.append('- Both runs: 5 logged optimizer steps; 40 loss-stat microbatch records = 5 steps × 8 accumulations; all losses/grad norms finite; gradient accumulation denominator 8; no plan tokens; checkpoint-5 present with LoRA r16/alpha32 adapter, optimizer and trainer state.')
    md.append('- Paired vs control training args differ only in dataset path/output path (and logging path if present); all hyperparameters, seed, fixed order, batch/accum, LR cosine schedule, loss/weights are identical.')
    md.append('- No formal training run, full checkpoint, or uploaded weight exists. Formal training requires separate explicit authorization; `train_e12.py --phase full` is blocked without `--allow-full-training`.')
    md.append('')
    md.append('## Training-time controls and boundary')
    md.append('- Primary algorithmic control after refreeze: `E12_PAIRED` vs corrected `CONTROL_UNPAIRED` (per-base 4 Direct / 4 Structured, balanced six-pair assignment, identical assistant target multiset and supervised target tokens).')
    md.append('- Historical `E10-A` and `E11` remain secondary equal-step baselines only; future formal experiment must report these three contrasts separately.')
    md.append('- Smoke results establish only pipeline/data/loss/optimizer viability; they are **not** scientific evidence for or against E12 hypotheses.')
    (REP / 'smoke_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'all_pass': val['all_pass'], 'checks': len(checks), 'failed': failed,
                      'summary': {a: {k: arm_summary[a][k] for k in ('rc','global_step','final_logged_loss','final_token_acc','microbatches','adapter_model_bytes')} for a in arm_summary},
                      'args_diff_keys': list(diff)}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
