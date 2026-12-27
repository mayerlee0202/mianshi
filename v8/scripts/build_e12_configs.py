#!/usr/bin/env python3
"""Build and freeze E12 paired/control experiment configs (v2 control refreeze; smoke only authorized)."""
import hashlib, json
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
D = ROOT / 'v8/data/e12'
CONF = ROOT / 'v8/configs'
REP = ROOT / 'v8/reports/e12_data_audit'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def common(arm, dataset, index, extra):
    m = json.loads((D / 'manifest_freeze.json').read_text())
    return {
        'schema': 'e12_training_config_v2',
        'arm': arm,
        'status': 'CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED',
        'generated_at': '2026-12-27',
        'authorization': {
            'smoke_5_steps_per_arm': True,
            'formal_training': False,
            'formal_training_note': 'Do not run --phase full until explicit separate authorization; train_e12.py refuses full without --allow-full-training.',
        },
        'model': {
            'base_model': '/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct',
            'init': 'original base model, fresh LoRA (no checkpoint resume, no adapter init from E10/E11)',
            'training_script': 'v8/scripts/train_e12.py',
            'trainer_script_sha256': sha(ROOT / 'v8/scripts/train_e12.py'),
            'loss_type': 'v10_e10_a',
            'loss_class': 'v6/scripts/e10_loss.py::E10ALoss (unmodified E9 field loss weights)',
        },
        'data': {
            'dataset': dataset,
            'dataset_sha256': sha(ROOT / dataset),
            'index': index,
            'index_sha256': sha(ROOT / index),
            'data_manifest': 'v8/data/e12/manifest_freeze.json',
            'data_manifest_schema': m['schema'],
            'data_manifest_sha256': sha(D / 'manifest_freeze.json'),
            'control_pair_assignment': 'v8/data/e12/control_pair_assignment.json' if arm == 'CONTROL_UNPAIRED' else None,
            'control_pair_assignment_sha256': sha(D / 'control_pair_assignment.json') if arm == 'CONTROL_UNPAIRED' else None,
            'counts': {'total': 3448, 'synthetic_mode_rows': 1952, 'natural_auxiliary_rows': 1496,
                       'direct_synthetic': 976, 'structured_synthetic': 976},
            'fixed_order': True,
            'plan_prefix': False,
            **extra,
        },
        'hyperparameters': {
            'epochs': 2, 'samples_per_epoch': 3448,
            'per_device_train_batch_size': 2, 'microbatches_per_epoch': 1724,
            'microbatches_total': 3448, 'gradient_accumulation_steps': 8,
            'effective_batch_size': 16, 'optimizer_steps_per_epoch': 216,
            'optimizer_steps_total': 432, 'tail_accum_microbatches_per_epoch': 4,
            'tail_accum_steps': [216, 432], 'learning_rate': 1e-4,
            'optimizer': 'adamw_torch', 'lr_scheduler_type': 'cosine',
            'warmup_ratio': 0.05, 'warmup_steps': 0, 'weight_decay': 0.01,
            'max_grad_norm': 1.0, 'lora_rank': 16, 'lora_alpha': 32,
            'lora_dropout': 0.05, 'target_modules': 'all-linear',
            'freeze_vit': True, 'freeze_aligner': True,
            'gradient_checkpointing': True, 'vit_gradient_checkpointing': False,
            'max_length': 4096, 'packing': False, 'attn_impl': 'sdpa',
            'torch_dtype': 'bfloat16', 'bf16': True, 'fp16': False,
            'seed': 42, 'data_seed': 42, 'dataset_shuffle': False,
            'train_dataloader_shuffle': False, 'split_dataset_ratio': 0.0,
            'dataset_num_proc': 1, 'dataloader_num_workers': 0,
            'logging_steps': 1, 'save_strategy': 'steps', 'save_steps': 54,
            'save_total_limit': 10, 'report_to': 'none', 'add_version': False,
            'max_steps': -1,
        },
        'loss': {
            'type': 'v10_e10_a', 'segment_weights': {'evidence': 0.30, 'expression': 0.20, 'answer': 0.50},
            'evidence_field_weights': {'category': 1.0, 'series': 1.0, 'value': 1.0, 'unit': 4.0,
                                       'value_separator': 3.0, 'separator': 1.0, 'variable': 1.0, 'evidence_tag': 1.0},
            'weights_modified': False, 'plan_loss': False,
            'natural_supervision': '1496 unchanged E10-A natural answer-only rows shared identically across arms',
        },
        'smoke': {
            'authorized': True, 'phase': 'smoke', 'epochs': 1, 'max_steps': 5,
            'save_steps': 5, 'save_total_limit': 1,
            'output_dir': f"v8/runs/smoke_e12_{'paired' if arm == 'E12_PAIRED' else 'control'}_s42",
            'command': f"CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v8/scripts/train_e12.py --arm {'paired' if arm == 'E12_PAIRED' else 'control'} --phase smoke --output-dir /mnt/hdd/lhy/mianshi/v8/runs/smoke_e12_{'paired' if arm == 'E12_PAIRED' else 'control'}_s42",
            'note': '5 optimizer steps only; no formal continuation; smoke output is ignored under v8/runs and not uploaded.',
        },
        'formal_plan': {
            'authorized': False,
            'phase': 'full',
            'output_dir': f"v8/runs/full_e12_{'paired' if arm == 'E12_PAIRED' else 'control'}_s42",
            'same_hyperparameters_as_e10a_e11': True,
            'comparison_roles': {
                'primary': 'E12_PAIRED vs CONTROL_UNPAIRED_v2 (paired instruction value)',
                'historical_secondary': ['E12_PAIRED vs E10-A (full scheme practical value)', 'E12_PAIRED vs E11 (keyword dependence mitigation)'],
            },
        },
        'boundary': {'no_formal_training_authorized': True, 'no_weight_upload': True,
                     'no_final_clean_holdout_access': True, 'e12_paired_byte_unchanged_v1': True},
    }


def main():
    CONF.mkdir(parents=True, exist_ok=True)
    paired = common('E12_PAIRED', 'v8/data/e12/e12_train_3448.jsonl', 'v8/data/e12/e12_train_index_3448.jsonl', {
        'role': 'paired instruction supervision treatment',
        'per_base_balance': '4 Direct + 4 Structured rows per base; every base-style cell appears once Direct and once Structured',
    })
    control = common('CONTROL_UNPAIRED', 'v8/data/e12/control_unpaired_train_3448.jsonl', 'v8/data/e12/control_unpaired_index_3448.jsonl', {
        'role': 'corrected equal-budget unpaired-modes control (v2 balanced per base)',
        'per_base_balance': '4 Direct + 4 Structured rows per base; 4 keyword-present + 4 keyword-absent; two styles Direct-only x2 and complementary two styles Structured-only x2; no base has zero Direct or zero Structured supervision',
        'assignment_constraints': 'six unordered two-of-four style pairs balanced randomized via seed42 MILP; per-style Direct bases 122 globally and 61 per task; per-operation style direct rows floor/ceil(n/2); assistant target multiset and supervised target token totals identical to E12_PAIRED',
        'odd_operation_tolerance': 'difference=37 and average=31 odd base counts -> style-level Direct rows differ by at most 1 row from paired; per-operation Direct/Structured totals exact',
    })
    (CONF / 'e12_paired_s42.json').write_text(json.dumps(paired, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    (CONF / 'e12_control_s42.json').write_text(json.dumps(control, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    freeze = {
        'schema': 'e12_config_freeze_v2',
        'generated_at': '2026-12-27',
        'status': 'CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED',
        'refreeze_reason': 'CONTROL_UNPAIRED corrected to per-base 4 Direct/4 Structured balanced six-pair randomization; E12_PAIRED data bytes unchanged from v1 commit 8ac15ec.',
        'configs': {n: sha(CONF / n) for n in ('e12_paired_s42.json', 'e12_control_s42.json')},
        'trainer_script': {'path': 'v8/scripts/train_e12.py', 'sha256': sha(ROOT / 'v8/scripts/train_e12.py')},
        'data_manifest': {'path': 'v8/data/e12/manifest_freeze.json', 'sha256': sha(D / 'manifest_freeze.json'), 'schema': 'e12_data_manifest_freeze_v2'},
        'control_assignment': {'path': 'v8/data/e12/control_pair_assignment.json', 'sha256': sha(D / 'control_pair_assignment.json')},
        'audit': {'path': 'v8/reports/e12_data_audit/validation_e12_data.json', 'sha256': sha(REP / 'validation_e12_data.json')},
        'paired_unchanged': {
            'e12_train_3448.jsonl': sha(D / 'e12_train_3448.jsonl'),
            'e12_train_index_3448.jsonl': sha(D / 'e12_train_index_3448.jsonl'),
            'matches_v1_commit': '8ac15ecc00a37139d8df1a385d5454670bdf221d',
        },
        'authorization': {'smoke_5_steps': True, 'formal_training': False},
    }
    (REP / 'config_freeze_v2.json').write_text(json.dumps(freeze, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'configs': freeze['configs'], 'config_freeze': sha(REP / 'config_freeze_v2.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
