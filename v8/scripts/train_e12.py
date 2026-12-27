#!/usr/bin/env python3
"""E12 training entrypoint: E10-A loss/schedule with refrozen paired or balanced-control data. Formatting/smoke only unless explicitly authorized for full training."""
import argparse, hashlib, json, os, sys, types
from pathlib import Path

ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'v6/scripts')); sys.path.insert(0, str(ROOT / 'v5'))
from e10_loss import E10ALoss
from swift.loss import loss_map
loss_map['v10_e10_a'] = E10ALoss
from train_e10 import build_args as build_e10_args
from swift.pipelines import sft_main

DEFAULT_DATASETS = {
    'paired': ROOT / 'v8/data/e12/e12_train_3448.jsonl',
    'control': ROOT / 'v8/data/e12/control_unpaired_train_3448.jsonl',
}
MANIFEST = ROOT / 'v8/data/e12/manifest_freeze.json'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify_dataset_against_freeze(dataset, arm):
    m = json.loads(MANIFEST.read_text())
    dataset = Path(dataset).resolve()
    name = dataset.name
    frozen_dir = (ROOT / 'v8/data/e12').resolve()
    if dataset.parent != frozen_dir or name not in m.get('files', {}):
        raise ValueError(f'E12 dataset not in refrozen manifest: {dataset}')
    if sha(dataset) != m['files'][name]:
        raise ValueError(f'E12 dataset hash mismatch: {name}')
    if arm == 'paired' and name != 'e12_train_3448.jsonl':
        raise ValueError('paired arm must use e12_train_3448.jsonl')
    if arm == 'control' and name != 'control_unpaired_train_3448.jsonl':
        raise ValueError('control arm must use control_unpaired_train_3448.jsonl')
    return m['schema']


def build_e12_args(args):
    dataset = Path(args.dataset or DEFAULT_DATASETS[args.arm])
    manifest_schema = verify_dataset_against_freeze(dataset, args.arm)
    ns = types.SimpleNamespace(arm='a', phase=args.phase, dataset=str(dataset),
                               output_dir=str(args.output_dir), epochs=args.epochs,
                               max_steps=args.max_steps, save_steps=args.save_steps,
                               seed=args.seed, data_seed=args.data_seed)
    argv = build_e10_args(ns)
    d = {argv[i]: argv[i + 1] for i in range(0, len(argv), 2)}
    if d.get('--loss_type') != 'v10_e10_a':
        raise ValueError('E12 must use E10-A loss v10_e10_a')
    if d.get('--dataset_shuffle') != 'false' or d.get('--train_dataloader_shuffle') != 'false':
        raise ValueError('E12 must inherit deterministic fixed-order controls')
    if d.get('--per_device_train_batch_size') != '2' or d.get('--gradient_accumulation_steps') != '8' or d.get('--learning_rate') != '1e-4':
        raise ValueError('E12 smoke/full must keep E10-A/E11 effective batch and LR controls')
    if args.phase == 'smoke' and d.get('--max_steps') != '5':
        raise ValueError(f'E12 smoke must be exactly 5 optimizer steps, got {d.get("--max_steps")}')
    return argv, manifest_schema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['paired', 'control'])
    ap.add_argument('--phase', default='smoke', choices=['smoke', 'full'])
    ap.add_argument('--dataset')
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--save-steps', type=int)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--allow-full-training', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.phase == 'full' and not args.allow_full_training:
        raise SystemExit('Formal E12 training is NOT authorized in this step. Use --phase smoke only; formal training requires separate explicit authorization.')
    argv, manifest_schema = build_e12_args(args)
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'arm': args.arm, 'phase': args.phase,
                          'manifest_schema': manifest_schema, 'argv': argv,
                          'note': 'No model load, no GPU optimization, no training performed.'},
                         ensure_ascii=False, indent=2))
        return
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('E10_LOSS_LOG', str(Path(args.output_dir) / 'loss_stats.jsonl'))
    print('V8_E12_TRAINER arm=%s phase=%s loss_type=%s manifest=%s dataset_shuffle=false train_dataloader_shuffle=false' % (args.arm, args.phase, 'v10_e10_a', manifest_schema), flush=True)
    sft_main(argv)


if __name__ == '__main__':
    main()
