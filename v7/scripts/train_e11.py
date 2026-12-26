#!/usr/bin/env python3
"""E11 training entrypoint: E10-A data/order/loss/hyperparameters with only 974 user questions naturalized."""
import argparse, json, os, sys, types
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'v6/scripts')); sys.path.insert(0, str(ROOT / 'v5'))
from e10_loss import E10ALoss  # noqa: E402
from swift.loss import loss_map
loss_map['v10_e10_a'] = E10ALoss
from train_e10 import build_args as build_e10_args
from swift.pipelines import sft_main

DEFAULT_DATASET = ROOT / 'v7/data/e11/e11_train.jsonl'
DEFAULT_OUTPUT = ROOT / 'v7/runs/full_e11_a_s42'


def build_e11_args(args):
    ns = types.SimpleNamespace(arm='a', phase=args.phase, dataset=str(args.dataset or DEFAULT_DATASET),
                               output_dir=str(args.output_dir), epochs=args.epochs, max_steps=args.max_steps,
                               save_steps=args.save_steps, seed=args.seed, data_seed=args.data_seed)
    argv = build_e10_args(ns)
    # E11 uses E10-A loss and protocol only; assert no plan arm or other loss slipped in.
    d = {argv[i]: argv[i + 1] for i in range(0, len(argv), 2)}
    if d.get('--loss_type') != 'v10_e10_a':
        raise ValueError('E11 must use E10-A loss v10_e10_a')
    if d.get('--dataset_shuffle') != 'false' or d.get('--train_dataloader_shuffle') != 'false':
        raise ValueError('E11 must inherit E10-A deterministic order controls')
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='full', choices=['smoke', 'full'])
    ap.add_argument('--dataset', default=str(DEFAULT_DATASET))
    ap.add_argument('--output-dir', default=str(DEFAULT_OUTPUT))
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--save-steps', type=int)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    argv = build_e11_args(args)
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'argv': argv, 'phase': args.phase,
                          'note': 'No model load, no GPU optimization, no training performed.'}, ensure_ascii=False, indent=2))
        return
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('E10_LOSS_LOG', str(Path(args.output_dir) / 'loss_stats.jsonl'))
    print('V7_E11_TRAINER phase=%s loss_type=%s dataset_shuffle=false train_dataloader_shuffle=false' % (args.phase, 'v10_e10_a'), flush=True)
    sft_main(argv)


if __name__ == '__main__':
    main()
