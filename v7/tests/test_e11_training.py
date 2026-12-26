#!/usr/bin/env python3
import json, sys, types, unittest
from pathlib import Path
ROOT = Path('/mnt/hdd/lhy/mianshi')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'v7/scripts')); sys.path.insert(0, str(ROOT / 'v6/scripts'))
import train_e11

class E11TrainingTests(unittest.TestCase):
    def test_full_args_match_e10a_except_dataset_output(self):
        argv = train_e11.build_e11_args(types.SimpleNamespace(phase='full', dataset=None, output_dir=str(ROOT / 'v7/runs/full_e11_a_s42'), epochs=None, max_steps=None, save_steps=None, seed=42, data_seed=42))
        d = {argv[i]: argv[i+1] for i in range(0, len(argv), 2)}
        self.assertEqual(d['--loss_type'], 'v10_e10_a')
        self.assertEqual(d['--dataset'], str(ROOT / 'v7/data/e11/e11_train.jsonl'))
        self.assertEqual(d['--num_train_epochs'], '2')
        self.assertEqual(d['--per_device_train_batch_size'], '2')
        self.assertEqual(d['--gradient_accumulation_steps'], '8')
        self.assertAlmostEqual(float(d['--learning_rate']), 0.0001, places=12)
        self.assertEqual(d['--lora_rank'], '16')
        self.assertEqual(d['--lora_alpha'], '32')
        self.assertEqual(d['--lora_dropout'], '0.05')
        self.assertEqual(d['--target_modules'], 'all-linear')
        self.assertEqual(d['--freeze_vit'], 'true')
        self.assertEqual(d['--freeze_aligner'], 'true')
        self.assertEqual(d['--gradient_checkpointing'], 'true')
        self.assertEqual(d['--max_length'], '4096')
        self.assertEqual(d['--attn_impl'], 'sdpa')
        self.assertEqual(d['--torch_dtype'], 'bfloat16')
        self.assertEqual(d['--seed'], '42'); self.assertEqual(d['--data_seed'], '42')
        self.assertEqual(d['--dataset_shuffle'], 'false'); self.assertEqual(d['--train_dataloader_shuffle'], 'false')
        self.assertEqual(d['--save_steps'], '54'); self.assertEqual(d['--save_total_limit'], '10')
        self.assertNotIn('--max_steps', d)

if __name__ == '__main__':
    unittest.main()
