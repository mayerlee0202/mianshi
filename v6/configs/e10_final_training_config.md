# E10 final training configuration (NOT STARTED)

Status: **ready_to_launch_NOT_STARTED**; formal training was not started. Datasets are final cleaned training files; training hyperparameters/loss weights are unchanged from phase 2.

## Data

- E10-A: `v6/data/e10_a.jsonl` SHA256 `31b832b693788fbf6dbd1933071de98f26327151371b03c6656ae26d5fb2aa39`; index `v6/manifests/e10_a_index.jsonl` SHA256 `1fd4b860f7e262ec9e0978bd0b5873ed1a52f1b8948cc27d3369954cce405ddc`; loss `v10_e10_a`.
- E10-B: `v6/data/e10_b.jsonl` SHA256 `3746c98f4fde965ad3c8bfd0b395be659afae031768b6a4c40d379d8bacc12f9`; index `v6/manifests/e10_b_index.jsonl` SHA256 `f1376d7d289f6950fa8eba4e84300a408ef011c58f8805ffb91ceca8d7be9a6a`; loss `v10_e10_b`.
- Counts: `{'lookup': 974, 'calculate': 974, 'natural': 1500}`; A/B same samples/parents/order/questions `True`; only Plan prefix differs; seed42 permutation preserved.

## Hyperparameters (unchanged E9 configuration)

| setting | value |
|---|---|
| epochs | `2` |
| samples_per_epoch | `3448` |
| per_device_train_batch_size | `2` |
| microbatches_per_epoch | `1724` |
| microbatches_total | `3448` |
| gradient_accumulation_steps | `8` |
| effective_batch_size | `16` |
| optimizer_steps_per_epoch | `216` |
| optimizer_steps_total | `432` |
| tail_accum_microbatches_per_epoch | `4` |
| learning_rate | `0.0001` |
| optimizer | `adamw_torch` |
| lr_scheduler_type | `cosine` |
| warmup_ratio | `0.05` |
| weight_decay | `0.01` |
| max_grad_norm | `1.0` |
| lora_rank | `16` |
| lora_alpha | `32` |
| lora_dropout | `0.05` |
| target_modules | `all-linear` |
| freeze_vit | `true` |
| freeze_aligner | `true` |
| gradient_checkpointing | `true` |
| max_length | `4096` |
| packing | `false` |
| attn_impl | `sdpa` |
| seed | `42` |
| data_seed | `42` |
| save_steps | `54` |
| save_total_limit | `10` |

Shuffle: `dataset_shuffle=false`, `train_dataloader_shuffle=false` (explicit audited seed42 file order). Fresh LoRA initialization from base Qwen3-VL-2B for each arm.

## Launch command (E10-A)

```bash
cd /mnt/hdd/lhy/mianshi && CUDA_VISIBLE_DEVICES=<GPU> PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v6/scripts/train_e10.py --arm a --phase full --output-dir /mnt/hdd/lhy/mianshi/v6/runs/full_e10_a_s42
```

## Launch command (E10-B)

```bash
cd /mnt/hdd/lhy/mianshi && CUDA_VISIBLE_DEVICES=<GPU> PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v6/scripts/train_e10.py --arm b --phase full --output-dir /mnt/hdd/lhy/mianshi/v6/runs/full_e10_b_s42
```

Replace `<GPU>` with a free GPU with enough memory. Outputs/logs/checkpoints stay under ignored `v6/runs/`. `E10_LOSS_LOG` defaults to `<output-dir>/loss_stats.jsonl`; `--phase full` uses 2 epochs, 432 optimizer steps, save every 54 steps. Do not launch until final protocol approval; no final test/holdout access for tuning.
