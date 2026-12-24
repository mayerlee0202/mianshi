# E10 final training configuration (NOT STARTED)

Status: **ready_to_launch_NOT_STARTED**; formal training was not started. Datasets are final cleaned training files; training hyperparameters/loss weights are unchanged from phase 2. Final paired-unit patch applied after data cleaning.

## Data (final hashes)

- E10-A: `v6/data/e10_a.jsonl` SHA256 `1cd177949a533900642b2768e2d3250c689cfcd5ccabe7932737499b4ecf9839`; index `v6/manifests/e10_a_index.jsonl` SHA256 `e1934170f7fa101eea815615203581af011011376f05e50306c6f237bd6d1fd8`; loss `v10_e10_a`.
- E10-B: `v6/data/e10_b.jsonl` SHA256 `84674d597cf26dcd1c52b88e835cecbece99d69a97cbb473862f0f188853ab91`; index `v6/manifests/e10_b_index.jsonl` SHA256 `dc369f9486d17474a274cd53fc60676fce7d3a262feeb92cccd90d95347bf9aa`; loss `v10_e10_b`.
- Token totals: E10-A `{'input_tokens': 1764184, 'supervised_tokens': 117954, 'evidence_tokens': 66056, 'expression_tokens': 11058, 'answer_tokens': 40840, 'plan_tokens': 0}`; E10-B `{'input_tokens': 1775872, 'supervised_tokens': 129642, 'evidence_tokens': 66056, 'expression_tokens': 11058, 'answer_tokens': 40840, 'plan_tokens': 11688}`.
- Counts: 974 lookup + 974 calculate + 1500 natural = 3448; A/B same samples/parents/order/questions; only Plan prefix differs; seed42 permutation preserved.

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

Replace `<GPU>` with a free GPU. Outputs/logs/checkpoints stay under ignored `v6/runs/`. `E10_LOSS_LOG` defaults to `<output-dir>/loss_stats.jsonl`; `--phase full` uses 2 epochs, 432 optimizer steps, save every 54 steps. Do not launch until protocol approval; no final test/holdout access for tuning.
