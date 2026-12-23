# E9 training data and training audit

Generated: 2026-12-23T22:22:13
Sources: `v5/manifests/mix.jsonl`, `mix_index.jsonl`, `v5/configs/{d2,e9}.yaml`, `v5/build_mix.py`, `v5/segment_loss.py`, `v5/field_loss.py`, and E9 full training logs. No ChartQA Test or ChartQAPro Holdout data was read.

## Frozen E9 data

| item | value |
|---|---:|
| total records | 3448 |
| synthetic S (process) | 1948 |
| natural N (answer-only) | 1500 |
| S unique parents | 985 |
| N unique parents | 955 |
| all unique training parents | 1940 |
| S/N parent overlap | 0 |
| S parent questions distribution | {1: 22, 2: 963} |
| N parent questions distribution | {1: 413, 2: 540, 3: 1, 4: 1} |

Operation distribution (S):

| operation | count |
|---|---:|
| ratio | 387 |
| sum | 486 |
| difference | 587 |
| average | 488 |

Chart type distribution:

| split | bar | line | pie |
|---|---:|---:|---:|
| S | 1764 | 154 | 30 |
| N | 1152 | 237 | 111 |

Unit distributions:

| split | unit counts |
|---|---|
| S evidence unit | {'million': 940, '%': 1146, '': 1250, 'dollars': 92, 'billion': 404, 'thousand': 60, 'USD': 4} |
| S answer unit | {'': 882, '%': 284, 'dollars': 41, 'pp': 179, 'million': 372, 'billion': 163, 'thousand': 25, 'USD': 2} |
| N parsed answer unit | {None: 1214, 'non_numeric_or_text': 286} |

## E9 training configuration actually used

| hyperparameter | value |
|---|---:|
| epochs | 2.0 |
| optimizer_steps | 432 |
| steps_per_epoch | 216 |
| samples_per_epoch | 3448 |
| microbatches_per_epoch | 1724 |
| microbatches_total | 3448 |
| tail_microbatches_last_accum_group_per_epoch | 4 |
| samples_total | 6896 |
| per_device_train_batch_size | 2 |
| gradient_accumulation_steps | 8 |
| effective_batch_size | 16 |
| dataset_shuffle | true |
| train_dataloader_shuffle | false |
| dataloader_num_workers | 0 |
| dataloader_drop_last | false |
| learning_rate | 0.0001 |
| optimizer | "adamw_torch" |
| lr_scheduler_type | "cosine" |
| warmup_ratio | 0.05 |
| weight_decay | 0.01 |
| max_grad_norm | 1.0 |
| seed | 42 |
| data_seed | 42 |
| max_length | 4096 |
| packing | false |
| lora_rank | 16 |
| lora_alpha | 32.0 |
| lora_dropout | 0.05 |
| target_modules | ["all-linear"] |
| freeze_vit | true |
| freeze_aligner | true |
| gradient_checkpointing | true |
| torch_dtype | "bfloat16" |
| attn_impl | "sdpa" |
| loss_type | "v5_e9" |
| field_weights | {"category": 1, "series": 1, "value": 1, "unit": 4, "value_separator": 3, "separator": 1, "variable": 1, "evidence_tag": 1} |
| outer_weights | {"evidence": 0.3, "expression": 0.2, "answer": 0.5} |
| train_loss | 0.15384076 |
| peak_memory_gib | 9.26 |
| training_integrity_overall_pass | true |

Training-order note: E9 had dataset_shuffle=True at the Swift argument/config level, which applies an additional HF Dataset.shuffle before the sequential DataLoader; the exact runtime permutation was not logged. E9 was not retrained. E10 passes dataset_shuffle=false and train_dataloader_shuffle=false so its effective order is the audited seed-42 file permutation recorded in v6/manifests/e10_shuffle_permutation.json; this is a documented confound.

Field loss details:
- field weights: `[1.0, 1.0, 1.0, 4.0, 3.0, 1.0, 1.0, 1.0]`
- field priority: `['unit', 'value_separator', 'category', 'series', 'value', 'variable', 'separator', 'evidence_tag']`
- outer segment weights: `{'evidence': 0.3, 'expression': 0.2, 'answer': 0.5}`
- evidence segment tokens in E9 full training: `84670`
- E9 training integrity overall_pass: `True`

## Dev prediction reference

No E9 dev_300 prediction manifest found in v5/predictions; only val_selection (selection_300) native/P2-37 and H-full P2 exist. D6.5 uses val_selection references where applicable; no inference was run.
