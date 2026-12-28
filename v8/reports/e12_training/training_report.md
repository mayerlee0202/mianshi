# E12 formal training report — E12_PAIRED and corrected E12_CONTROL

Status: **E12_FORMAL_TRAINING_COMPLETE**

- Scope: exactly two arms, fresh base Qwen3-VL-2B-Instruct + fresh LoRA, seed42, 2 epochs, 432 optimizer steps each; no smoke weights inherited; no extra epoch/seed/arm; weights only in ignored `v8/runs/` and not uploaded.
- Frozen configs unchanged: `v8/configs/e12_paired_s42.json`, `v8/configs/e12_control_s42.json`; config freeze in `v8/reports/e12_data_audit/config_freeze_v2.json`.
- Checks all pass: `True` (29/29); cross-arm args differ only dataset/output/logging/run paths: `True`.

| Arm | Steps | Runtime s | train_loss | Final step loss | Final token acc | Adapter SHA256 (checkpoint-432) | Checks |
|---|---:|---:|---:|---:|---:|---|---:|
| E12_PAIRED | 432/432 | 1451.39 | 0.169740 | 0.132836 | 0.954545 | `3d85dcd9aab9dce15e7dafaedecc70e3e35e6117f937f9e85888086fd2b8fbfd` | 14/14 |
| E12_CONTROL | 432/432 | 2240.43 | 0.169864 | 0.135519 | 0.967320 | `6c9ab856711c4d926a50afe74ae3be368530037ebe7c1bc0fc8bfe46034b2c52` | 14/14 |

- Each arm: 8/8 checkpoints (54…432) complete with LoRA r16/alpha32 adapter + optimizer + scheduler + trainer state; 3,448 loss-stat rows (calls 1…3448), all finite, no Plan tokens; denominator 8 normally and 4 on the 8 tail microbatches; 432 logged steps finite; epoch=2.0 at step 432.
- Training data hashes match refrozen manifest; control is corrected per-base 4 Direct / 4 Structured balanced control (assistant target multiset and supervised target tokens identical to paired).
- Runs were launched concurrently on GPU2 (paired) and GPU3 (control) with shared cluster load; wall-clock runtime differs (1451 s vs 2240 s) but hyperparameters, seeds, optimizer steps (432), and data budgets are identical; runtime is not used for model comparison.

## Next

- Proceed to canonical Direct/Structured + keyword-control evaluation and report the three requested questions: (1) instruction-conditioned mode switching, (2) keyword intervention coverage gap, (3) evidence quality and answer accuracy. No training changes or new seeds/epochs.

