# E12 smoke training report (5 optimizer steps per arm)

**Status:** `SMOKE_ONLY_COMPLETE_FORMAL_TRAINING_NOT_AUTHORIZED`

- Validation: **ALL PASS** (34/34 checks). Failed: []
- Run scope: exactly 5 optimizer steps per arm on GPU3 (paired then control, sequential), fresh LoRA, E10-A loss `v10_e10_a`, no formal training, no weight upload.
- Config freeze: `v8/reports/e12_data_audit/config_freeze_v2.json` (`e12_paired_s42.json`, `e12_control_s42.json`).
- Logs: `v8/reports/e12_smoke/logs/`; smoke outputs are ignored under `v8/runs/smoke_e12_{paired,control}_s42/`.

| Arm | RC | Global step | Epochs | Losses (steps 1–5) | Final loss | Final token acc | Microbatches | Adapter bytes |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| paired | 0 | 5/5 | 1.0 | [2.9394, 2.6772, 2.7351, 2.0335, 1.743] | 1.7430 | 0.6726 | 40 | 69,788,264 |
| control | 0 | 5/5 | 1.0 | [2.8419, 2.826, 2.7015, 2.0168, 1.8434] | 1.8434 | 0.6795 | 40 | 69,788,264 |

- Both runs: 5 logged optimizer steps; 40 loss-stat microbatch records = 5 steps × 8 accumulations; all losses/grad norms finite; gradient accumulation denominator 8; no plan tokens; checkpoint-5 present with LoRA r16/alpha32 adapter, optimizer and trainer state.
- Paired vs control training args differ only in dataset path/output path (and logging path if present); all hyperparameters, seed, fixed order, batch/accum, LR cosine schedule, loss/weights are identical.
- No formal training run, full checkpoint, or uploaded weight exists. Formal training requires separate explicit authorization; `train_e12.py --phase full` is blocked without `--allow-full-training`.

## Training-time controls and boundary
- Primary algorithmic control after refreeze: `E12_PAIRED` vs corrected `CONTROL_UNPAIRED` (per-base 4 Direct / 4 Structured, balanced six-pair assignment, identical assistant target multiset and supervised target tokens).
- Historical `E10-A` and `E11` remain secondary equal-step baselines only; future formal experiment must report these three contrasts separately.
- Smoke results establish only pipeline/data/loss/optimizer viability; they are **not** scientific evidence for or against E12 hypotheses.
