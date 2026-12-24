# E10 formal training report (E10-A / E10-B)

Generated: 2026-12-24T23:47:29

**Status: FORMAL_TRAINING_COMPLETED**. Commit `06d66c2fb8ea0c3e1c94e7d4490b9cd683c55bbd`; frozen E10 data, indices, SHA256, train script and loss weights were used unchanged. Both runs started from original Qwen3-VL-2B-Instruct fresh LoRA (no adapter warm-start). No final test / ChartQAPro Holdout access; no extra seed; no E10-C; no v4/v5 modification.

## 1. Preflight

- GPU: CUDA_VISIBLE_DEVICES=2; free GPU memory 21,116 MiB at preflight; disk available 7.5T; training ran sequentially: E10-A then E10-B on GPU2.
- Frozen data SHA256: `E10-A` `1cd177949a533900642b2768e2d3250c689cfcd5ccabe7932737499b4ecf9839`; `E10-B` `84674d597cf26dcd1c52b88e835cecbece99d69a97cbb473862f0f188853ab91`; indices `e1934170f7fa101eea815615203581af011011376f05e50306c6f237bd6d1fd8` / `dc369f9486d17474a274cd53fc60676fce7d3a262feeb92cccd90d95347bf9aa`.
- Scripts unchanged: train_e10.py `ff07a9a8bd5082e96fee4ce36d0f0aff6b57879f0d934a3e7a92d36881991df7`; e10_loss.py `283a606d6138d3f2234a0dc68ab406ac1196c5831cd97865f8f624a05b5aec1f`.

## 2. Training completion and loss summary

| metric | E10-A | E10-B |
|---|---:|---:|
| optimizer steps | 432/432 | 432/432 |
| epochs | 2.0 | 2.0 |
| train runtime (s) | 1486.53 | 1430.69 |
| final logged train_loss | 0.164251 | 0.184872 |
| loss rows / calls | 3448 / [1, 3448] | 3448 / [1, 3448] |
| nonfinite loss rows | 0 | 0 |
| all logging values finite | True | True |
| gradient accumulation denominator counts | {8: 3440, 4: 8} | {8: 3440, 4: 8} |
| tail denominator / rows / optimizer steps | 4 / 8 / [216, 432] | 4 / 8 / [216, 432] |
| peak logged memory (GiB) | 18.97 | 19.34 |
| unscaled loss mean (min–max) | 0.1646 (0.0000–3.3908) | 0.1853 (0.0000–4.2188) |
| evidence loss mean | 0.1953 | 0.1547 |
| expression loss mean | 0.1810 | 0.1386 |
| answer loss mean | 0.1257 | 0.1288 |
| plan loss mean (rows) | — (0) | 0.3749 (2788) |
| evidence weighted contribution mean | 0.0336 | 0.0266 |
| expression weighted contribution mean | 0.0205 | 0.0160 |
| answer weighted contribution mean | 0.1105 | 0.1078 |
| plan weighted contribution mean | 0.0000 | 0.0349 |
| max |contribution sum − unscaled loss| | 0.00000030 | 0.00000032 |
| plan token count total | 0 | 23376 |
| checkpoints ok | 8/8 (True) | 8/8 (True) |
| all config checks pass | True (16/16) | True (16/16) |

Note: tail accumulation groups occur at optimizer steps 216 and 432 (4 micro-batches each, denominator 4); all other steps use denominator 8. `E10-A` plan loss is intentionally null/0; `E10-B` plan loss is logged separately.

## 3. Training state comparison at steps 108 / 216 / 324 / 432

| arm | step | epoch | loss | grad_norm | lr | token_acc | memory GiB | unscaled step loss | plan loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_A | 108 | 0.5012 | 0.1180 | 0.7727 | 8.953e-05 | 0.9747 | 18.97 | 0.1180 | — |
| E10_A | 216 | 1.0000 | 0.0211 | 0.3074 | 5.421e-05 | 0.9921 | 18.97 | 0.0211 | — |
| E10_A | 324 | 1.5012 | 0.0776 | 0.5482 | 1.617e-05 | 0.9860 | 18.97 | 0.0776 | — |
| E10_A | 432 | 2.0000 | 0.0077 | 0.1465 | 0.000e+00 | 0.9974 | 18.97 | 0.0077 | — |
| E10_B | 108 | 0.5012 | 0.1344 | 2.1812 | 8.953e-05 | 0.9689 | 19.34 | 0.1344 | 0.0042 |
| E10_B | 216 | 1.0000 | 0.0248 | 0.4022 | 5.421e-05 | 0.9928 | 19.34 | 0.0248 | 0.0005 |
| E10_B | 324 | 1.5012 | 0.0713 | 0.3609 | 1.617e-05 | 0.9896 | 19.34 | 0.0713 | 0.0005 |
| E10_B | 432 | 2.0000 | 0.0062 | 0.1298 | 0.000e+00 | 0.9976 | 19.34 | 0.0062 | 0.0005 |

Checkpoints for these steps exist and passed integrity checks; **model selection is not performed based on training loss** (evaluation is a separate future step).

## 4. Checkpoint integrity

| arm | checkpoint | required files | adapter tensors | trainer_state step | adapter SHA256 | status |
|---|---:|---|---:|---:|---|---|
| E10_A | 54 | True | 392 | 54 | `999853df24ba5c8f…` | ok |
| E10_A | 108 | True | 392 | 108 | `3fb8afb81dde81db…` | ok |
| E10_A | 162 | True | 392 | 162 | `c78aff1523a672b3…` | ok |
| E10_A | 216 | True | 392 | 216 | `2ce149b436b69512…` | ok |
| E10_A | 270 | True | 392 | 270 | `66a4e5d737b073b0…` | ok |
| E10_A | 324 | True | 392 | 324 | `a2762d3a431b565b…` | ok |
| E10_A | 378 | True | 392 | 378 | `5cdc549c8a2cc7d8…` | ok |
| E10_A | 432 | True | 392 | 432 | `c20888f8cdbeef76…` | ok |
| E10_B | 54 | True | 392 | 54 | `1a6fb236c50ee6e2…` | ok |
| E10_B | 108 | True | 392 | 108 | `e15b649d36bd6aa9…` | ok |
| E10_B | 162 | True | 392 | 162 | `35221657937639a0…` | ok |
| E10_B | 216 | True | 392 | 216 | `30daa701c22b0f0c…` | ok |
| E10_B | 270 | True | 392 | 270 | `c147c1d1730677df…` | ok |
| E10_B | 324 | True | 392 | 324 | `478b0d3bab2f27cb…` | ok |
| E10_B | 378 | True | 392 | 378 | `fd3d35f2dd15f41e…` | ok |
| E10_B | 432 | True | 392 | 432 | `f7cdaaf12e218f08…` | ok |

All checkpoints 54,108,162,216,270,324,378,432 for both arms passed required-file, adapter safetensors tensor, and trainer_state global_step checks. Checkpoint weights stay under ignored `v6/runs/` and are NOT committed/uploaded.

## 5. Logs and curve data (committed)

- `v6/reports/e10_final_training/e10_a/` and `e10_b/`: `args.json`, `logging.jsonl`, `loss_stats.jsonl`, `final_trainer_state.json` (no model weights).
- `v6/reports/e10_final_training/training_curves.csv`: per-optimizer-step curve data (432 steps/arm; loss, components, contributions, grad norm, LR, token_acc, memory, tail denominator).
- `v6/reports/e10_final_training/step_state_comparison.csv`, `checkpoint_integrity.csv`, `logs/e10_{a,b}_train_stdout.txt`, `training_report.json`, `train_chain_status.txt`.

## 6. Chain status

```text
START 2026-12-24T22:54:57+08:00 E10-A GPU=2
E10_A_DONE 2026-12-24T23:20:09+08:00
ALL_DONE 2026-12-24T23:44:12+08:00
```

## 7. Boundary

Formal training complete for both arms only. No final Clean/Official Test or ChartQAPro Holdout access; no additional seeds; no E10-C; no v4/v5 changes; no model selection by training loss. Model weights are not uploaded.
