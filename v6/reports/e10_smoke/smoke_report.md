# E10-A / E10-B 5-step smoke test

Status: smoke only; **no formal E10 training was started**. Both arms ran 5 optimizer steps on a real Qwen3-VL-2B LoRA model with the production E10 loss wrappers.

| check | E10-A | E10-B |
|---|---:|---:|
| loss_type | `v10_e10_a` | `v10_e10_b` |
| optimizer steps completed | 5 | 5 |
| loss calls (micro-batches) | 40 | 40 |
| dataset_shuffle / train_dataloader_shuffle | False / False | False / False |
| gradient accumulation denominator | [8] | [8] |
| nonfinite loss rows | 0 | 0 |
| max |contribution_sum - unscaled loss| | 3.008e-07 | 2.725e-07 |
| plan token count total | 0 | 258 |
| plan loss rows | 0 | 34 |
| train_loss | 2.290972948074341 | 2.774032735824585 |
| train_runtime (s) | 17.8993 | 18.4951 |
| peak memory (GiB) | 14.98 | 15.06 |
| saved checkpoint | checkpoint-5 (ignored, not committed) | checkpoint-5 (ignored, not committed) |

Per-step trainer log (A/B):

- E10-A: step 1 loss=2.5836 grad_norm=8.4291; step 2 loss=2.6677 grad_norm=10.8565; step 3 loss=2.2570 grad_norm=7.1069; step 4 loss=1.9605 grad_norm=6.8549; step 5 loss=1.9861 grad_norm=5.6752
- E10-B: step 1 loss=3.2060 grad_norm=10.4957; step 2 loss=3.3044 grad_norm=13.2562; step 3 loss=2.6457 grad_norm=8.7741; step 4 loss=2.3352 grad_norm=7.2227; step 5 loss=2.3790 grad_norm=6.1324

Smoke artifacts: `v6/reports/e10_smoke/smoke_e10_{a,b}.json` and `v6/reports/e10_smoke/e10_{a,b}_loss_stats.jsonl`. Checkpoints stay under ignored `v6/runs/`.
