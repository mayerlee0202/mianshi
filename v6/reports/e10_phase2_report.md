# E10 phase-2 preparation report

Scope: phase-2 order repair, E9 protocol correction, E10-A/B training/eval entrypoints, E9-432 development baselines, unit tests, and 5-step smoke tests. **No formal E10 training, no final-test/Official-Test/ChartQAPro-Holdout access, and no modification of v4/v5 experiment artifacts.** Human blind-audit fields remain unreviewed/empty.

## 1. Data order / shuffle repair

- Applied one fixed `random.Random(42)` permutation to E10-A/E10-B bodies and both indexes (`v6/scripts/shuffle_e10_data.py`); permutation stored in `v6/manifests/e10_shuffle_permutation.json` (SHA256 `c2475af8ec509a12db60f8e275dfc8288718a0019a3573ee7581c97c091ee903`).
- Task counts remain `974 calculate / 974 lookup / 1500 natural`; max consecutive same task type changed `1500 -> 7`.
- Post-shuffle windows (min/max/mean):
  - 16-window: calculate `0/9/4.51`; lookup `0/9/4.52`; natural `1/12/6.97`.
  - 100-window: calculate `21/34/28.12`; lookup `18/42/28.35`; natural `34/54/43.53`.
- A/B shared fields and calc/lookup parent pairing are invariant; natural content unchanged. Exact hashes and window CSVs are in `v6/reports/e10_order_audit.{json,md}` and `v6/reports/e10_order_windows*.csv`.
- E9 actual order audit: `build_mix.py` already shuffled `mix.jsonl` with seed 42; E9 `args.json` also had `dataset_shuffle=True`, `train_dataloader_shuffle=False`, `seed=42`, `data_seed=42`, `dataloader_num_workers=0`, `dataloader_drop_last=False`. Swift then applied an additional HF `Dataset.shuffle`; exact runtime permutation was not logged. E9 is frozen and was not retrained. E10 trainer explicitly passes `--dataset_shuffle false` and `--train_dataloader_shuffle false` so effective order equals the audited file permutation; this is recorded as a confound.
- `v6/configs/e10_protocol_draft.md`, `v6/reports/e9_data_audit.{json,md}`, and the generated data report now use corrected accounting: 3,448 samples/epoch, 1,724 micro-batches/epoch, 3,448 total micro-batches, 216 optimizer steps/epoch, 432 total optimizer steps, final accumulation group per epoch has 4 micro-batches (tail denominator 4), effective batch 16.

## 2. Loss and training entrypoint

- `v6/scripts/e10_loss.py`: `E10ALoss` reuses unmodified E9 field loss (`v5.field_loss.E9Loss` math) and logs `E10_LOSS_LOG`; `E10BLoss` uses the plan-compatible segment wrapper (`<plan>` tokens in existing answer segment id 2, no new loss weight) and logs plan/evidence/expression/answer token counts, losses, actual contributions, nonfinite flags, call index, accumulation denominator, and scaled/unscaled loss.
- `v6/scripts/train_e10.py`: real Swift `sft_main` entrypoint with E9 hyperparameters, fresh base Qwen3-VL-2B LoRA init, `--dataset_shuffle false`, `--train_dataloader_shuffle false`, arm dataset defaults `v6/data/e10_{a,b}.jsonl`, `smoke` mode defaulting to 5 optimizer steps / 1 epoch, `full` mode defaults to 2 epochs / save every 54 steps. Smoke output/checkpoints stay under ignored `v6/runs/`.
- Unit tests verify E10-A scalar loss equals E9 scalar loss exactly, E10-B natural no-plan behavior matches E9, plan tokens are supervised with finite contribution accounting, contribution sums equal scalar loss, and training args/content are correct.

## 3. Five-step smoke results

Artifacts: `v6/reports/e10_smoke/smoke_report.md`, `smoke_e10_{a,b}.json`, `e10_{a,b}_loss_stats.jsonl`. Checkpoints under `v6/runs/smoke_e10_{a,b}_s42/checkpoint-5` are **not committed**. These are smoke tests, not experiment results.

| item | E10-A | E10-B |
|---|---:|---:|
| optimizer steps | 5 | 5 |
| loss/micro-batch calls | 40 | 40 |
| dataset_shuffle / train_dataloader_shuffle | false / false | false / false |
| nonfinite rows | 0 | 0 |
| max abs(contribution sum - unscaled loss) | 3.01e-07 | 2.73e-07 |
| plan token total | 0 | 258 |
| plan-loss rows | 0 | 34 |
| train_loss | 2.29097 | 2.77403 |
| train_runtime (s) | 17.90 | 18.50 |
| peak memory (GiB) | 14.98 | 15.06 |
| grad norms (steps 1..5) | 8.429, 10.856, 7.107, 6.855, 5.675 | 10.496, 13.256, 8.774, 7.223, 6.132 |

## 4. Evaluation implementation and E9-432 baseline

`v6/scripts/evaluate_e10.py` computes: plan accuracy (explicit plan if present, else implicit expression operator decision), plan–expression consistency, plan-correct-but-execution-error, plan-wrong-but-answer-correct, lookup unnecessary-computation rate, arithmetic operation recall, single-evidence accuracy, empty-expression validity, evidence F1, format validity, structured-answer accuracy (`content_answer_accuracy`), and execution+fallback policy accuracy.

Baselines use frozen `v5/runs/full_e9_s42/checkpoint-432` with fresh E9-432 dev_300/H-lookup Direct/P2 inference; H-full P2 reuses tracked `v5/predictions/e9eval_hfull_p2_e9432/predictions.jsonl`. H-full Direct is missing. Full details: `v6/reports/e10_baseline/summary.{md,json}`.

| metric | dev_300 P2 | H-lookup P2 | H-full P2 |
|---|---:|---:|---:|
| structured_answer_accuracy | 48/300 (0.160) | 28/150 (0.187) | 276/300 (0.920) |
| execution_plus_fallback_accuracy | 47/300 (0.157) | 28/150 (0.187) | 275/300 (0.917) |
| evidence_f1 | — | 0.538 | 0.783 |
| format_validity | 282/300 (0.940) | 150/150 (1.000) | 290/300 (0.967) |
| plan_accuracy | 85/153 (0.556) | 29/150 (0.193) | 298/300 (0.993) |
| lookup_unnecessary_computation_rate | 61/66 (0.924) | 121/150 (0.807) | — |
| arithmetic_operation_recall | — | — | 298/300 (0.993) |
| single_evidence_accuracy | — | 0/150 (0.000) | — |
| empty_expression_validity | 0/66 (0.000) | 0/150 (0.000) | — |

Direct content-answer baselines: dev_300 `228/300 (0.760)`; H-lookup `145/150 (0.967)`. Legacy `run_inference` dev_300 direct stored answer_accuracy `0.613` undercounts non-numeric tagged answers; both stored and recomputed values are preserved. dev_300 task-type labels are unconfirmed rule prelabels; plan accuracy denominator excludes counting/extremum/other_or_uncertain, and no human truth is claimed.

## 5. Tests, audit preservation, and constraints

- Unit tests: 19/19 pass with `/mnt/hdd/lhy/env/chart_focus/bin/python -m unittest discover -s v6/tests -v`; log at `v6/reports/unit_tests.txt`. Data validation all-pass.
- 100-case lookup blind audit and dev_300 annotation files remain unreviewed/unconfirmed; no human labels filled automatically.
- Only development baselines/smoke were run. No E10 formal training, no final/clean test access, no holdout access, no v4/v5 artifact changes. All newly generated files are under `v6/`.
