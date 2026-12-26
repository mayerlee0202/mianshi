# E10 stage-1 evaluation report

Generated: 2026-12-26T23:19:33

Status: **stage1 evaluation complete**. E9-432 historical control, E10-A-432 and E10-B-432 (`step 432`) evaluated on H-lookup (150), H-full (300), dev_300 (300) with Direct, frozen P2, and frozen P3. Direct/P2 primary; P3 supplementary diagnostic. No new training/seeds/E10-C; no Clean Test, Official Test, or ChartQAPro Holdout access.

## Models and inference

- Base: Qwen3-VL-2B-Instruct, bfloat16, SDPA, greedy, max_new_tokens=512, image pixels 16777216/65536, record prompt; same inference config for all models and protocols.
- E9-432 adapter `v5/runs/full_e9_s42/checkpoint-432`; E10-A `v6/runs/full_e10_a_s42/checkpoint-432`; E10-B `v6/runs/full_e10_b_s42/checkpoint-432`.
- Existing E9 predictions reused only after exact data/prompt/decode/config checks for dev300 Direct/P2 and H-lookup Direct/P2; E9 H-full P2 old manifest prompt mismatch -> re-inferred; E9 H-full Direct and all P3 re-inferred. All E10-A/B predictions freshly inferred.

## Overall metrics (primary P2)

| dataset | model | n | Answer Acc | Strict Format | Parse Fail | Expr Valid | Exec Acc | Exec+Fallback | Ev F1 | Unit Acc | Expr Acc | Unnec Arith | Empty Expr | Plan Cov | Plan Acc (all n) | Inferred Acc | Plan-Expr Cons | tokens | latency ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev300 | E9 | 300 | 16.00% | 88.67% | 0.00% | 93.33% | 12.67% | 15.67% | — | 16.33% | — | 92.42% | 0.00% | 0.00% | 0.00% | 20.00% | — | 55.5100 | 3076.2523 |
| dev300 | E10_A | 300 | 49.33% | 83.33% | 0.00% | 94.33% | 24.33% | 46.67% | — | 50.67% | — | 28.79% | 31.82% | 0.00% | 0.00% | 23.00% | — | 52.5333 | 2259.9973 |
| dev300 | E10_B | 300 | 37.67% | 68.67% | 0.00% | 77.00% | 13.67% | 36.67% | — | 39.33% | — | 43.94% | 9.09% | 0.00% | 0.00% | 19.67% | — | 53.4900 | 2279.1713 |
| h_full | E9 | 300 | 92.00% | 96.00% | 0.00% | 99.33% | 88.33% | 91.67% | 0.7883 | 92.33% | 81.33% | — | — | 0.00% | 0.00% | 99.33% | — | 60.9200 | 3288.0869 |
| h_full | E10_A | 300 | 91.33% | 94.00% | 0.33% | 99.00% | 86.67% | 91.33% | 0.7883 | 91.67% | 72.67% | — | — | 0.00% | 0.00% | 99.00% | — | 61.0900 | 2428.1870 |
| h_full | E10_B | 300 | 92.00% | 95.67% | 0.00% | 98.33% | 89.33% | 93.00% | 0.8367 | 92.33% | 73.67% | — | — | 0.00% | 0.00% | 98.33% | — | 61.5400 | 2547.5775 |
| h_lookup | E9 | 150 | 18.67% | 99.33% | 0.00% | 99.33% | 18.00% | 18.67% | 0.5378 | 18.67% | 0.00% | 80.67% | 0.00% | 0.00% | 0.00% | 0.00% | — | 59.6333 | 3676.2604 |
| h_lookup | E10_A | 150 | 92.67% | 92.00% | 0.00% | 94.67% | 28.67% | 92.67% | 0.7111 | 92.67% | 46.00% | 5.33% | 46.00% | 0.00% | 0.00% | 46.00% | — | 47.3667 | 1863.2175 |
| h_lookup | E10_B | 150 | 85.33% | 51.33% | 0.00% | 51.33% | 6.67% | 85.33% | 0.7778 | 86.00% | 4.67% | 12.67% | 4.67% | 0.00% | 0.00% | 4.67% | — | 46.1333 | 1812.3889 |

## All-protocol Answer Accuracy / Execution+Fallback

| dataset | model | Direct Answer | P2 Answer | P3 Answer | P2 Exec+FB | P3 Exec+FB |
|---|---|---:|---:|---:|---:|---:|
| dev300 | E9 | 76.00% | 16.00% | 59.00% | 15.67% | 59.00% |
| dev300 | E10_A | 77.67% | 49.33% | 56.00% | 46.67% | 56.00% |
| dev300 | E10_B | 76.33% | 37.67% | 69.33% | 36.67% | 69.33% |
| h_full | E9 | 90.67% | 92.00% | 50.00% | 91.67% | 50.00% |
| h_full | E10_A | 90.67% | 91.33% | 28.00% | 91.33% | 28.00% |
| h_full | E10_B | 93.00% | 92.00% | 47.33% | 93.00% | 47.33% |
| h_lookup | E9 | 96.67% | 18.67% | 96.00% | 18.67% | 96.00% |
| h_lookup | E10_A | 97.33% | 92.67% | 96.00% | 92.67% | 96.00% |
| h_lookup | E10_B | 98.00% | 85.33% | 95.33% | 85.33% | 95.33% |

## Paired comparisons (Answer Accuracy, P2; H-full CI clustered by parent_chart_id)

| comparison | dataset | corrected | degraded | both correct | both wrong | acc old | acc new | diff | 95% CI | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| E9->E10-A | dev300 | 105 | 5 | 43 | 147 | 16.00% | 49.33% | 33.33% | [27.67%, 39.00%] | 1.978e-25 |
| E9->E10-A | h_full | 5 | 7 | 269 | 19 | 92.00% | 91.33% | -0.67% | [-3.33%, 1.67%] | 0.7744 |
| E9->E10-A | h_lookup | 111 | 0 | 28 | 11 | 18.67% | 92.67% | 74.00% | [66.67%, 80.67%] | 7.704e-34 |
| E10-A->E10-B | dev300 | 20 | 55 | 93 | 132 | 49.33% | 37.67% | -11.67% | [-17.33%, -6.00%] | 6.495e-05 |
| E10-A->E10-B | h_full | 8 | 6 | 268 | 18 | 91.33% | 92.00% | 0.67% | [-2.00%, 3.33%] | 0.7905 |
| E10-A->E10-B | h_lookup | 4 | 15 | 124 | 7 | 92.67% | 85.33% | -7.33% | [-13.33%, -2.00%] | 0.01921 |

## dev_300 task breakdown (P2 Answer Acc / Strict Format / Parse Fail / Unnec Arith / Empty Expr / Plan Acc all n)

| slice | model | n | Answer Acc | Strict Fmt | Parse Fail | Unnec Arith | Empty Expr | Plan Acc | Inferred Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | E9 | 300 | 16.00% | 88.67% | 0.00% | 92.42% | 0.00% | 0.00% | 20.00% |
| overall | E10_A | 300 | 49.33% | 83.33% | 0.00% | 28.79% | 31.82% | 0.00% | 23.00% |
| overall | E10_B | 300 | 37.67% | 68.67% | 0.00% | 43.94% | 9.09% | 0.00% | 19.67% |
| rule:lookup | E9 | 66 | 6.06% | 93.94% | 0.00% | 92.42% | 0.00% | 0.00% | 0.00% |
| rule:lookup | E10_A | 66 | 54.55% | 77.27% | 0.00% | 28.79% | 31.82% | 0.00% | 31.82% |
| rule:lookup | E10_B | 66 | 34.85% | 54.55% | 0.00% | 43.94% | 9.09% | 0.00% | 9.09% |
| rule:arithmetic | E9 | 66 | 27.27% | 86.36% | 0.00% | — | — | 0.00% | 90.91% |
| rule:arithmetic | E10_A | 66 | 51.52% | 78.79% | 0.00% | — | — | 0.00% | 72.73% |
| rule:arithmetic | E10_B | 66 | 53.03% | 81.82% | 0.00% | — | — | 0.00% | 80.30% |
| rule:comparison | E9 | 21 | 28.57% | 85.71% | 0.00% | — | — | 0.00% | 0.00% |
| rule:comparison | E10_A | 21 | 47.62% | 85.71% | 0.00% | — | — | 0.00% | 0.00% |
| rule:comparison | E10_B | 21 | 38.10% | 76.19% | 0.00% | — | — | 0.00% | 0.00% |
| rule:counting | E9 | 15 | 6.67% | 66.67% | 0.00% | — | — | 0.00% | 0.00% |
| rule:counting | E10_A | 15 | 6.67% | 73.33% | 0.00% | — | — | 0.00% | 0.00% |
| rule:counting | E10_B | 15 | 6.67% | 80.00% | 0.00% | — | — | 0.00% | 0.00% |
| rule:extremum | E9 | 39 | 17.95% | 79.49% | 0.00% | — | — | 0.00% | 0.00% |
| rule:extremum | E10_A | 39 | 30.77% | 92.31% | 0.00% | — | — | 0.00% | 0.00% |
| rule:extremum | E10_B | 39 | 17.95% | 66.67% | 0.00% | — | — | 0.00% | 0.00% |
| rule:other_or_uncertain | E9 | 93 | 12.90% | 94.62% | 0.00% | — | — | 0.00% | 0.00% |
| rule:other_or_uncertain | E10_A | 93 | 59.14% | 88.17% | 0.00% | — | — | 0.00% | 0.00% |
| rule:other_or_uncertain | E10_B | 93 | 41.94% | 66.67% | 0.00% | — | — | 0.00% | 0.00% |
| ai_binary:lookup | E9 | 157 | 9.55% | 94.90% | 0.00% | 91.72% | 0.00% | 0.00% | 0.00% |
| ai_binary:lookup | E10_A | 157 | 64.97% | 83.44% | 0.00% | 24.84% | 27.39% | 0.00% | 27.39% |
| ai_binary:lookup | E10_B | 157 | 44.59% | 61.15% | 0.00% | 45.86% | 8.28% | 0.00% | 8.28% |
| ai_binary:calculate | E9 | 41 | 53.66% | 87.80% | 0.00% | — | — | 0.00% | 92.68% |
| ai_binary:calculate | E10_A | 41 | 68.29% | 73.17% | 0.00% | — | — | 0.00% | 100.00% |
| ai_binary:calculate | E10_B | 41 | 63.41% | 92.68% | 0.00% | — | — | 0.00% | 100.00% |
| ai_binary:all_198 | E9 | 198 | 18.69% | 93.43% | 0.00% | 91.72% | 0.00% | 0.00% | 19.19% |
| ai_binary:all_198 | E10_A | 198 | 65.66% | 81.31% | 0.00% | 24.84% | 27.39% | 0.00% | 42.42% |
| ai_binary:all_198 | E10_B | 198 | 48.48% | 67.68% | 0.00% | 45.86% | 8.28% | 0.00% | 27.27% |

## Supplementary P3 planning-diagnostic summary

P3 is supplementary; Direct and P2 remain primary comparison protocols. P3 requires an explicit valid Plan tag and uses the same frozen prompt for E9/E10-A/E10-B.

| dataset | model | n | Answer Acc | Strict Format | Parse Fail | Expr Valid | Ev F1 | Plan Cov | Plan Acc (all n) | Plan-Expr Cons | Inferred Acc | Unused tokens(avg) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h_full | E9 | 300 | 50.00% | 1.00% | 3.67% | 1.67% | 0.000 | 100.00% | 0.33% | 0.33% | 1.67% | 48.133 |
| h_full | E10_A | 300 | 28.00% | 0.67% | 45.33% | 18.67% | 0.007 | 100.00% | 2.00% | 17.67% | 2.67% | 23.467 |
| h_full | E10_B | 300 | 47.33% | 0.67% | 4.00% | 16.00% | 0.003 | 100.00% | 0.00% | 13.00% | 2.67% | 57.083 |
| h_lookup | E9 | 150 | 96.00% | 0.00% | 0.67% | 1.33% | 0.000 | 100.00% | 100.00% | 0.00% | 0.00% | 39.147 |
| h_lookup | E10_A | 150 | 96.00% | 0.00% | 0.00% | 19.33% | 0.000 | 100.00% | 100.00% | 18.67% | 18.67% | 21.700 |
| h_lookup | E10_B | 150 | 95.33% | 1.33% | 0.00% | 8.00% | 0.000 | 100.00% | 100.00% | 1.33% | 1.33% | 36.193 |
| dev300 | E9 | 300 | 59.00% | 6.67% | 1.67% | 13.67% | — | 100.00% | 22.67% | 0.67% | 2.33% | 44.303 |
| dev300 | E10_A | 300 | 56.00% | 1.67% | 27.33% | 40.67% | — | 100.00% | 22.67% | 38.67% | 5.67% | 22.417 |
| dev300 | E10_B | 300 | 69.33% | 0.00% | 4.00% | 63.33% | — | 100.00% | 22.00% | 27.67% | 3.00% | 25.593 |

P3 format compliance is very low for all three models because they frequently omit/merge Evidence tags or put non-expression text in Expression; P3 answer/execution-fallback accuracy is reported separately and is not treated as a primary comparison. E10-B does emit valid Plan tags at high coverage under P3 (explicit Plan coverage 100%), but frequently fails Evidence/Expression formatting and execution; exact paired P3 answer counts are in `paired_comparison.csv` (e.g. H-full E10-A→E10-B +19.3pp, p=1.86e-7; dev300 +13.3pp, p=1.62e-7).

## Direct primary summary

| dataset | model | Answer Acc | Parse Fail | Unit Acc | avg tokens | avg latency ms |
|---|---|---:|---:|---:|---:|---:|
| h_full | E9 | 90.67% | 0.00% | 90.67% | 53.200 | 2930.708 |
| h_full | E10_A | 90.67% | 0.33% | 90.67% | 58.333 | 2435.571 |
| h_full | E10_B | 93.00% | 0.00% | 93.00% | 67.003 | 2815.922 |
| h_lookup | E9 | 96.67% | 0.00% | 96.67% | 10.467 | 1121.869 |
| h_lookup | E10_A | 97.33% | 0.00% | 97.33% | 34.993 | 1391.634 |
| h_lookup | E10_B | 98.00% | 0.00% | 98.00% | 44.447 | 1902.565 |
| dev300 | E9 | 76.00% | 0.00% | 76.00% | 10.840 | 1054.514 |
| dev300 | E10_A | 77.67% | 0.00% | 77.67% | 10.390 | 521.627 |
| dev300 | E10_B | 76.33% | 0.00% | 76.33% | 10.770 | 542.561 |

## Focus analyses (numeric, primary P2 unless noted)

1. **Over-computation mitigation.** On H-lookup P2, unnecessary arithmetic drops from E9 **80.67%** to E10-A **5.33%** and E10-B **12.67%**; empty Expression rises from 0.00% to 46.00% / 4.67%. H-lookup Answer Accuracy rises E9 18.67% → E10-A 92.67% → E10-B 85.33%. On dev300 lookup-prelabel slice, unnecessary arithmetic 92.42% → 28.79% / 43.94% and answer accuracy 6.06% → 54.55% / 34.85%. E10-A mitigates over-computation most; E10-B partially re-introduces it.
2. **Arithmetic retention.** H-full P2 Answer Accuracy: E9 92.00%, E10-A 91.33%, E10-B 92.00%; paired E9→E10-A diff **-0.67%** (95% cluster CI [-3.33%, 1.67%], McNemar p=0.7744; corrected 5, degraded 7) and E10-A→E10-B diff **0.67%** (CI [-2.00%, 3.33%], p=0.7905; corrected 8, degraded 6); no statistically significant arithmetic degradation on H-full.
3. **Explicit Plan benefit.** P2 explicit Plan coverage is 0 for E9/E10-A/E10-B on all datasets (E10-B plan-prefix training did not induce explicit Plan tags under P2); E10-A→E10-B P2 Answer Accuracy changes H-full 0.67%, H-lookup **-7.33%** (CI [-13.33%, -2.00%], p=0.01921), dev300 **-11.67%** (CI [-17.33%, -6.00%], p=6.495e-05). Under P3, Plan coverage is 100% for all models but format validity/execution is poor; E10-B P3 H-lookup Plan Accuracy is 100% yet Evidence is wrong on 150/150 plan-correct gold-evidence rows. Explicit Plan does not add a proven accuracy benefit over E10-A; E10-A is superior on primary P2 natural/lookup tasks.
4. **Synthetic→natural transfer.** H-lookup P2 E9→E10-A improves **+74.00%** (corrected 111, degraded 0, p=7.704e-34); dev300 full E9→E10-A improves **+33.33%** (corrected 105, degraded 5); dev300 lookup slice E9 6.06%→E10-A 54.55%, arithmetic slice 27.27%→51.52%, other_tasks_and_uncertain 15.48%→46.43%. On AI-reviewed exploratory subsets (unconfirmed): 157 lookup E9 9.55%→E10-A 64.97% (diff +55.41%; CI [47.13%, 63.06%]); 41 calculate 53.66%→68.29% (diff +14.63%, p=0.03125). Gains transfer strongly to natural lookup/other slices; H-full remains near ceiling with no significant change.
5. **Evidence correct but answer wrong (P2, conditional on Evidence F1==1).** H-full: E9 3.03% (7/231), E10-A 3.03% (7/231), E10-B 4.10% (10/244). H-lookup: E9 —, E10-A 0.00%, E10-B 1.00%.
6. **Plan correct but Evidence wrong (P2 and P3).** P2 has zero explicit Plans, so conditional metric is N/A. In P3 (supplementary), H-lookup plan-correct rows with gold evidence have Evidence wrong rate E9 **100.00%** (150/150), E10-A **100.00%** (150/150), E10-B **100.00%** (150/150). H-full P3 E9 100.00% (1/1), E10-A 100.00% (6/6); E10-B has 0 plan-correct gold-evidence rows. P3 explicit Plan success therefore does not imply Evidence correctness.

## Independent recomputation

- `v6/scripts/verify_e10_stage1_eval.py` independently rescored all raw predictions via frozen `chart_eval`, `execution_policy`, and expression/plan parsers, then recomputed every metric and task/paired count. Result: **all_pass=True**, **1084 checks**, **6750 total prediction rows (6750 expected)**, **27 metric rows**, **135 task-breakdown rows**, **66 paired rows**, failed_checks=0, errors=0.
- Counts/duplicates/missing: all 27 model×dataset×protocol prediction files have exact expected IDs, no duplicates, and no missing/extra IDs; H-lookup 150, H-full 300, dev300 300 each; 3 models × 3 protocols = 6750 rows.
- Inference config: all 27 combos validated identical decoding/config (`max_new_tokens=512`, greedy do_sample=false, SDPA, image pixels 16777216/65536, record_prompt=true); E9 reuse validated for 4 combos only; all run_config hashes are in `evaluation_manifest.json`. Unit tests `True`; smoke predictions errors 0 across E9/E10-A/E10-B.

## Artifacts

- `evaluation_manifest.json`, `metrics.csv`, `task_breakdown.csv`, `paired_comparison.csv`, `error_analysis.csv`, `independent_recheck.json`, `evaluation_report.md`.
- `predictions/{E9,E10_A,E10_B}/{dataset}_{direct,p2,p3}.jsonl`: all 27 raw-output + parsed/scored per-item files (6750 rows total).
- `manifests/`: combined and per-dataset frozen Direct/P2/P3 manifests; `logs/`: inference jobs/status/stdout; `smoke/`: preflight smoke outputs; `unit_tests.txt`.

## Boundary

Stage-1 evaluation complete and stopped here. No follow-up training, checkpoint selection, extra seeds, E10-C, Clean Test/Official Test, or ChartQAPro Holdout access was performed. E9 was not retrained; training data/config and historical v4/v5 artifacts were not modified.
