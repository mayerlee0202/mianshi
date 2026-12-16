# D6.4 Final Evaluation Report

Status: completed using the frozen protocol at `v5/d6/d64_protocol.json` and frozen template `v5/reports/d6/d64/report_template.md`. No retraining, checkpoint change, prompt tuning, or test-set threshold tuning was performed.

## 1. Provenance and verification

- Protocol SHA256: `2df26896bf9562e3e1cd340285f40cb00fe248d173a8e68aae3684301c7bed58`
- Freeze manifest SHA256: `3ec671b818fd08447f0659bd68743a45d08d29e540a10f235b53118f0f64e31d`
- Policy: `v5_d63_execution_policy_v2` SHA256 `be1fdf9744250890087081a4b7b8af3b72cc1583db53d4143297fa1d451dc3f3`
- Preflight all pass: `True`
- Dataset sizes: Official `2500`, Clean `2471` (exact Official subset), ChartQAPro Holdout `300`
- Holdout image isolation: unique images `300`, train SHA256 overlap `0`, historical ChartQAPro eval overlap `0`
- Inference integrity: `{'official_and_holdout_raw_predictions': 28000, 'expected_official_plus_holdout': 28000, 'clean_reused_from_official': True, 'clean_n': 2471, 'all_ids_validated': True, 'all_prompts_validated': True}`

### Models

| key | label | frozen adapter / base |
|---|---|---|
| E0 | E0 | `base Qwen3-VL-2B-Instruct` |
| E7 | E7-150 | `v4/runs/full_E7_s42/checkpoint-150` |
| Mix | Mix-432 | `v5/runs/full_mix_s42/checkpoint-432` |
| E8 | E8-432 | `v5/runs/full_e8_s42/checkpoint-432` |
| E9 | E9-432 | `v5/runs/full_e9_s42/checkpoint-432` |

## 2. Protocol definitions

- **Direct**: native direct QA prompt for ChartQA; official ChartQAPro prompt plus paragraph block for Holdout. Scored with frozen answer extraction.
- **Structured Answer**: P2 prompt output; score the model's `<answer>` directly without expression execution.
- **Structured Execution + Fallback**: same P2 predictions; frozen D6.3 v2 safe execution over model evidence/expression; direct fallback on failure; `no_answer` if absent; all outputs retained in denominators.

## 3. Primary results

### ChartQA Clean Test (n=2471)

| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |
|---|---:|---:|---:|---:|
| E0 | 59.98% (1482/2471) | 53.95% (1333/2471) | 53.95% (1333/2471) | -6.03 pp [-8.09, -3.93] |
| E7-150 | 63.90% (1579/2471) | 37.19% (919/2471) | 37.11% (917/2471) | -26.79 pp [-29.10, -24.44] |
| Mix-432 | 80.41% (1987/2471) | 16.39% (405/2471) | 16.03% (396/2471) | -64.39 pp [-66.45, -62.24] |
| E8-432 | 80.41% (1987/2471) | 11.33% (280/2471) | 11.29% (279/2471) | -69.12 pp [-71.15, -66.98] |
| E9-432 | 80.49% (1989/2471) | 19.51% (482/2471) | 19.22% (475/2471) | -61.27 pp [-63.33, -59.09] |

Group breakdown (score; n):

| model | protocol | Human | Augmented |
|---|---|---:|---:|
| E0 | direct | 41.00% (1234) | 78.90% (1237) |
| E0 | structured_answer | 36.39% (1234) | 71.46% (1237) |
| E0 | structured_execution | 36.39% (1234) | 71.46% (1237) |
| E7-150 | direct | 51.30% (1234) | 76.48% (1237) |
| E7-150 | structured_answer | 29.09% (1234) | 45.27% (1237) |
| E7-150 | structured_execution | 29.01% (1234) | 45.19% (1237) |
| Mix-432 | direct | 67.50% (1234) | 93.29% (1237) |
| Mix-432 | structured_answer | 21.56% (1234) | 11.24% (1237) |
| Mix-432 | structured_execution | 21.15% (1234) | 10.91% (1237) |
| E8-432 | direct | 67.67% (1234) | 93.13% (1237) |
| E8-432 | structured_answer | 19.77% (1234) | 2.91% (1237) |
| E8-432 | structured_execution | 19.77% (1234) | 2.83% (1237) |
| E9-432 | direct | 67.99% (1234) | 92.97% (1237) |
| E9-432 | structured_answer | 26.82% (1234) | 12.21% (1237) |
| E9-432 | structured_execution | 26.42% (1234) | 12.05% (1237) |

### ChartQA Official Test (n=2500)

| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |
|---|---:|---:|---:|---:|
| E0 | 59.92% (1498/2500) | 53.88% (1347/2500) | 53.88% (1347/2500) | -6.04 pp [-8.16, -4.00] |
| E7-150 | 63.56% (1589/2500) | 37.00% (925/2500) | 36.96% (924/2500) | -26.60 pp [-28.76, -24.56] |
| Mix-432 | 80.36% (2009/2500) | 16.28% (407/2500) | 15.92% (398/2500) | -64.44 pp [-66.32, -62.28] |
| E8-432 | 80.32% (2008/2500) | 11.24% (281/2500) | 11.24% (281/2500) | -69.08 pp [-70.96, -67.08] |
| E9-432 | 80.44% (2011/2500) | 19.44% (486/2500) | 19.16% (479/2500) | -61.28 pp [-63.56, -59.24] |

Group breakdown (score; n):

| model | protocol | Human | Augmented |
|---|---|---:|---:|
| E0 | direct | 41.28% (1250) | 78.56% (1250) |
| E0 | structured_answer | 36.40% (1250) | 71.36% (1250) |
| E0 | structured_execution | 36.40% (1250) | 71.36% (1250) |
| E7-150 | direct | 51.04% (1250) | 76.08% (1250) |
| E7-150 | structured_answer | 29.04% (1250) | 44.96% (1250) |
| E7-150 | structured_execution | 29.04% (1250) | 44.88% (1250) |
| Mix-432 | direct | 67.44% (1250) | 93.28% (1250) |
| Mix-432 | structured_answer | 21.44% (1250) | 11.12% (1250) |
| Mix-432 | structured_execution | 21.04% (1250) | 10.80% (1250) |
| E8-432 | direct | 67.52% (1250) | 93.12% (1250) |
| E8-432 | structured_answer | 19.60% (1250) | 2.88% (1250) |
| E8-432 | structured_execution | 19.68% (1250) | 2.80% (1250) |
| E9-432 | direct | 67.92% (1250) | 92.96% (1250) |
| E9-432 | structured_answer | 26.64% (1250) | 12.24% (1250) |
| E9-432 | structured_execution | 26.24% (1250) | 12.08% (1250) |

### ChartQAPro Holdout (n=300)

| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |
|---|---:|---:|---:|---:|
| E0 | 21.46% | 9.11% | 8.77% | -12.68 pp [-17.77, -7.74] |
| E7-150 | 18.85% | 6.93% | 9.27% | -9.58 pp [-14.97, -4.05] |
| Mix-432 | 20.19% | 5.13% | 6.47% | -13.72 pp [-18.77, -8.69] |
| E8-432 | 19.55% | 4.39% | 7.06% | -12.48 pp [-17.19, -7.10] |
| E9-432 | 19.90% | 3.93% | 6.60% | -13.30 pp [-18.20, -8.08] |

Question-type breakdown (official score; n):

| model | protocol | Conversational | Fact Checking | Factoid | Hypothetical | Multi Choice |
|---|---|---:|---:|---:|---:|---:|
| E0 | direct | 21.71% | 47.37% | 15.21% | 28.57% | 21.21% |
| E0 | structured_answer | 7.32% | 2.63% | 10.63% | 27.38% | 3.03% |
| E0 | structured_execution | 7.32% | 2.63% | 10.63% | 27.38% | 0.00% |
| E7-150 | direct | 16.07% | 42.11% | 12.99% | 31.07% | 21.21% |
| E7-150 | structured_answer | 2.44% | 2.63% | 9.20% | 20.00% | 0.00% |
| E7-150 | structured_execution | 4.88% | 2.63% | 12.64% | 20.00% | 0.00% |
| Mix-432 | direct | 21.91% | 36.84% | 14.93% | 32.86% | 21.21% |
| Mix-432 | structured_answer | 2.44% | 0.00% | 7.13% | 7.14% | 3.03% |
| Mix-432 | structured_execution | 4.88% | 0.00% | 10.00% | 0.00% | 0.00% |
| E8-432 | direct | 14.77% | 39.47% | 15.79% | 36.43% | 15.15% |
| E8-432 | structured_answer | 2.44% | 0.00% | 5.97% | 12.86% | 0.00% |
| E8-432 | structured_execution | 7.32% | 0.00% | 9.42% | 12.86% | 0.00% |
| E9-432 | direct | 17.38% | 39.47% | 15.36% | 34.64% | 18.18% |
| E9-432 | structured_answer | 2.44% | 0.00% | 5.63% | 7.14% | 0.00% |
| E9-432 | structured_execution | 7.32% | 0.00% | 9.08% | 7.14% | 0.00% |

## 4. Three required questions

### Q1. Compared with original Qwen3-VL-2B, does the method improve real chart QA?

- clean / E7-150 / direct vs E0: +3.93 pp [+1.94, +5.91] (E0 59.98%, model 63.90%)
- clean / E7-150 / structured_answer vs E0: -16.75 pp [-18.86, -14.81] (E0 53.95%, model 37.19%)
- clean / E7-150 / structured_execution vs E0: -16.84 pp [-18.94, -14.85] (E0 53.95%, model 37.11%)
- clean / Mix-432 / direct vs E0: +20.44 pp [+18.74, +22.18] (E0 59.98%, model 80.41%)
- clean / Mix-432 / structured_answer vs E0: -37.56 pp [-39.74, -35.41] (E0 53.95%, model 16.39%)
- clean / Mix-432 / structured_execution vs E0: -37.92 pp [-40.19, -35.77] (E0 53.95%, model 16.03%)
- clean / E8-432 / direct vs E0: +20.44 pp [+18.78, +22.10] (E0 59.98%, model 80.41%)
- clean / E8-432 / structured_answer vs E0: -42.61 pp [-44.92, -40.39] (E0 53.95%, model 11.33%)
- clean / E8-432 / structured_execution vs E0: -42.65 pp [-45.04, -40.47] (E0 53.95%, model 11.29%)
- clean / E9-432 / direct vs E0: +20.52 pp [+18.86, +22.26] (E0 59.98%, model 80.49%)
- clean / E9-432 / structured_answer vs E0: -34.44 pp [-36.75, -32.38] (E0 53.95%, model 19.51%)
- clean / E9-432 / structured_execution vs E0: -34.72 pp [-37.07, -32.66] (E0 53.95%, model 19.22%)
- official / E7-150 / direct vs E0: +3.64 pp [+1.52, +5.60] (E0 59.92%, model 63.56%)
- official / E7-150 / structured_answer vs E0: -16.88 pp [-19.08, -14.84] (E0 53.88%, model 37.00%)
- official / E7-150 / structured_execution vs E0: -16.92 pp [-19.08, -14.88] (E0 53.88%, model 36.96%)
- official / Mix-432 / direct vs E0: +20.44 pp [+18.64, +22.16] (E0 59.92%, model 80.36%)
- official / Mix-432 / structured_answer vs E0: -37.60 pp [-39.80, -35.48] (E0 53.88%, model 16.28%)
- official / Mix-432 / structured_execution vs E0: -37.96 pp [-40.08, -35.92] (E0 53.88%, model 15.92%)
- official / E8-432 / direct vs E0: +20.40 pp [+18.68, +22.16] (E0 59.92%, model 80.32%)
- official / E8-432 / structured_answer vs E0: -42.64 pp [-44.80, -40.68] (E0 53.88%, model 11.24%)
- official / E8-432 / structured_execution vs E0: -42.64 pp [-44.76, -40.64] (E0 53.88%, model 11.24%)
- official / E9-432 / direct vs E0: +20.52 pp [+18.68, +22.24] (E0 59.92%, model 80.44%)
- official / E9-432 / structured_answer vs E0: -34.44 pp [-36.64, -32.32] (E0 53.88%, model 19.44%)
- official / E9-432 / structured_execution vs E0: -34.72 pp [-36.96, -32.60] (E0 53.88%, model 19.16%)
- chartqapro_holdout / E7-150 / direct vs E0: -2.61 pp [-5.92, +1.04] (E0 21.46%, model 18.85%)
- chartqapro_holdout / E7-150 / structured_answer vs E0: -2.17 pp [-5.79, +1.43] (E0 9.11%, model 6.93%)
- chartqapro_holdout / E7-150 / structured_execution vs E0: +0.49 pp [-2.79, +3.76] (E0 8.77%, model 9.27%)
- chartqapro_holdout / Mix-432 / direct vs E0: -1.27 pp [-4.51, +1.96] (E0 21.46%, model 20.19%)
- chartqapro_holdout / Mix-432 / structured_answer vs E0: -3.97 pp [-7.63, -0.41] (E0 9.11%, model 5.13%)
- chartqapro_holdout / Mix-432 / structured_execution vs E0: -2.31 pp [-5.68, +0.92] (E0 8.77%, model 6.47%)
- chartqapro_holdout / E8-432 / direct vs E0: -1.91 pp [-4.95, +1.21] (E0 21.46%, model 19.55%)
- chartqapro_holdout / E8-432 / structured_answer vs E0: -4.71 pp [-8.18, -1.41] (E0 9.11%, model 4.39%)
- chartqapro_holdout / E8-432 / structured_execution vs E0: -1.71 pp [-5.18, +1.54] (E0 8.77%, model 7.06%)
- chartqapro_holdout / E9-432 / direct vs E0: -1.56 pp [-4.52, +1.43] (E0 21.46%, model 19.90%)
- chartqapro_holdout / E9-432 / structured_answer vs E0: -5.17 pp [-9.12, -1.45] (E0 9.11%, model 3.93%)
- chartqapro_holdout / E9-432 / structured_execution vs E0: -2.17 pp [-5.62, +1.00] (E0 8.77%, model 6.60%)

All deltas above include negative or confidence intervals crossing zero; no claim is made where the interval does not support a positive gain.

### Q2. Compared with ordinary LoRA and mixed-training baselines, can E9 preserve general QA while improving structured reasoning?

- clean / E9 vs E7-150 / direct: +16.59 pp [+14.81, +18.54]
- clean / E9 vs E7-150 / structured_answer: -17.69 pp [-19.87, -15.66]
- clean / E9 vs E7-150 / structured_execution: -17.89 pp [-20.03, -15.82]
- clean / E9 vs Mix-432 / direct: +0.08 pp [-0.57, +0.73]
- clean / E9 vs Mix-432 / structured_answer: +3.12 pp [+1.62, +4.49]
- clean / E9 vs Mix-432 / structured_execution: +3.20 pp [+1.70, +4.57]
- clean / E9 vs E8-432 / direct: +0.08 pp [-0.40, +0.53]
- clean / E9 vs E8-432 / structured_answer: +8.17 pp [+6.88, +9.39]
- clean / E9 vs E8-432 / structured_execution: +7.93 pp [+6.64, +9.15]
- official / E9 vs E7-150 / direct: +16.88 pp [+15.08, +18.72]
- official / E9 vs E7-150 / structured_answer: -17.56 pp [-19.44, -15.48]
- official / E9 vs E7-150 / structured_execution: -17.80 pp [-19.72, -15.72]
- official / E9 vs Mix-432 / direct: +0.08 pp [-0.60, +0.72]
- official / E9 vs Mix-432 / structured_answer: +3.16 pp [+1.64, +4.60]
- official / E9 vs Mix-432 / structured_execution: +3.24 pp [+1.80, +4.60]
- official / E9 vs E8-432 / direct: +0.12 pp [-0.36, +0.60]
- official / E9 vs E8-432 / structured_answer: +8.20 pp [+6.92, +9.44]
- official / E9 vs E8-432 / structured_execution: +7.92 pp [+6.68, +9.08]
- chartqapro_holdout / E9 vs E7-150 / direct: +1.06 pp [-2.24, +4.21]
- chartqapro_holdout / E9 vs E7-150 / structured_answer: -3.00 pp [-5.60, -0.60]
- chartqapro_holdout / E9 vs E7-150 / structured_execution: -2.67 pp [-5.13, -0.33]
- chartqapro_holdout / E9 vs Mix-432 / direct: -0.29 pp [-2.45, +1.64]
- chartqapro_holdout / E9 vs Mix-432 / structured_answer: -1.20 pp [-3.40, +0.87]
- chartqapro_holdout / E9 vs Mix-432 / structured_execution: +0.13 pp [-1.60, +2.00]
- chartqapro_holdout / E9 vs E8-432 / direct: +0.36 pp [-1.17, +1.80]
- chartqapro_holdout / E9 vs E8-432 / structured_answer: -0.46 pp [-2.20, +1.34]
- chartqapro_holdout / E9 vs E8-432 / structured_execution: -0.46 pp [-1.91, +1.01]

### Q3. Does the improvement transfer to unseen ChartQAPro Holdout?

- Holdout E0 / direct: 21.46% (full-credit 58/300)
- Holdout E0 / structured_answer: 9.11% (full-credit 24/300)
- Holdout E0 / structured_execution: 8.77% (full-credit 23/300)
- Holdout E7-150 / direct: 18.85% (full-credit 48/300)
- Holdout E7-150 / structured_answer: 6.93% (full-credit 20/300)
- Holdout E7-150 / structured_execution: 9.27% (full-credit 27/300)
- Holdout Mix-432 / direct: 20.19% (full-credit 53/300)
- Holdout Mix-432 / structured_answer: 5.13% (full-credit 14/300)
- Holdout Mix-432 / structured_execution: 6.47% (full-credit 18/300)
- Holdout E8-432 / direct: 19.55% (full-credit 49/300)
- Holdout E8-432 / structured_answer: 4.39% (full-credit 11/300)
- Holdout E8-432 / structured_execution: 7.06% (full-credit 19/300)
- Holdout E9-432 / direct: 19.90% (full-credit 49/300)
- Holdout E9-432 / structured_answer: 3.93% (full-credit 11/300)
- Holdout E9-432 / structured_execution: 6.60% (full-credit 19/300)

## 5. Execution, format, efficiency, and failure diagnostics

| dataset | model | protocol | Format valid | Exec coverage | Fallback | No answer | Corrected vs Direct | Degraded vs Direct | Truncated | Latency mean/p95 ms | Output tokens mean/p95 | Peak alloc GB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | E0 | direct | — | — | — | — | — | — | 1.13% | 2078.4/10421.5 | 60.5/303.5 | 4.37 |
| clean | E0 | structured_answer | 12.38% | — | — | — | 271/2471 | 420/2471 | 9.07% | 3952.7/12297.3 | 165.3/512.0 | 4.59 |
| clean | E0 | structured_execution | 12.38% | 0.00% | 90.98% | 9.02% | 271/2471 | 420/2471 | 9.07% | 3952.7/12297.3 | 165.3/512.0 | 4.59 |
| clean | E7-150 | direct | — | — | — | — | — | — | 4.25% | 4223.2/13070.1 | 90.7/279.5 | 4.33 |
| clean | E7-150 | structured_answer | 95.83% | — | — | — | 131/2471 | 791/2471 | 0.61% | 2712.8/3630.7 | 63.0/85.0 | 4.73 |
| clean | E7-150 | structured_execution | 95.83% | 48.28% | 50.83% | 0.89% | 134/2471 | 796/2471 | 0.61% | 2712.8/3630.7 | 63.0/85.0 | 4.73 |
| clean | Mix-432 | direct | — | — | — | — | — | — | 0.04% | 521.1/690.6 | 10.8/13.0 | 4.71 |
| clean | Mix-432 | structured_answer | 84.38% | — | — | — | 73/2471 | 1655/2471 | 0.12% | 2455.7/3196.8 | 56.4/74.0 | 4.73 |
| clean | Mix-432 | structured_execution | 84.38% | 77.82% | 22.06% | 0.12% | 73/2471 | 1664/2471 | 0.12% | 2455.7/3196.8 | 56.4/74.0 | 4.73 |
| clean | E8-432 | direct | — | — | — | — | — | — | 0.00% | 737.9/1014.0 | 10.6/13.0 | 4.71 |
| clean | E8-432 | structured_answer | 73.98% | — | — | — | 72/2471 | 1779/2471 | 0.24% | 3091.6/4163.4 | 57.2/75.0 | 4.73 |
| clean | E8-432 | structured_execution | 73.98% | 71.47% | 28.29% | 0.24% | 76/2471 | 1784/2471 | 0.24% | 3091.6/4163.4 | 57.2/75.0 | 4.73 |
| clean | E9-432 | direct | — | — | — | — | — | — | 0.00% | 526.5/704.1 | 10.7/13.0 | 4.71 |
| clean | E9-432 | structured_answer | 95.27% | — | — | — | 89/2471 | 1596/2471 | 0.24% | 3098.5/4107.3 | 57.1/74.0 | 4.69 |
| clean | E9-432 | structured_execution | 95.27% | 88.10% | 11.66% | 0.24% | 92/2471 | 1606/2471 | 0.24% | 3098.5/4107.3 | 57.1/74.0 | 4.69 |
| official | E0 | direct | — | — | — | — | — | — | 1.12% | 2068.1/10408.4 | 60.2/303.0 | 4.37 |
| official | E0 | structured_answer | 12.44% | — | — | — | 274/2500 | 425/2500 | 9.04% | 3958.2/12282.2 | 165.4/512.0 | 4.59 |
| official | E0 | structured_execution | 12.44% | 0.00% | 91.00% | 9.00% | 274/2500 | 425/2500 | 9.04% | 3958.2/12282.2 | 165.4/512.0 | 4.59 |
| official | E7-150 | direct | — | — | — | — | — | — | 4.28% | 4226.5/13183.8 | 90.8/281.1 | 4.33 |
| official | E7-150 | structured_answer | 95.88% | — | — | — | 133/2500 | 797/2500 | 0.60% | 2715.0/3632.1 | 63.0/85.0 | 4.73 |
| official | E7-150 | structured_execution | 95.88% | 48.28% | 50.84% | 0.88% | 137/2500 | 802/2500 | 0.60% | 2715.0/3632.1 | 63.0/85.0 | 4.73 |
| official | Mix-432 | direct | — | — | — | — | — | — | 0.04% | 520.5/687.4 | 10.8/13.0 | 4.71 |
| official | Mix-432 | structured_answer | 84.52% | — | — | — | 73/2500 | 1675/2500 | 0.12% | 2455.2/3194.2 | 56.4/74.0 | 4.73 |
| official | Mix-432 | structured_execution | 84.52% | 78.00% | 21.88% | 0.12% | 73/2500 | 1684/2500 | 0.12% | 2455.2/3194.2 | 56.4/74.0 | 4.73 |
| official | E8-432 | direct | — | — | — | — | — | — | 0.00% | 737.2/1013.2 | 10.6/13.0 | 4.71 |
| official | E8-432 | structured_answer | 74.04% | — | — | — | 72/2500 | 1799/2500 | 0.24% | 3092.1/4166.4 | 57.2/75.0 | 4.73 |
| official | E8-432 | structured_execution | 74.04% | 71.56% | 28.20% | 0.24% | 76/2500 | 1803/2500 | 0.24% | 3092.1/4166.4 | 57.2/75.0 | 4.73 |
| official | E9-432 | direct | — | — | — | — | — | — | 0.00% | 526.0/703.2 | 10.7/13.0 | 4.71 |
| official | E9-432 | structured_answer | 95.32% | — | — | — | 89/2500 | 1614/2500 | 0.24% | 3098.2/4107.1 | 57.1/74.0 | 4.69 |
| official | E9-432 | structured_execution | 95.32% | 88.20% | 11.56% | 0.24% | 92/2500 | 1624/2500 | 0.24% | 3098.2/4107.1 | 57.1/74.0 | 4.69 |
| chartqapro_holdout | E0 | direct | — | — | — | — | — | — | 0.00% | 991.5/2958.1 | 5.9/11.1 | 7.29 |
| chartqapro_holdout | E0 | structured_answer | 18.33% | — | — | — | 14/300 | 48/300 | 13.67% | 7498.1/22974.1 | 156.5/512.0 | 7.67 |
| chartqapro_holdout | E0 | structured_execution | 18.33% | 0.67% | 85.67% | 13.67% | 13/300 | 48/300 | 13.67% | 7498.1/22974.1 | 156.5/512.0 | 7.67 |
| chartqapro_holdout | E7-150 | direct | — | — | — | — | — | — | 1.00% | 1120.7/3023.3 | 13.5/20.1 | 8.47 |
| chartqapro_holdout | E7-150 | structured_answer | 86.33% | — | — | — | 14/300 | 42/300 | 1.67% | 4390.5/9128.6 | 67.4/96.3 | 8.48 |
| chartqapro_holdout | E7-150 | structured_execution | 86.33% | 64.67% | 34.67% | 0.67% | 22/300 | 43/300 | 1.67% | 4390.5/9128.6 | 67.4/96.3 | 8.48 |
| chartqapro_holdout | Mix-432 | direct | — | — | — | — | — | — | 0.00% | 657.3/1925.0 | 8.0/15.0 | 8.48 |
| chartqapro_holdout | Mix-432 | structured_answer | 76.67% | — | — | — | 7/300 | 46/300 | 1.00% | 3843.7/5759.2 | 60.7/79.1 | 8.48 |
| chartqapro_holdout | Mix-432 | structured_execution | 76.67% | 74.00% | 25.00% | 1.00% | 13/300 | 48/300 | 1.00% | 3843.7/5759.2 | 60.7/79.1 | 8.48 |
| chartqapro_holdout | E8-432 | direct | — | — | — | — | — | — | 0.00% | 1246.7/3520.1 | 7.6/15.1 | 8.47 |
| chartqapro_holdout | E8-432 | structured_answer | 75.67% | — | — | — | 7/300 | 45/300 | 1.00% | 3578.6/4938.6 | 60.5/77.0 | 8.02 |
| chartqapro_holdout | E8-432 | structured_execution | 75.67% | 72.33% | 26.67% | 1.00% | 15/300 | 45/300 | 1.00% | 3578.6/4938.6 | 60.5/77.0 | 8.02 |
| chartqapro_holdout | E9-432 | direct | — | — | — | — | — | — | 0.33% | 744.5/2060.3 | 10.4/17.1 | 8.48 |
| chartqapro_holdout | E9-432 | structured_answer | 82.33% | — | — | — | 8/300 | 46/300 | 0.67% | 2851.9/4617.6 | 59.4/82.2 | 8.48 |
| chartqapro_holdout | E9-432 | structured_execution | 82.33% | 74.67% | 24.67% | 0.67% | 16/300 | 46/300 | 0.67% | 2851.9/4617.6 | 59.4/82.2 | 8.48 |

Definitions: corrected = Direct incorrect and protocol correct; degraded = Direct correct and protocol incorrect; denominators are full n (no dropping unexecutable/fallback/error outputs). ChartQAPro correct uses official full-credit (score >= 1.0).

## 6. Representative failure cases and negative findings

| dataset | model | protocol | id | score | reason | raw output snippet |
|---|---|---|---|---:|---|---|
| official | E0 | direct | chartqa_test_augmented_00000 | 0.0 | incorrect | Based on the provided bar chart, we can determine the number of stores Saint Laurent operated in Western Europe in 2020 by following these steps:  1.  **Identify the correct year:* |
| official | E0 | direct | chartqa_test_augmented_00003 | 0.0 | incorrect | Based on the provided chart, we can determine the predicted increase in online sales for jewelry, watches, and accessories in Germany by 2018.  The chart displays the "Share of ret |
| official | E0 | structured_answer | chartqa_test_augmented_00000 | 0.0 | incorrect | <evidence>1=Western Europe|31|31|stores; 2=Western Europe|47|47|stores</evidence><expression>31 + 47</expression><answer>78</answer> |
| official | E0 | structured_answer | chartqa_test_augmented_00001 | 0.0 | incorrect; format_invalid | <evidence>2013=Offline sales|93.2%; 2013=Online sales|6.8%</evidence><expression>93.2 - 6.8</expression><answer>86.4</answer> |
| official | E0 | structured_execution | chartqa_test_augmented_00000 | 0.0 | incorrect; execution_mode=direct_fallback | <evidence>1=Western Europe|31|31|stores; 2=Western Europe|47|47|stores</evidence><expression>31 + 47</expression><answer>78</answer> |
| official | E0 | structured_execution | chartqa_test_augmented_00001 | 0.0 | incorrect; execution_mode=direct_fallback | <evidence>2013=Offline sales|93.2%; 2013=Online sales|6.8%</evidence><expression>93.2 - 6.8</expression><answer>86.4</answer> |
| official | E7-150 | direct | chartqa_test_augmented_00003 | 0.0 | incorrect | <evidence>a=2018|Offline sales|89|%; b=2018|Online sales|11|%</evidence><expression>abs(a-b)</expression><answer>78pp</answer> |
| official | E7-150 | direct | chartqa_test_augmented_00005 | 0.0 | incorrect | <evidence>a=2019|Domestic market|23|; b=2019|Total market|28|</evidence><expression>a+b</expression><answer>51</answer> |
| official | E7-150 | structured_answer | chartqa_test_augmented_00000 | 0.0 | incorrect | <evidence>a=2020|Western Europe|47|; b=2020|Emerging countries|113|</evidence><expression>a|Western Europe|47|; b|Emerging countries|113|</expression><answer>113</answer> |
| official | E7-150 | structured_answer | chartqa_test_augmented_00001 | 0.0 | incorrect | <evidence>a=2013|Offline sales|93.2|%; b=2013|Online sales|6.8|%</evidence><expression>a|b</expression><answer>93.2|%; 6.8|%</answer> |
| official | E7-150 | structured_execution | chartqa_test_augmented_00000 | 0.0 | incorrect; execution_mode=direct_fallback | <evidence>a=2020|Western Europe|47|; b=2020|Emerging countries|113|</evidence><expression>a|Western Europe|47|; b|Emerging countries|113|</expression><answer>113</answer> |
| official | E7-150 | structured_execution | chartqa_test_augmented_00001 | 0.0 | incorrect; execution_mode=direct_fallback | <evidence>a=2013|Offline sales|93.2|%; b=2013|Online sales|6.8|%</evidence><expression>a|b</expression><answer>93.2|%; 6.8|%</answer> |
| official | Mix-432 | direct | chartqa_test_augmented_00005 | 0.0 | incorrect | <answer>28</answer> |
| official | Mix-432 | direct | chartqa_test_augmented_00011 | 0.0 | incorrect | <answer>209</answer> |
| official | Mix-432 | structured_answer | chartqa_test_augmented_00000 | 0.0 | incorrect | <evidence>a=Western Europe|2020|47|; b=Western Europe|2013|31|</evidence><expression>a-b</expression><answer>16</answer> |
| official | Mix-432 | structured_answer | chartqa_test_augmented_00001 | 0.0 | incorrect | <evidence>a=2013|Offline sales|93.2|%; b=2013|Online sales|6.8|%</evidence><expression>a-b</expression><answer>86.4pp</answer> |
| official | Mix-432 | structured_execution | chartqa_test_augmented_00000 | 0.0 | incorrect; execution_mode=structured_execution | <evidence>a=Western Europe|2020|47|; b=Western Europe|2013|31|</evidence><expression>a-b</expression><answer>16</answer> |
| official | Mix-432 | structured_execution | chartqa_test_augmented_00001 | 0.0 | incorrect; execution_mode=structured_execution | <evidence>a=2013|Offline sales|93.2|%; b=2013|Online sales|6.8|%</evidence><expression>a-b</expression><answer>86.4pp</answer> |
| official | E8-432 | direct | chartqa_test_augmented_00005 | 0.0 | incorrect | <answer>28</answer> |
| official | E8-432 | direct | chartqa_test_augmented_00012 | 0.0 | incorrect | <answer>17</answer> |
| official | E8-432 | structured_answer | chartqa_test_augmented_00000 | 0.0 | incorrect | <evidence>a=Western Europe|2020|47|; b=Western Europe|2019|46|</evidence><expression>a-b</expression><answer>1</answer> |
| official | E8-432 | structured_answer | chartqa_test_augmented_00001 | 0.0 | incorrect; format_invalid | <evidence>a=2013|Offline sales|93.2%; b=2013|Online sales|6.8%</evidence><expression>a-b</expression><answer>86.4pp</answer> |
| official | E8-432 | structured_execution | chartqa_test_augmented_00000 | 0.0 | incorrect; execution_mode=structured_execution | <evidence>a=Western Europe|2020|47|; b=Western Europe|2019|46|</evidence><expression>a-b</expression><answer>1</answer> |
| official | E8-432 | structured_execution | chartqa_test_augmented_00001 | 0.0 | incorrect; execution_mode=direct_fallback | <evidence>a=2013|Offline sales|93.2%; b=2013|Online sales|6.8%</evidence><expression>a-b</expression><answer>86.4pp</answer> |
| official | E9-432 | direct | chartqa_test_augmented_00005 | 0.0 | incorrect | <answer>28</answer> |
| official | E9-432 | direct | chartqa_test_augmented_00012 | 0.0 | incorrect | <answer>17</answer> |
| official | E9-432 | structured_answer | chartqa_test_augmented_00000 | 0.0 | incorrect | <evidence>a=Western Europe|2020|47|; b=Western Europe|2019|46|</evidence><expression>a-b</expression><answer>1</answer> |
| official | E9-432 | structured_answer | chartqa_test_augmented_00001 | 0.0 | incorrect | <evidence>a=2013|Offline sales|93.2|%; b=2013|Online sales|6.8|%</evidence><expression>a-b</expression><answer>86.4pp</answer> |
| official | E9-432 | structured_execution | chartqa_test_augmented_00000 | 0.0 | incorrect; execution_mode=structured_execution | <evidence>a=Western Europe|2020|47|; b=Western Europe|2019|46|</evidence><expression>a-b</expression><answer>1</answer> |
| official | E9-432 | structured_execution | chartqa_test_augmented_00001 | 0.0 | incorrect; execution_mode=structured_execution | <evidence>a=2013|Offline sales|93.2|%; b=2013|Online sales|6.8|%</evidence><expression>a-b</expression><answer>86.4pp</answer> |

Full negative/non-significant bootstrap results are preserved in `bootstrap.csv` and `summary.json`; no result was suppressed.

## 7. Artifact index

- `v5/reports/d6/d64/summary.json`
- `v5/reports/d6/d64/main_results.csv`
- `v5/reports/d6/d64/bootstrap.csv`
- `v5/reports/d6/d64/execution_diagnostics.csv`
- `v5/reports/d6/d64/efficiency.csv`
- `v5/reports/d6/d64/per_example_scores.csv`
- `v5/reports/d6/d64/failure_cases.csv`
- `v5/reports/d6/d64/final_report.md`
- Frozen protocol/freeze: `v5/d6/d64_protocol.json`, `v5/reports/d6/d64/freeze_manifest.json`, `v5/reports/d6/d64/preflight.json`
