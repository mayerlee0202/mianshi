# D5 multi-seed stability summary

Seed 42 is reused from frozen D3/E9 runs; seeds 123 and 2026 are newly trained with the same data, config, outer weights and E9 field weights. Evaluation uses checkpoint-432 and the same D4/E9 dev protocol; new inference = 4,044, seed42 actually reused = 2,022 (3 models x 674), historical D4 available = 4,718, historical D4+E9 available = 6,066, total D5 evaluated = 6,066.

## Per-seed metrics (checkpoint-432)

| model | val Overall | val Human | val Aug | 37 Native | 37 P2 Answer | 37 P2 EvF1 | 37 P2 Exec | Hfull Answer | Hfull EvF1 | Hfull Exec | Hfull Format | Missing-unit rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MIX-s42 | 75.67% | 65.33% | 86.00% | 18/37 | 70.27% | 11.00% | 48.65% | 84.67% | 51.17% | 49.67% | 65.00% | 29.67% |
| MIX-s123 | 79.00% | 70.67% | 87.33% | 22/37 | 67.57% | 15.06% | 56.76% | 91.00% | 78.33% | 82.00% | 95.67% | 2.00% |
| MIX-s2026 | 76.00% | 66.67% | 85.33% | 21/37 | 70.27% | 9.65% | 43.24% | 89.00% | 33.50% | 36.00% | 43.33% | 50.67% |
| E8-s42 | 75.67% | 65.33% | 86.00% | 23/37 | 59.46% | 3.15% | 27.03% | 89.67% | 16.33% | 20.67% | 25.67% | 65.00% |
| E8-s123 | 78.67% | 71.33% | 86.00% | 23/37 | 64.86% | 16.41% | 48.65% | 93.00% | 81.83% | 88.33% | 98.33% | 1.00% |
| E8-s2026 | 76.00% | 66.67% | 85.33% | 22/37 | 62.16% | 9.65% | 32.43% | 90.67% | 34.67% | 38.67% | 45.67% | 49.67% |
| E9-s42 | 75.33% | 64.67% | 86.00% | 20/37 | 56.76% | 14.86% | 40.54% | 92.00% | 78.33% | 85.00% | 96.00% | 2.00% |
| E9-s123 | 78.00% | 70.00% | 86.00% | 23/37 | 62.16% | 17.76% | 48.65% | 91.67% | 82.83% | 86.33% | 99.00% | 0.33% |
| E9-s2026 | 75.33% | 65.33% | 85.33% | 23/37 | 62.16% | 17.76% | 48.65% | 92.00% | 83.33% | 88.00% | 99.33% | 0.00% |

## Mean ± sample std across 3 seeds

| arm | metric | mean | sample std |
|---|---|---:|---:|
| MIX | val_human | 67.56% | 2.78pp |
| MIX | hfull_answer | 88.22% | 3.24pp |
| MIX | hfull_evidence_f1 | 54.33% | 22.58pp |
| MIX | hfull_execution | 55.89% | 23.62pp |
| MIX | hfull_format | 68.00% | 26.30pp |
| MIX | nat37_native_correct | 20.33/37 | 2.08 items |
| MIX | nat37_p2_execution | 49.55% | 6.80pp |
| MIX | missing_unit_field_prediction_rate | 27.44% | 24.41pp |
| E8 | val_human | 67.78% | 3.15pp |
| E8 | hfull_answer | 91.11% | 1.71pp |
| E8 | hfull_evidence_f1 | 44.28% | 33.79pp |
| E8 | hfull_execution | 49.22% | 35.05pp |
| E8 | hfull_format | 56.56% | 37.54pp |
| E8 | nat37_native_correct | 22.67/37 | 0.58 items |
| E8 | nat37_p2_execution | 36.04% | 11.25pp |
| E8 | missing_unit_field_prediction_rate | 38.56% | 33.42pp |
| E9 | val_human | 66.67% | 2.91pp |
| E9 | hfull_answer | 91.89% | 0.19pp |
| E9 | hfull_evidence_f1 | 81.50% | 2.75pp |
| E9 | hfull_execution | 86.44% | 1.50pp |
| E9 | hfull_format | 98.11% | 1.84pp |
| E9 | nat37_native_correct | 22.00/37 | 1.73 items |
| E9 | nat37_p2_execution | 45.95% | 4.68pp |
| E9 | missing_unit_field_prediction_rate | 0.78% | 1.07pp |

## Paired seed deltas (E9 minus baseline; per seed)

| comparison | seed | set/subset/metric | corrections | degradations | net | delta pp |
|---|---:|---|---:|---:|---:|---:|
| E9_vs_E8 | 42 | val_native/human/content_answer_accuracy | 0 | 1 | -1 | -0.67 |
| E9_vs_E8 | 42 | nat37_native/all/content_answer_accuracy | 0 | 3 | -3 | -8.11 |
| E9_vs_E8 | 42 | nat37_p2/all/execution_accuracy | 5 | 0 | 5 | +13.51 |
| E9_vs_E8 | 42 | hfull_p2/all/answer_accuracy | 10 | 3 | 7 | +2.33 |
| E9_vs_E8 | 42 | hfull_p2/all/evidence_f1 | None | None | None | +62.00 |
| E9_vs_E8 | 42 | hfull_p2/all/execution_accuracy | 196 | 3 | 193 | +64.33 |
| E9_vs_E8 | 42 | hfull_p2/all/format_validity | 215 | 4 | 211 | +70.33 |
| E9_vs_MIX | 42 | val_native/human/content_answer_accuracy | 2 | 3 | -1 | -0.67 |
| E9_vs_MIX | 42 | nat37_native/all/content_answer_accuracy | 3 | 1 | 2 | +5.41 |
| E9_vs_MIX | 42 | nat37_p2/all/execution_accuracy | 0 | 3 | -3 | -8.11 |
| E9_vs_MIX | 42 | hfull_p2/all/answer_accuracy | 26 | 4 | 22 | +7.33 |
| E9_vs_MIX | 42 | hfull_p2/all/evidence_f1 | None | None | None | +27.17 |
| E9_vs_MIX | 42 | hfull_p2/all/execution_accuracy | 113 | 7 | 106 | +35.33 |
| E9_vs_MIX | 42 | hfull_p2/all/format_validity | 97 | 4 | 93 | +31.00 |
| E9_vs_E8 | 123 | val_native/human/content_answer_accuracy | 3 | 5 | -2 | -1.33 |
| E9_vs_E8 | 123 | nat37_native/all/content_answer_accuracy | 2 | 2 | 0 | +0.00 |
| E9_vs_E8 | 123 | nat37_p2/all/execution_accuracy | 1 | 1 | 0 | +0.00 |
| E9_vs_E8 | 123 | hfull_p2/all/answer_accuracy | 3 | 7 | -4 | -1.33 |
| E9_vs_E8 | 123 | hfull_p2/all/evidence_f1 | None | None | None | +1.00 |
| E9_vs_E8 | 123 | hfull_p2/all/execution_accuracy | 4 | 10 | -6 | -2.00 |
| E9_vs_E8 | 123 | hfull_p2/all/format_validity | 4 | 2 | 2 | +0.67 |
| E9_vs_MIX | 123 | val_native/human/content_answer_accuracy | 2 | 3 | -1 | -0.67 |
| E9_vs_MIX | 123 | nat37_native/all/content_answer_accuracy | 3 | 2 | 1 | +2.70 |
| E9_vs_MIX | 123 | nat37_p2/all/execution_accuracy | 1 | 4 | -3 | -8.11 |
| E9_vs_MIX | 123 | hfull_p2/all/answer_accuracy | 12 | 10 | 2 | +0.67 |
| E9_vs_MIX | 123 | hfull_p2/all/evidence_f1 | None | None | None | +4.50 |
| E9_vs_MIX | 123 | hfull_p2/all/execution_accuracy | 25 | 12 | 13 | +4.33 |
| E9_vs_MIX | 123 | hfull_p2/all/format_validity | 12 | 2 | 10 | +3.33 |
| E9_vs_E8 | 2026 | val_native/human/content_answer_accuracy | 3 | 5 | -2 | -1.33 |
| E9_vs_E8 | 2026 | nat37_native/all/content_answer_accuracy | 1 | 0 | 1 | +2.70 |
| E9_vs_E8 | 2026 | nat37_p2/all/execution_accuracy | 6 | 0 | 6 | +16.22 |
| E9_vs_E8 | 2026 | hfull_p2/all/answer_accuracy | 8 | 4 | 4 | +1.33 |
| E9_vs_E8 | 2026 | hfull_p2/all/evidence_f1 | None | None | None | +48.67 |
| E9_vs_E8 | 2026 | hfull_p2/all/execution_accuracy | 152 | 4 | 148 | +49.33 |
| E9_vs_E8 | 2026 | hfull_p2/all/format_validity | 161 | 0 | 161 | +53.67 |
| E9_vs_MIX | 2026 | val_native/human/content_answer_accuracy | 5 | 7 | -2 | -1.33 |
| E9_vs_MIX | 2026 | nat37_native/all/content_answer_accuracy | 2 | 0 | 2 | +5.41 |
| E9_vs_MIX | 2026 | nat37_p2/all/execution_accuracy | 5 | 3 | 2 | +5.41 |
| E9_vs_MIX | 2026 | hfull_p2/all/answer_accuracy | 14 | 5 | 9 | +3.00 |
| E9_vs_MIX | 2026 | hfull_p2/all/evidence_f1 | None | None | None | +49.83 |
| E9_vs_MIX | 2026 | hfull_p2/all/execution_accuracy | 161 | 5 | 156 | +52.00 |
| E9_vs_MIX | 2026 | hfull_p2/all/format_validity | 168 | 0 | 168 | +56.00 |

## Paired bootstrap 95% CI (E9 minus baseline, seed=42 resampling)

| comparison | seed | metric | delta pp | 95% CI |
|---|---:|---|---:|---:|
| E9_vs_E8 | 42 | val_human | -0.67 | [-2.00, +0.00] |
| E9_vs_E8 | 42 | hfull/evidence_f1 | +62.00 | [+54.50, +69.50] |
| E9_vs_E8 | 42 | hfull/execution_accuracy | +64.33 | [+56.67, +71.67] |
| E9_vs_E8 | 42 | hfull/format_validity | +70.33 | [+63.00, +77.33] |
| E9_vs_MIX | 42 | val_human | -0.67 | [-4.00, +2.00] |
| E9_vs_MIX | 42 | hfull/evidence_f1 | +27.17 | [+19.50, +34.50] |
| E9_vs_MIX | 42 | hfull/execution_accuracy | +35.33 | [+27.67, +43.00] |
| E9_vs_MIX | 42 | hfull/format_validity | +31.00 | [+24.00, +38.00] |
| E9_vs_E8 | 123 | val_human | -1.33 | [-5.33, +2.00] |
| E9_vs_E8 | 123 | hfull/evidence_f1 | +1.00 | [-3.00, +5.00] |
| E9_vs_E8 | 123 | hfull/execution_accuracy | -2.00 | [-5.33, +1.00] |
| E9_vs_E8 | 123 | hfull/format_validity | +0.67 | [-1.00, +3.00] |
| E9_vs_MIX | 123 | val_human | -0.67 | [-4.00, +2.00] |
| E9_vs_MIX | 123 | hfull/evidence_f1 | +4.50 | [+0.00, +9.00] |
| E9_vs_MIX | 123 | hfull/execution_accuracy | +4.33 | [-0.67, +9.33] |
| E9_vs_MIX | 123 | hfull/format_validity | +3.33 | [+0.67, +6.00] |
| E9_vs_E8 | 2026 | val_human | -1.33 | [-5.33, +2.00] |
| E9_vs_E8 | 2026 | hfull/evidence_f1 | +48.67 | [+41.00, +56.50] |
| E9_vs_E8 | 2026 | hfull/execution_accuracy | +49.33 | [+41.67, +57.00] |
| E9_vs_E8 | 2026 | hfull/format_validity | +53.67 | [+46.33, +61.00] |
| E9_vs_MIX | 2026 | val_human | -1.33 | [-6.00, +3.33] |
| E9_vs_MIX | 2026 | hfull/evidence_f1 | +49.83 | [+42.00, +57.67] |
| E9_vs_MIX | 2026 | hfull/execution_accuracy | +52.00 | [+44.33, +59.67] |
| E9_vs_MIX | 2026 | hfull/format_validity | +56.00 | [+48.67, +63.33] |

## E9 fixed success criteria by seed

| seed | Human >=95/150 | Format >=85% | Exec >=70% | EvF1 >=65% | Answer >=87% | all five |
|---:|---|---|---|---|---|---|
| 42 | 64.67% (97/150) True | 96.00% True | 85.00% True | 78.33% True | 92.00% True | True |
| 123 | 70.00% (105/150) True | 99.00% True | 86.33% True | 82.83% True | 91.67% True | True |
| 2026 | 65.33% (98/150) True | 99.33% True | 88.00% True | 83.33% True | 92.00% True | True |

## Integrity

- Training integrity: True; evaluation integrity: True; new inference: 4044/4044; seed42 actually reused: 2022; historical available: 6066.
- Sample-ID order SHA256 (fixed manifest order): `38c11051ac4d93ad4f4c885c067c1a9ba5b629045950510148dca14f32f24359`; per-run token-sequence equality check: True.
- Limitation: initial LoRA parameter hashes were not saved by training runs, so independent initial-parameter hash verification is not claimed; seed/data_seed arguments and identical base/config were verified.
- Full per-example predictions: `v5/predictions/d5_*`; training logs are archived under `v5/reports/d5/logs/`.

No final test dataset was read; no model was selected or modified from these results.
