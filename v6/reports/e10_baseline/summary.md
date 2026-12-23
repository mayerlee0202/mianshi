# E10 phase-2 E9-432 baseline report

Frozen E9-432 `v5/runs/full_e9_s42/checkpoint-432`; development evaluation only. dev_300 labels are unconfirmed rule prelabels; H-lookup truth is lookup; H-full truth is calculate. No final test/holdout access.

## Main P2 comparison

| metric | dev_300 P2 | H-lookup P2 | H-full P2 |
|---|---:|---:|---:|
| structured_answer_accuracy | 48/300 (0.160) | 28/150 (0.187) | 276/300 (0.920) |
| execution_plus_fallback_accuracy | 47/300 (0.157) | 28/150 (0.187) | 275/300 (0.917) |
| evidence_f1 | — | 0.538 (n=150) | 0.783 (n=300) |
| format_validity | 282/300 (0.940) | 150/150 (1.000) | 290/300 (0.967) |
| plan_accuracy | 85/153 (0.556) | 29/150 (0.193) | 298/300 (0.993) |
| plan_accuracy_explicit_den | — | — | — |
| plan_expression_consistency | — | — | — |
| plan_correct_but_execution_error | 60/153 (0.392) | 1/150 (0.007) | 23/300 (0.077) |
| plan_wrong_but_structured_answer_correct | 4/153 (0.026) | 0/150 (0.000) | 0/300 (0.000) |
| lookup_unnecessary_computation_rate | 61/66 (0.924) | 121/150 (0.807) | — |
| arithmetic_operation_recall | — | — | 298/300 (0.993) |
| single_evidence_accuracy | — | 0/150 (0.000) | — |
| empty_expression_validity | 0/66 (0.000) | 0/150 (0.000) | — |
| explicit_plan_present_rate | 0/300 (0.000) | 0/150 (0.000) | 0/300 (0.000) |

## Direct baseline

| dataset | n | structured_answer_accuracy (content) |
|---|---:|---:|
| dev_300 direct | 300 | 228/300 (0.760) |
| H-lookup direct | 150 | 145/150 (0.967) |
| H-full direct | — | missing (not generated) |

## Important readings

- E9-432 Direct H-lookup is high and Direct dev_300 is much higher than P2: forcing the structured E9 format on natural lookup questions causes substantial output-format / overcomputation loss.
- On H-lookup P2, unnecessary arithmetic appears in 121/150 (0.807) lookup items; empty expression validity is 0/150 (0.000); single-evidence exactness is 0/150 (0.000).
- On dev_300 P2, lookup unnecessary computation rate is 61/66 (0.924) (rule prelabel lookup slice only, unconfirmed); plan accuracy is 85/153 (0.556) on the 153 lookup/arithmetic/comparison prelabels; counts/extremum/other_or_uncertain are excluded from plan truth.
- On H-full P2, structured answer accuracy 276/300 (0.920), evidence F1 0.783 (n=300), arithmetic operation recall 298/300 (0.993).
- `run_inference` stored metrics for dev_300 direct report answer_accuracy=0.613 (legacy tag-inclusive scoring); recomputed content metric here is 0.760, matching the frozen D6.4 primary content_answer_accuracy convention. Both raw stored metrics and recomputed values are preserved in `summary.json`.
- H-full P2 was reused from tracked `v5/predictions/e9eval_hfull_p2_e9432/predictions.jsonl`; no new inference was run for it.

Artifacts: predictions under `v6/predictions/e9_{dev300,hlookup}_{direct,p2}/`; machine reports `v6/reports/e10_baseline/e9_432_*.json`; summary `summary.json`.
