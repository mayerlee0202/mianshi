# E10 evaluation v2 corrected baseline summary

Frozen E9-432 existing predictions; no new inference. Existing historical v1 reports and Direct/P2 primary protocols are preserved unchanged under `v6/reports/e10_baseline/`. Corrected v2 metrics are in `v6/reports/e10_baseline_v2/`.

## Primary scope

- dev_300 binary Plan primary scope includes only `lookup` (n=66) and `arithmetic` (n=66): **132 plan-evaluable items**. `comparison`, `counting`, `extremum`, and `other_or_uncertain` are reported separately in the task-slice table below and excluded from primary Plan denominators.
- H-lookup: all 150 are `lookup`; H-full: all 300 are `calculate`.
- Expression states: `valid_empty` -> lookup; `valid_arithmetic` -> calculate; `valid_single_variable` recorded separately (not counted as lookup/calculate); `missing` and `invalid` both yield decision `invalid` (never lookup).

## Corrected P2 metrics (E9-432)

| metric | dev_300 P2 | H-lookup P2 | H-full P2 |
|---|---:|---:|---:|
| structured_answer_accuracy | 48/300 (0.160) | 28/150 (0.187) | 276/300 (0.920) |
| execution_plus_fallback_accuracy | 47/300 (0.157) | 28/150 (0.187) | 275/300 (0.917) |
| evidence_f1 | — | 0.538 (n=150) | 0.783 (n=300) |
| format_validity | 266/300 (0.887) | 149/150 (0.993) | 288/300 (0.960) |
| plan_present_rate | 0/132 (0.000) | 0/150 (0.000) | 0/300 (0.000) |
| plan_valid_rate | 0/132 (0.000) | 0/150 (0.000) | 0/300 (0.000) |
| invalid_plan_rate | 0/132 (0.000) | 0/150 (0.000) | 0/300 (0.000) |
| plan_missing_rate | 132/132 (1.000) | 150/150 (1.000) | 300/300 (1.000) |
| plan_accuracy_full | 0/132 (0.000) | 0/150 (0.000) | 0/300 (0.000) |
| plan_accuracy_given_valid | — | — | — |
| plan_expression_consistency | — | — | — |
| expression_decision_accuracy | 60/132 (0.455) | 0/150 (0.000) | 298/300 (0.993) |
| expression_decision_accuracy_given_valid_expression | 60/121 (0.496) | 0/121 (0.000) | 298/298 (1.000) |
| plan_missing_expression_decision_accuracy | 60/132 (0.455) | 0/150 (0.000) | 298/300 (0.993) |
| combined_plan_decision_accuracy | 60/132 (0.455) | 0/150 (0.000) | 298/300 (0.993) |
| lookup_unnecessary_computation_rate | 61/66 (0.924) | 121/150 (0.807) | — |
| arithmetic_operation_recall | — | — | 298/300 (0.993) |
| single_evidence_accuracy | — | 0/150 (0.000) | — |
| empty_expression_validity | 0/66 (0.000) | 0/150 (0.000) | — |
| single_variable_expression_rate | 24/300 (0.080) | 28/150 (0.187) | 0/300 (0.000) |

### Expression state distributions

| state | dev_300 P2 | H-lookup P2 | H-full P2 |
|---|---:|---:|---:|
| valid_empty | 0 | 0 | 0 |
| valid_arithmetic | 256 | 121 | 298 |
| valid_single_variable | 24 | 28 | 0 |
| valid_other | 0 | 0 | 0 |
| missing | 0 | 0 | 0 |
| invalid | 20 | 1 | 2 |

## dev_300 task-type slices (all separately reported; only lookup/arithmetic enter primary Plan denominator)

| prelabel | n | plan_evaluable | structured answer | exec+fallback | valid_empty | valid_arithmetic | valid_single_variable | missing | invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lookup | 66 | 66 | 4/66 (0.061) | 4/66 (0.061) | 0 | 61 | 5 | 0 | 0 |
| arithmetic | 66 | 66 | 18/66 (0.273) | 18/66 (0.273) | 0 | 60 | 2 | 0 | 4 |
| comparison | 21 | 0 | 6/21 (0.286) | 7/21 (0.333) | 0 | 18 | 0 | 0 | 3 |
| counting | 15 | 0 | 1/15 (0.067) | 1/15 (0.067) | 0 | 11 | 0 | 0 | 4 |
| extremum | 39 | 0 | 7/39 (0.179) | 5/39 (0.128) | 0 | 23 | 8 | 0 | 8 |
| other_or_uncertain | 93 | 0 | 12/93 (0.129) | 12/93 (0.129) | 0 | 83 | 9 | 0 | 1 |

## Historical Direct baseline (preserved unchanged)

| dataset | n | content answer accuracy |
|---|---:|---:|
| dev_300 direct | 300 | 228/300 (0.760) |
| H-lookup direct | 150 | 145/150 (0.967) |
| H-full direct | — | missing |

## What changed vs historical v1 (historical results retained)

- v1 dev_300 primary Plan denominator was 153 because `comparison` was mapped to calculate; v2 primary is 132 (lookup+arithmetic only); comparison/counting/extremum/other are separate slices.
- v1 expression inference used `OP_RE.search(expr)`, so a missing expression became lookup and single-variable expressions were treated as lookup; v2 classifies missing/invalid as invalid and records single-variable expressions separately.
- v1's `plan_accuracy` mixed explicit-plan and expression-derived decisions, while `plan_accuracy_explicit_den` was a separate denominator; v2 separates `plan_accuracy_full` (all plan-evaluable rows), `plan_accuracy_given_valid` (valid explicit plan rows), and consistency (valid explicit plan rows), and never counts expression fallback as explicit plan correctness.
- v2 `format_validity` rejects missing/invalid expression states; old v1 reports remain at `v6/reports/e10_baseline/`.

## P3 frozen diagnostic protocol

- Prompt: `v6/prompts/P3.txt`; SHA256 `c21831b533df03be7c4001bf5348925d64c175e9419f10ac1fa1bfb25493ef31`.
- Same prompt for E9-432, E10-A, E10-B; development-only supplementary diagnostic; no P3 predictions were generated in this fix.
- Frozen manifests: `v6/manifests/eval_inputs/{dev300,h_lookup,h_full}_p3.jsonl`; protocol record: `v6/configs/e10_eval_protocol_frozen.{md,json}`.
