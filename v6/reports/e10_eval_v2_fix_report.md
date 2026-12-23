# E10 pre-training final evaluation fix report (v2)

Scope: evaluation code, frozen P3 diagnostic protocol, corrected metrics from existing E9 predictions, and evaluator unit tests only. **No E10 training data, field-loss weights, training hyperparameters, loss code, or smoke runs were changed. No formal training or final-test/holdout access was started.** Historical scorer (v1) and historical results are preserved.

## 1. `evaluate_e10.py` fixes

- Archived the original scorer unchanged at `v6/scripts/evaluate_e10_v1.py`; historical v1 report files remain untouched under `v6/reports/e10_baseline/`. New code is `v6/scripts/evaluate_e10.py`, schema `v6_e10_eval_v2`, and writes new outputs under `v6/reports/e10_baseline_v2/`.
- **dev_300 primary binary Plan scope:** only `lookup` (n=66) and `arithmetic` (n=66) enter primary Plan metrics, denominator = **132**. `comparison` (21), `counting` (15), `extremum` (39), and `other_or_uncertain` (93) are reported separately in `task_slices` and excluded from primary Plan truth. `comparison` is no longer mapped to calculate.
- **Expression states:** `valid_empty` -> decision `lookup`; `valid_arithmetic` -> decision `calculate`; `valid_single_variable` is recorded separately (legal single-variable expression, not counted as lookup/calculate); `missing` and `invalid` both yield decision `invalid`, never `lookup`. A missing Expression tag is not automatically lookup. Legal expression parsing uses frozen `chart_eval.parse_expression` and declared evidence variables.
- **Explicit Plan metrics and consistent denominators** (each reported as numerator/denominator/rate):
  - `plan_present_rate`: present Plan tags (valid + invalid) / plan-evaluable rows (132/150/300).
  - `plan_valid_rate`: valid Plan tags / plan-evaluable rows.
  - `invalid_plan_rate`: invalid Plan tags / plan-evaluable rows.
  - `plan_missing_rate`: missing Plan tags / plan-evaluable rows.
  - `plan_accuracy_full`: valid explicit Plan correct / plan-evaluable rows; missing/invalid/wrong explicit Plans are all incorrect.
  - `plan_accuracy_given_valid`: valid explicit Plan correct / valid explicit Plan rows.
  - `plan_expression_consistency`: valid explicit Plan + valid expression decision (empty lookup or valid arithmetic calculate) + matching labels / valid explicit Plan rows; missing/invalid/single-variable expression counts as inconsistent.
  - Extra audit views: `plan_valid_rate_given_present`, `invalid_plan_rate_given_present`, `plan_expression_consistency_given_both_valid`.
- **E10-B missing explicit Plan diagnostics:** `expression_decision_accuracy`, `expression_decision_accuracy_given_valid_expression`, `plan_missing_expression_decision_accuracy`, and `combined_plan_decision_accuracy` are reported separately for diagnostic use. None of these expression-derived or combined decisions is added to explicit Plan correctness; `plan_accuracy_full` and `plan_accuracy_given_valid` use valid explicit Plan tags only.
- Additional state/count reporting: `expression_state_distribution` over `{valid_empty, valid_arithmetic, valid_single_variable, valid_other, missing, invalid}`, `single_variable_expression_rate`, per-slice distributions, and explicit `plan_metric_definitions` in every output JSON.
- Format validity now rejects missing/invalid expression states and, for P3, requires a valid Plan tag; empty legal expressions remain valid.

## 2. Recomputed corrected E9-432 baseline (existing predictions only)

All results below reuse existing E9-432 P2 predictions (`v6/predictions/e9_dev300_p2`, `v6/predictions/e9_hlookup_p2`, `v5/predictions/e9eval_hfull_p2_e9432`); no new inference was run. Full corrected table and dev_300 six-slice table: `v6/reports/e10_baseline_v2/summary.md` / `summary.json`.

| metric | dev_300 P2 | H-lookup P2 | H-full P2 |
|---|---:|---:|---:|
| Plan evaluable denominator | 132 | 150 | 300 |
| structured_answer_accuracy | 48/300 (0.160) | 28/150 (0.187) | 276/300 (0.920) |
| evidence_f1 | — | 0.538 | 0.783 |
| format_validity | 266/300 (0.887) | 149/150 (0.993) | 288/300 (0.960) |
| plan_present_rate | 0/132 | 0/150 | 0/300 |
| plan_accuracy_full | 0/132 | 0/150 | 0/300 |
| plan_accuracy_given_valid | — (0/0) | — (0/0) | — (0/0) |
| plan_expression_consistency | — (0/0) | — (0/0) | — (0/0) |
| expression_decision_accuracy | 60/132 (0.455) | 0/150 (0.000) | 298/300 (0.993) |
| lookup_unnecessary_computation_rate | 61/66 (0.924) | 121/150 (0.807) | — |
| empty_expression_validity | 0/66 (0.000) | 0/150 (0.000) | — |
| single_variable_expression_rate | 24/300 (0.080) | 28/150 (0.187) | 0/300 (0.000) |

- E9 has zero explicit Plan tags, so all explicit Plan accuracy metrics are 0/N or null (0 valid denominator); its Expression-derived decisions are reported only as diagnostics.
- dev_300 expression states: `valid_arithmetic=256`, `valid_single_variable=24`, `invalid=20`, others 0. H-lookup: `valid_arithmetic=121`, `valid_single_variable=28`, `invalid=1`. H-full: `valid_arithmetic=298`, `invalid=2`.
- dev_300 separate slices are all present in the v2 summary: lookup 66, arithmetic 66, comparison 21, counting 15, extremum 39, other_or_uncertain 93. Only lookup/arithmetic enter primary Plan denominators.
- Historical Direct baselines remain preserved: dev_300 direct 228/300 (0.760), H-lookup direct 145/150 (0.967); H-full direct remains missing.

## 3. Frozen inference protocol and P3 diagnostic prompt

- **Primary:** Direct and original P2 remain unchanged primary comparison protocols; P2 template SHA256 `33cb97b9f76adc69b17041f1274f8db46a9c1b83c95a61e58373f67493fe3e23`.
- **New P3 diagnostic:** frozen development-only supplementary planning diagnostic; same prompt for E9-432, E10-A, and E10-B.
  - Prompt file: `v6/prompts/P3.txt`
  - Prompt SHA256: `c21831b533df03be7c4001bf5348925d64c175e9419f10ac1fa1bfb25493ef31`
  - Required tags in order: `<plan>lookup or calculate</plan>`, `<evidence>...</evidence>`, `<expression>...</expression>`, `<answer>...</answer>`.
  - Explicit rule: if no calculation is needed, use `<plan>lookup</plan>` and `<expression></expression>` empty; if calculation needed use `<plan>calculate</plan>` with arithmetic expression over evidence variables.
  - Frozen P3 development manifests: `v6/manifests/eval_inputs/dev300_p3.jsonl` (300), `h_lookup_p3.jsonl` (150), `h_full_p3.jsonl` (300).
  - Protocol record and verbatim prompt: `v6/configs/e10_eval_protocol_frozen.md` / `.json`.
  - No P3 predictions were generated in this fix; only the prompt/protocol/inputs are frozen.

## 4. Tests and preserved audit materials

- Full v6 unit suite: **32 tests pass** (`Ran 32 tests`), log: `v6/reports/e10_eval_v2_tests.txt`. New `v6/tests/test_evaluate_e10_v2.py` adds 13 tests covering empty expression, missing expression, invalid expression, legal single-variable, legal arithmetic, missing plan, invalid plan, plan/expression conflict, no-task-truth sample, explicit Plan denominator correctness, P3 prompt freeze, and P3 manifests/protocol hashes.
- 100-case lookup blind audit and dev300 task annotations are unchanged; no human review fields were filled automatically.
- E10-A/B data, field loss weights, training configs, loss code, and smoke checkpoints were not modified; smoke was not rerun because training code did not change.
