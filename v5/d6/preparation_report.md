# D6 preparation report

Scope: D6 scripts, counterfactual data generation, and development-set functional checks only. No final test questions/answers were opened, and no model was formally evaluated.

## Prepared files

| file | purpose | functional check |
|---|---|---|
| `v5/d6/run_final_eval.py` | Final scoring wrapper for ChartQA Clean Test, Official Test and ChartQAPro Holdout, with source/chart-type/operation/question-type breakdowns. Final datasets require `--allow-final`. | Tested on dev_300 existing predictions: 300 rows, overall content accuracy 76.33%; no final data read. |
| `v5/d6/build_counterfactual.py` | Generates 40 paired visual counterfactual charts (10 each: sum, difference, average, ratio) from train tables of parent charts not in train/selection/dev/37/H-full sets. Uses one deterministic renderer for original and counterfactual, changes exactly one operand, preserves complete category/series labels, keeps question/layout/axes fixed, recomputes answers and verifies non-overlapping intervals under both display precision and the actual 5% scoring tolerance; writes an HTML review page. | Regenerated `counterfactual_manifest.jsonl`, 80 images and `counterfactual_review.html`; 40 pairs, 10 per operation, 40 unique questions, 40/40 strict display non-overlap, 40/40 actual 5% non-overlap, all readability checks true. |
| `v5/d6/evaluate_counterfactual.py` | Computes paired answer accuracy, evidence update accuracy, answer update accuracy and non-target evidence consistency; includes metric definitions and per-operation breakdown. | `--self-test` on 40 generated pairs: all metrics 1.0; schema validated. |
| `v5/d6/benchmark_efficiency.py` | Unified efficiency statistics: mean/P95 generated tokens, mean/P95 latency, peak memory and tokens/s; fixes batch size 1, greedy decoding, bf16, SDPA, max_new_tokens 512 and warmup; can summarize existing predictions or run a guarded benchmark. | Summarized dev_300 E0 predictions: n=300, mean tokens 4.32, P95 tokens 7, mean latency 405.36 ms, P95 latency 525.82 ms, tokens/s 10.67. |
| `v5/d6/counterfactual_manifest.jsonl` | 40-pair manifest with original/counterfactual image paths, source table/parent provenance, questions, answers, tolerances, changed operand and quality checks. | All 40 rows pass checks. |

## Counterfactual data checks

- Parent charts are selected from ChartQA train images/tables, excluding all images and image hashes used in the Mix training set, H-full, val_selection, verified37 and dev_300.
- Each pair uses the same `matplotlib_bar_v1` renderer for original and counterfactual; chart labels, series, layout and y-axis limits are identical.
- Exactly one key operand changes per pair; the changed value and all other values are recorded in the manifest.
- Original and counterfactual answers are recomputed from the table; both `abs(original - counterfactual) > tolerance_original + tolerance_counterfactual` and `not answer_correct(original, counterfactual) and not answer_correct(counterfactual, original)` are verified for every pair. This fixes the prior mismatch between display tolerance and the actual 5% scoring tolerance; 40/40 pairs pass both.
- Complete category/series labels are wrapped rather than truncated; value labels are placed above bar tops; a 40-pair `counterfactual_review.html` is generated for human readability review.
- Quality checks: 40 pairs, 10/operation, 40 unique questions, non-blank images at least 700x400, unique parent charts.
- No final test dataset was read during generation or testing.

## Final-eval scorer completeness fix

`run_final_eval.py` now enforces exact, unique prediction/source ID equality and raises on missing or extra IDs instead of silently skipping rows. For ChartQAPro, `<answer>` is extracted from XML-style outputs before passing the official scorer; raw evidence/expression text is never passed directly as the answer. Functional tests: dev_300 passes (300 rows), synthetic ChartQAPro answer extraction passes, missing-ID test raises `ValueError`, and the `--allow-final` guard refuses final data without explicit authorization.

## Metric definitions for counterfactual evaluation

- `paired_answer_accuracy`: both original and counterfactual final answers are correct.
- `evidence_update_accuracy`: among pairs where original target evidence matches original gold, fraction where counterfactual target evidence matches the changed gold.
- `answer_update_accuracy`: among pairs where original answer is correct, fraction where counterfactual answer is correct.
- `non_target_evidence_consistency`: fraction where non-target evidence matches original gold in both original and counterfactual outputs; an additional both-present denominator variant is reported.

## Saved functional-check artifacts

- `v5/d6/dev_functional_check.json`: dev_300 functional evaluation (no final test data).
- `v5/d6/counterfactual_self_test.json`: evaluator self-test on the 40 generated pairs.
- `v5/d6/efficiency_dev_check.json`: efficiency summarizer test on dev_300 E0 predictions.
