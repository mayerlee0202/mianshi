# E11 vs E10-A paired evaluation report (checkpoint 432, frozen Direct protocol)

Generated: 2026-12-27T17:35:38

Status: **evaluation complete**; 1,050 E11 fresh Direct predictions + 1,050 verified reused E10-A Direct predictions = 2,100 scored records. No training during evaluation; no Clean/Official Test or ChartQAPro Holdout access.

## 1. Scope, models, data, protocol

- Primary comparison: E10-A seed42 checkpoint432 (`v6/runs/full_e10_a_s42/checkpoint-432`) vs E11 seed42 checkpoint432 (`v7/runs/full_e11_a_s42/checkpoint-432`). E10-B is not part of this evaluation.
- Frozen Direct prompt: `{question}\nAnswer the question using the chart.`; Qwen3-VL-2B-Instruct base + checkpoint adapter; BF16; SDPA; greedy `do_sample=false`; max_new_tokens=512; image max/min pixels 16777216/65536; same chat template/parser/scorer.
- E10-A predictions reused only after all 1,050 source/config/prompt/adapter/hash checks: `True`. E11 newly inferred 1,050 items on GPU2 (`v7/runs/e11_eval/e11_direct_all`), 0 errors/no truncation: `True`; smoke 6 items passed: `True`. All inputs frozen in `manifest_freeze.json`.
- Evaluation sets (Direct): Stage3 Original 150, Stage3 Paraphrase 150, Stage3 Sensitivity 148 (both Original and Paraphrase sides), H-full 300, H-lookup 150, dev300 300. dev300 has no gold Evidence/Expression: process-quality fields are NA (not 0); raw tag coverage is still reported as a generation diagnostic.

## 2. Main metrics: E10-A vs E11 (Direct)

| Dataset | Model | n | Raw process | Parseable/effective process | Evidence F1 all | Evidence F1 valid | Semantic Process Fidelity | Answer Acc | Original PF | Semantic Expr Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stage3_original_150 | E10_A | 150 | 92.67% | 92.67% | 0.8400 | 0.9065 | 71.33% | 94.67% | 63.33% | 58.67% |
| stage3_original_150 | E11 | 150 | 97.33% | 97.33% | 0.8767 | 0.9007 | 75.33% | 95.33% | 66.67% | 60.00% |
| stage3_paraphrase_150 | E10_A | 150 | 36.00% | 34.00% | 0.2467 | 0.7255 | 24.67% | 92.00% | 18.67% | 32.00% |
| stage3_paraphrase_150 | E11 | 150 | 37.33% | 36.67% | 0.2567 | 0.7000 | 25.33% | 92.00% | 20.00% | 33.33% |
| stage3_sensitivity_148_original | E10_A | 148 | 93.24% | 93.24% | 0.8514 | 0.9130 | 72.30% | 95.95% | 64.19% | 60.27% |
| stage3_sensitivity_148_original | E11 | 148 | 97.97% | 97.97% | 0.8885 | 0.9069 | 76.35% | 96.62% | 67.57% | 61.64% |
| stage3_sensitivity_148_paraphrase | E10_A | 148 | 35.81% | 34.46% | 0.2500 | 0.7255 | 25.00% | 93.24% | 18.92% | 32.88% |
| stage3_sensitivity_148_paraphrase | E11 | 148 | 37.16% | 36.49% | 0.2601 | 0.7130 | 25.68% | 93.24% | 20.27% | 34.25% |
| h_full_300 | E10_A | 300 | 93.67% | 92.67% | 0.8333 | 0.8993 | 59.33% | 90.67% | 43.67% | 59.67% |
| h_full_300 | E11 | 300 | 95.33% | 95.00% | 0.8583 | 0.9035 | 62.67% | 91.67% | 44.67% | 63.00% |
| h_lookup_150 | E10_A | 150 | 85.33% | 85.33% | 0.7867 | 0.9219 | 78.67% | 97.33% | 78.67% | NA |
| h_lookup_150 | E11 | 150 | 99.33% | 99.33% | 0.8867 | 0.8926 | 88.67% | 98.00% | 88.67% | NA |
| dev300_300 | E10_A | 300 | 0.00% | 0.00% | NA | NA | NA | 77.67% | NA | NA |
| dev300_300 | E11 | 300 | 0.33% | 0.33% | NA | NA | NA | 78.67% | NA | NA |

Notes: Evidence F1 is reported both all-sample and valid-output conditional; expression/semantic metrics are over the applicable calculate-expression items (75 for Stage3, 300 for H-full, NA for lookup-only/dev300); dev300 process fields are NA (no gold Evidence/Expression). E11 original-stage raw process includes labels even if not parseable; parseable is the effective process coverage target. Full metrics including unit accuracy, evidence/expression coverage, plan coverage, aligned/instance expression accuracy and strict format are in `metrics.csv`.

## 3. Target observation (exploratory targets; NOT hard gates)

| Target | Dataset/metric | E10-A baseline | E11 actual | Delta | Threshold/rule | Meets? |
|---|---|---:|---:|---:|---|---|
| rewritten_effective_process_coverage | stage3_paraphrase_150 / parseable_process_coverage | 34.00% | 36.67% | 2.67% | ≥75.0% | NO |
| rewritten_evidence_f1_all_samples | stage3_paraphrase_150 / evidence_f1_all_samples | 0.2467 | 0.2567 | 0.0100 | ≥60.0% | NO |
| rewritten_semantic_process_accuracy | stage3_paraphrase_150 / semantic_process_fidelity | 24.67% | 25.33% | 0.67% | 显著提升（相对 E10-A） | NA |
| rewritten_answer_accuracy | stage3_paraphrase_150 / answer_accuracy | 92.00% | 92.00% | 0.00% | ≥92.0% | YES |
| original_answer_accuracy | stage3_original_150 / answer_accuracy | 94.67% | 95.33% | 0.67% | ≥92.0% | YES |
| dev300_direct_answer_accuracy | dev300_300 / answer_accuracy | 77.67% | 78.67% | 1.00% | ≥76.0% | YES |

**Observed result**: E11 does **not** reach the stated process/evidence targets on Stage3 Paraphrase. The answer-accuracy thresholds are met (paraphrase 92.00%, original 95.33%, dev300 78.67%). Semantic Process Fidelity is +0.67pp (24.67%→25.33%; paired difference CI [−2.67, +4.00]pp, exact McNemar p=1.0) and is not a significant improvement. Target values are exploratory and were not used to modify data or metrics.

## 4. E11 − E10-A paired comparisons (same items, parent-cluster bootstrap B=10k, seed42)

| Dataset | Metric | E10-A | E11 | Delta (E11−E10-A) [95% CI] | exact McNemar p |
|---|---|---:|---:|---|---:|
| stage3_original_150 | answer_accuracy | 94.67% | 95.33% | 0.67% [0.00%, 2.00%] | 1.0000 |
| stage3_original_150 | parseable_process_coverage | 92.67% | 97.33% | 4.67% [1.33%, 8.67%] | 0.0391 |
| stage3_original_150 | evidence_f1_all_samples | 84.00% | 87.67% | 3.67% [0.00%, 7.33%] | continuous |
| stage3_original_150 | semantic_process_fidelity | 71.33% | 75.33% | 4.00% [0.67%, 8.00%] | 0.0703 |
| stage3_original_150 | expression_semantic_accuracy | 74.67% | 80.00% | 5.33% [1.33%, 9.33%] | 0.0215 |
| stage3_paraphrase_150 | answer_accuracy | 92.00% | 92.00% | 0.00% [-2.00%, 2.00%] | 1.0000 |
| stage3_paraphrase_150 | raw_process_coverage | 36.00% | 37.33% | 1.33% [-2.67%, 5.33%] | 0.7539 |
| stage3_paraphrase_150 | parseable_process_coverage | 34.00% | 36.67% | 2.67% [-1.33%, 6.67%] | 0.3438 |
| stage3_paraphrase_150 | evidence_f1_all_samples | 24.67% | 25.67% | 1.00% [-2.67%, 4.67%] | continuous |
| stage3_paraphrase_150 | semantic_process_fidelity | 24.67% | 25.33% | 0.67% [-2.67%, 4.00%] | 1.0000 |
| stage3_paraphrase_150 | original_process_fidelity | 18.67% | 20.00% | 1.33% [-2.00%, 4.67%] | 0.6875 |
| stage3_paraphrase_150 | expression_semantic_accuracy | 27.33% | 28.00% | 0.67% [-2.67%, 4.00%] | 1.0000 |
| stage3_sensitivity_148_original | answer_accuracy | 95.95% | 96.62% | 0.68% [0.00%, 2.03%] | 1.0000 |
| stage3_sensitivity_148_original | parseable_process_coverage | 93.24% | 97.97% | 4.73% [0.68%, 8.78%] | 0.0391 |
| stage3_sensitivity_148_original | semantic_process_fidelity | 72.30% | 76.35% | 4.05% [0.68%, 8.11%] | 0.0703 |
| stage3_sensitivity_148_paraphrase | answer_accuracy | 93.24% | 93.24% | 0.00% [-2.03%, 2.03%] | 1.0000 |
| stage3_sensitivity_148_paraphrase | parseable_process_coverage | 34.46% | 36.49% | 2.03% [-2.03%, 6.08%] | 0.5078 |
| stage3_sensitivity_148_paraphrase | semantic_process_fidelity | 25.00% | 25.68% | 0.68% [-2.70%, 4.05%] | 1.0000 |
| h_full_300 | answer_accuracy | 90.67% | 91.67% | 1.00% [-0.67%, 3.00%] | 0.4531 |
| h_full_300 | parseable_process_coverage | 92.67% | 95.00% | 2.33% [0.00%, 5.00%] | 0.0654 |
| h_full_300 | evidence_f1_all_samples | 83.33% | 85.83% | 2.50% [0.17%, 5.17%] | continuous |
| h_full_300 | semantic_process_fidelity | 59.33% | 62.67% | 3.33% [0.67%, 6.33%] | 0.0129 |
| h_lookup_150 | answer_accuracy | 97.33% | 98.00% | 0.67% [0.00%, 2.00%] | 1.0000 |
| h_lookup_150 | parseable_process_coverage | 85.33% | 99.33% | 14.00% [8.67%, 20.00%] | 9.54e-07 |
| h_lookup_150 | evidence_f1_all_samples | 78.67% | 88.67% | 10.00% [4.67%, 16.00%] | continuous |
| h_lookup_150 | semantic_process_fidelity | 78.67% | 88.67% | 10.00% [4.67%, 16.00%] | 0.0015 |
| dev300_300 | answer_accuracy | 77.67% | 78.67% | 1.00% [-1.00%, 3.00%] | 0.5078 |

All paired metrics (including unit, coverage, expression instance, original expression exact, etc.) are in `paired_comparison.csv`; sensitivity-148 is separately reported in the same file and in `metrics.csv`.

## 5. Stage3 Original→Paraphrase gaps and difference-in-differences

| Scope | Model/Metric | Original | Paraphrase | Gap (orig−para) | Delta (para−orig) [95% CI] | p |
|---|---|---:|---:|---:|---|---:|
| 150 | E10_A / raw_process_coverage | 92.67% | 36.00% | 56.67% | -56.67% [-65.33%, -48.00%] | 3.09e-21 |
| 150 | E10_A / parseable_process_coverage | 92.67% | 34.00% | 58.67% | -58.67% [-67.33%, -50.00%] | 4.52e-22 |
| 150 | E10_A / evidence_f1_all_samples | 84.00% | 24.67% | 59.33% | -59.33% [-68.01%, -50.33%] | continuous |
| 150 | E10_A / semantic_process_fidelity | 71.33% | 24.67% | 46.67% | -46.67% [-56.00%, -37.33%] | 1.57e-16 |
| 150 | E10_A / answer_accuracy | 94.67% | 92.00% | 2.67% | -2.67% [-6.67%, 1.33%] | 0.3438 |
| 150 | E11 / raw_process_coverage | 97.33% | 37.33% | 60.00% | -60.00% [-68.00%, -51.33%] | 3.72e-24 |
| 150 | E11 / parseable_process_coverage | 97.33% | 36.67% | 60.67% | -60.67% [-68.67%, -52.00%] | 1.92e-24 |
| 150 | E11 / evidence_f1_all_samples | 87.67% | 25.67% | 62.00% | -62.00% [-70.33%, -53.33%] | continuous |
| 150 | E11 / semantic_process_fidelity | 75.33% | 25.33% | 50.00% | -50.00% [-58.67%, -40.67%] | 4.00e-19 |
| 150 | E11 / answer_accuracy | 95.33% | 92.00% | 3.33% | -3.33% [-7.33%, 0.67%] | 0.1797 |
| 148 | E10_A / raw_process_coverage | 93.24% | 35.81% | 57.43% | -57.43% [-66.22%, -47.97%] | 3.09e-21 |
| 148 | E10_A / parseable_process_coverage | 93.24% | 34.46% | 58.78% | -58.78% [-67.57%, -49.32%] | 8.59e-22 |
| 148 | E10_A / evidence_f1_all_samples | 85.14% | 25.00% | 60.14% | -60.14% [-68.92%, -51.01%] | continuous |
| 148 | E10_A / semantic_process_fidelity | 72.30% | 25.00% | 47.30% | -47.30% [-56.76%, -37.84%] | 1.57e-16 |
| 148 | E10_A / answer_accuracy | 95.95% | 93.24% | 2.70% | -2.70% [-6.76%, 1.35%] | 0.3438 |
| 148 | E11 / raw_process_coverage | 97.97% | 37.16% | 60.81% | -60.81% [-68.92%, -52.69%] | 4.51e-25 |
| 148 | E11 / parseable_process_coverage | 97.97% | 36.49% | 61.49% | -61.49% [-69.59%, -53.38%] | 2.30e-25 |
| 148 | E11 / evidence_f1_all_samples | 88.85% | 26.01% | 62.84% | -62.84% [-70.95%, -54.05%] | continuous |
| 148 | E11 / semantic_process_fidelity | 76.35% | 25.68% | 50.68% | -50.68% [-59.46%, -41.89%] | 4.00e-19 |
| 148 | E11 / answer_accuracy | 96.62% | 93.24% | 3.38% | -3.38% [-7.43%, 0.68%] | 0.1797 |

Difference-in-differences (E11 minus E10-A sensitivity; positive = E11 less negative paraphrase drop):

| Scope | Metric | E10-A delta (para−orig) | E11 delta (para−orig) | DiD [95% CI] |
|---|---|---:|---:|---|
| 150 | raw_process_coverage | -56.67% | -60.00% | -3.33% [-8.67%, 2.00%] |
| 150 | parseable_process_coverage | -58.67% | -60.67% | -2.00% [-7.33%, 3.33%] |
| 150 | evidence_f1_all_samples | -59.33% | -62.00% | -2.67% [-7.67%, 2.33%] |
| 150 | semantic_process_fidelity | -46.67% | -50.00% | -3.33% [-8.67%, 1.33%] |
| 150 | answer_accuracy | -2.67% | -3.33% | -0.67% [-3.33%, 1.33%] |
| 150 | expression_semantic_accuracy | -47.33% | -52.00% | -4.67% [-10.00%, 0.67%] |
| 148 | raw_process_coverage | -57.43% | -60.81% | -3.38% [-8.78%, 2.03%] |
| 148 | parseable_process_coverage | -58.78% | -61.49% | -2.70% [-8.11%, 2.70%] |
| 148 | evidence_f1_all_samples | -60.14% | -62.84% | -2.70% [-8.11%, 2.36%] |
| 148 | semantic_process_fidelity | -47.30% | -50.68% | -3.38% [-8.78%, 2.03%] |
| 148 | answer_accuracy | -2.70% | -3.38% | -0.68% [-2.70%, 1.35%] |
| 148 | expression_semantic_accuracy | -47.97% | -52.70% | -4.73% [-10.14%, 0.68%] |

Observed: E11 does not close the Original−Paraphrase coverage gap; for parseable coverage the 150-item gap is 58.67pp (E10-A) vs 60.67pp (E11), DiD −2.00pp CI [−7.33, +3.33] (not significant). The Stage3 Original improvement is larger than the Paraphrase improvement; E11 also raises some original/synthetic lookup metrics (see below), so the smaller/larger gap cannot be read as a naturalized generalization gain. Full 150/148 gap and DID rows including other metrics are in `stage3_gap_and_did.csv` and `stage3_did.csv`.

## 6. Keyword group analysis

Definition: `has_series` = whole word “series” in the question text; `has_column` = whole word “column”; `neither` = neither word. Groups are question-side groups (groups overlap only if both words occur; counts show actual membership). Transition groups use each Stage3 original→paraphrase pair: keyword present in original and absent in paraphrase (series/column/any), and both sides containing neither. Metrics: raw process coverage, parseable/effective process coverage, Evidence F1 (all), semantic process fidelity, answer accuracy.

### 6.1 Per-question keyword groups (Stage3 and evaluation sets)

| Dataset | Side | Group | Model | n | Raw proc | Parseable proc | Ev F1 | Semantic PF | Answer Acc |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| stage3_original_150 | original | contains_series | E10_A | 74 | 90.54% | 90.54% | 0.8514 | 85.14% | 98.65% |
| stage3_original_150 | original | contains_series | E11 | 74 | 100.00% | 100.00% | 0.9189 | 91.89% | 100.00% |
| stage3_original_150 | original | contains_column | E10_A | 70 | 97.14% | 97.14% | 0.8643 | 60.00% | 92.86% |
| stage3_original_150 | original | contains_column | E11 | 70 | 98.57% | 98.57% | 0.8929 | 62.86% | 92.86% |
| stage3_original_150 | original | contains_neither | E10_A | 6 | 66.67% | 66.67% | 0.4167 | 33.33% | 66.67% |
| stage3_original_150 | original | contains_neither | E11 | 6 | 50.00% | 50.00% | 0.1667 | 16.67% | 66.67% |
| stage3_paraphrase_150 | paraphrase | contains_series | E10_A | 11 | 100.00% | 100.00% | 0.8182 | 81.82% | 100.00% |
| stage3_paraphrase_150 | paraphrase | contains_series | E11 | 11 | 100.00% | 100.00% | 0.8182 | 81.82% | 100.00% |
| stage3_paraphrase_150 | paraphrase | contains_neither | E10_A | 139 | 30.94% | 28.78% | 0.2014 | 20.14% | 91.37% |
| stage3_paraphrase_150 | paraphrase | contains_neither | E11 | 139 | 32.37% | 31.65% | 0.2122 | 20.86% | 91.37% |
| h_full_300 | original | contains_column | E10_A | 274 | 97.81% | 96.72% | 0.8814 | 62.77% | 93.07% |
| h_full_300 | original | contains_column | E11 | 274 | 99.27% | 99.27% | 0.9161 | 67.15% | 94.53% |
| h_full_300 | original | contains_neither | E10_A | 26 | 50.00% | 50.00% | 0.3269 | 23.08% | 65.38% |
| h_full_300 | original | contains_neither | E11 | 26 | 53.85% | 50.00% | 0.2500 | 15.38% | 61.54% |
| h_lookup_150 | original | contains_series | E10_A | 148 | 85.81% | 85.81% | 0.7905 | 79.05% | 97.30% |
| h_lookup_150 | original | contains_series | E11 | 148 | 99.32% | 99.32% | 0.8851 | 88.51% | 97.97% |
| h_lookup_150 | original | contains_column | E10_A | 1 | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| h_lookup_150 | original | contains_column | E11 | 1 | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| h_lookup_150 | original | contains_neither | E10_A | 1 | 0.00% | 0.00% | 0.0000 | 0.00% | 100.00% |
| h_lookup_150 | original | contains_neither | E11 | 1 | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| dev300_300 | original | contains_neither | E10_A | 300 | 0.00% | 0.00% | NA | NA | 77.67% |
| dev300_300 | original | contains_neither | E11 | 300 | 0.33% | 0.33% | NA | NA | 78.67% |

### 6.2 Stage3 transition groups (original→paraphrase keyword change)

| Transition group | Side | Group n | Model | Raw proc | Parseable proc | Ev F1 | Semantic PF | Answer Acc |
|---|---|---:|---|---:|---:|---:|---:|---:|
| series_disappeared | original | 64 | E10_A | 93.75% | 93.75% | 0.8750 | 87.50% | 100.00% |
| series_disappeared | original | 64 | E11 | 100.00% | 100.00% | 0.9375 | 93.75% | 100.00% |
| series_disappeared | paraphrase | 64 | E10_A | 10.94% | 10.94% | 0.0781 | 7.81% | 100.00% |
| series_disappeared | paraphrase | 64 | E11 | 10.94% | 10.94% | 0.0781 | 7.81% | 100.00% |
| column_disappeared | original | 70 | E10_A | 97.14% | 97.14% | 0.8643 | 60.00% | 92.86% |
| column_disappeared | original | 70 | E11 | 98.57% | 98.57% | 0.8929 | 62.86% | 92.86% |
| column_disappeared | paraphrase | 70 | E10_A | 48.57% | 44.29% | 0.3143 | 31.43% | 85.71% |
| column_disappeared | paraphrase | 70 | E11 | 48.57% | 47.14% | 0.3357 | 32.86% | 85.71% |
| any_keyword_disappeared | original | 133 | E10_A | 96.24% | 96.24% | 0.8759 | 73.68% | 96.99% |
| any_keyword_disappeared | original | 133 | E11 | 100.00% | 100.00% | 0.9211 | 78.20% | 96.99% |
| any_keyword_disappeared | paraphrase | 133 | E10_A | 30.08% | 27.82% | 0.1955 | 19.55% | 92.48% |
| any_keyword_disappeared | paraphrase | 133 | E11 | 30.08% | 29.32% | 0.2068 | 20.30% | 92.48% |
| both_absent_original_and_paraphrase | original | 6 | E10_A | 66.67% | 66.67% | 0.4167 | 33.33% | 66.67% |
| both_absent_original_and_paraphrase | original | 6 | E11 | 50.00% | 50.00% | 0.1667 | 16.67% | 66.67% |
| both_absent_original_and_paraphrase | paraphrase | 6 | E10_A | 50.00% | 50.00% | 0.3333 | 33.33% | 66.67% |
| both_absent_original_and_paraphrase | paraphrase | 6 | E11 | 83.33% | 83.33% | 0.3333 | 33.33% | 66.67% |

Key keyword-group observations:
- Stage3 Original: `series` group n=74, parseable 90.54%→100.00%, semantic PF 85.14%→91.89%, answer 98.65%→100%; `column` group n=70, parseable 97.14%→98.57%, semantic PF 60.00%→62.86%, answer 92.86%→92.86%; `neither` group is n=6 (parseable 66.67%→50.00%, semantic PF 33.33%→16.67%; tiny group).
- Stage3 Paraphrase: only 11/150 retain `series`, none retains `column`, 139 have neither. In the `neither` group E10-A→E11 parseable is 28.78%→31.65%, semantic PF 20.14%→20.86%, Ev F1 20.14%→21.22%, answer 91.37%→91.37%; both models collapse on the 139 keyword-free paraphrases, and the 11 with `series` are 100%/81.82%/100% for both.
- Transition groups: among 64 `series_disappeared` pairs, original parseable is 93.75%→100% but paraphrase is 10.94% for both models, semantic PF 7.81% for both; among 70 `column_disappeared` pairs, original 97.14%→98.57% but paraphrase parseable 44.29%→47.14%, semantic PF 31.43%→32.86%; among 133 `any_keyword_disappeared` pairs, paraphrase parseable 27.82%→29.32%, semantic PF 19.55%→20.30%, answer 92.48% for both. In the 6 `both_absent` pairs, paraphrase parseable 50.00%→83.33% but semantic PF 33.33% for both (tiny n).
- H-full: `column` group n=274, parseable 96.72%→99.27%, semantic PF 62.77%→67.15%, answer 93.07%→94.53%; `neither` n=26, parseable 50.00%→50.00%, semantic PF 23.08%→15.38%, answer 65.38%→61.54%. H-lookup: `series` n=148, parseable 85.81%→99.32%, semantic PF 79.05%→88.51%, answer 97.30%→97.97%; 1 row `column` 100% both; 1 `neither` 0%→100% (tiny). dev300 all 300 `neither`: answer 77.67%→78.67%, raw/process tags near 0% (no process gold), so process metrics NA.
- The keyword groups are observational and unbalanced/small for several slices; they do not show a consistent keyword-specific rescue of paraphrased process behavior. Complete per-group metrics, including original expression exact/semantic and strict-format columns, are in `keyword_group_analysis.csv`.

## 7. Interpretation and claims we can/cannot make

- **No evidence of substantial naturalized generalization improvement** on Stage3 Paraphrase: parseable process coverage 34.00%→36.67% (target ≥75%, not met), Evidence F1 24.67%→25.67% (target ≥60%, not met), semantic process fidelity 24.67%→25.33% (delta +0.67pp, CI [−2.67,+4.00], p=1.0; not a significant improvement). Answer accuracy remains 92.00% on paraphrase (meets target set), 95.33% on original and 78.67% on dev300 (both meet thresholds).
- **E11 improves several seen/original diagnostics**: Stage3 Original parseable +4.67pp (CI +1.33..+8.67, McNemar p=0.039 uncorrected), Stage3 Original semantic PF +4.00pp; H-full parseable +2.33pp, Evidence F1 +2.50pp, semantic PF +3.33pp (p=0.0129); H-lookup parseable +14.0pp (p=9.54e-7), Evidence F1 +10.0pp, semantic PF +10.0pp (p=0.0015); dev300 answer +1.0pp (p=0.508). These do not translate into Stage3 paraphrase gains; the synthetic H-lookup gain is strong but is a seen diagnostic and does not substitute for an unseen naturalized evaluation.
- **Original−Paraphrase sensitivity did not shrink**: E11’s larger Original gain widens the Stage3 parseable gap slightly (58.67pp→60.67pp, DiD −2.00pp CI [−7.33,+3.33]); semantic PF gap 46.67pp→50.00pp (DiD −3.33pp CI [−8.67,+1.33]); Evidence F1 gap 59.33pp→62.00pp (DiD −2.67pp CI [−7.67,+2.33]); all CIs include 0. Do not claim E11 solved template/shortcut dependence.
- **Sensitivity 148**: conclusions unchanged (paraphrase parseable 34.46%→36.49%, semantic PF 25.00%→25.68%, both non-significant; answer 93.24% both; original answer 95.95%→96.62%).
- The keyword analysis shows the hardest residual group is paraphrases without `series`/`column` keywords (139/150), where parseable coverage remains ~29–32% and semantic PF ~20–21% for both models. Removing literal `series`/`column` wording in paraphrase is associated with the collapse, but this is observational (language change also alters length/entities and question style); no causal claim.
- **Boundaries/limitations**: Stage3, H-full, H-lookup, dev300 are seen diagnostic sets; Stage3 review was AI-assisted, not human gold; single seed/checkpoint; E10-A reused predictions were revalidated; no Clean/Official Test or ChartQAPro Holdout access; no new training or algorithm. These results do not establish real natural-user generalization or invalidate the E11 hypothesis across unseen data; they show that the current E11 seed42 checkpoint432 does not meet the exploratory process target on seen Stage3 paraphrases. No conclusion should be extended beyond these conditions.

## 8. Artifacts and verification

- `metrics.csv`, `paired_comparison.csv`, `stage3_gap_and_did.csv`, `stage3_did.csv`, `keyword_group_analysis.csv`, `target_evaluation.csv`.
- `predictions/{E10_A,E11}/{stage3_original,stage3_paraphrase,h_full,h_lookup,dev300}.jsonl` — 2,100 records with complete `raw_output` and per-item v2 fields.
- `manifest_freeze.json`, `reuse_validation.json`, `smoke_validation.json`, `evaluation_manifest.json`, `independent_recheck.json` (11/11 checks pass).
- Raw E11 inference outputs: `v7/runs/e11_eval/e11_direct_all/predictions.jsonl` (ignored weights/run directory; not uploaded).
- Primary files are reproducible from `v7/scripts/build_e11_eval_inputs.py`, `v7/scripts/evaluate_e11.py`, `v7/scripts/verify_e11_eval.py`, `v7/scripts/build_e11_eval_report.py`.
