# E10 Stage-3 paired evaluation report

Generated: 2026-12-27T01:23:52  
Data freeze commit: `879b5ee091ea6abbe50e4771aca0a2ed0a79023c`  
Status: **Stage-3 Phase C paired evaluation complete**; 600 predictions checked (2 models × original/paraphrase × 150).

## 1. Scope, boundary and verification

- **Question set**: frozen `paired_eval_150.jsonl` (150 unique parent charts; 75 lookup + 75 calculate; difference 19 / sum 19 / average 19 / ratio 18), plus strict 148 sensitivity subset excluding S3P011 and S3P080.
- **Review source**: AI-assisted review (Codex_AI_semantic_review) integrated by script. This is **not human gold** and **not a human-authored real-user question dataset**. Decisions: 132 accept, 16 revise, 2 uncertain, 0 reject; final selection: 116 suggested + 16 custom naturalizations + 18 edited_question.
- **Model / config**: E10-A and E10-B seed42 checkpoint-432 only; Qwen3-VL-2B-Instruct; BF16; SDPA; greedy (`do_sample=false`); `max_new_tokens=512`; image pixels 16777216/65536; Direct prompt exactly `{question}\nAnswer the question using the chart.`; no Plan/Evidence/Expression instruction added.
- **Inference matrix**: original 150 × 2 models reused from Stage-1 Direct only after all 150/150 identity/image/question/gold/prompt/adapter/config checks passed for each model (`reuse_validation.json`: all_reuse_ok=true); paraphrase 150 × 2 models freshly inferred (300 calls) with exact same Direct protocol; smoke 6 items/model (3 lookup + 3 calculate) passed engineering checks (`smoke_validation.json`: all_pass=true); 0 errors, 0 abnormal truncation.
- **Boundary**: no training, no E11, no extra seeds, no Clean/Official Test and no ChartQAPro Holdout access; frozen questions/gold were not modified after inference; frozen data hashes unchanged.
- **Independent recheck**: `independent_recheck.json` passed 24 checks: 600 complete predictions, one-to-one original/paraphrase mapping, 150 unique parents, fresh reparse of all raw outputs, recomputation of metrics/subgroups/paired CIs/McNemar/Holm/transitions/cross-cases/148 isolation, and manifest/file hashes (details at end).

## 2. Main metrics (n=150 unless noted)

### 2.1 Coverage, Plan, fidelity and strict format

| Model | Variant | Answer Acc | Evidence Cov | Expr Cov | E+X+A Cov | Plan Cov | Plan Acc (all n) | Plan Acc (valid Plan) | Process Fidelity | Plan-aware Fidelity | Strict Format | P+E+X+A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_A | original | 94.67% | 92.67% | 92.67% | 92.67% | 0.00% | 0.00% | NA | 63.33% | 0.00% | 92.67% | 0.00% |
| E10_A | paraphrase | 92.00% | 34.00% | 36.00% | 34.00% | 0.00% | 0.00% | NA | 18.67% | 0.00% | 34.00% | 0.00% |
| E10_B | original | 95.33% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 66.00% | 66.00% | 100.00% | 100.00% |
| E10_B | paraphrase | 88.00% | 34.00% | 43.33% | 34.00% | 43.33% | 43.33% | 100.00% | 15.33% | 15.33% | 34.00% | 34.00% |

Denominators: n=150 all-sample; valid Plan for E10-A original/paraphrase = 0/0 (conditional Plan Accuracy N/A); E10-B original/paraphrase = 150/65. Gold-process fidelity denominator is n=150 for all four rows. E10-A has no explicit Plan target; its core process metric is E+X+A and Plan-specific zeros/NA are not used to penalize it in cross-model comparisons.

### 2.2 Evidence F1, Expression exactness, conflicts and runtime

| Model | Variant | Ev F1 (all n) | Ev F1 (valid output) | Ev valid n | Expr Exact (all n) | Expr Exact (valid output) | Expr valid n | Plan-action conflict (all n) | Conflict (judgeable) | Judgeable n | Avg tokens | Avg latency ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_A | original | 0.8400 | 0.9065 | 139 | 72.00% | 77.70% | 139 | 0.00% | NA | 0 | 47.82 | 1966.6 |
| E10_A | paraphrase | 0.2467 | 0.7255 | 51 | 28.00% | 77.78% | 54 | 0.00% | NA | 0 | 25.51 | 1029.2 |
| E10_B | original | 0.8933 | 0.8933 | 150 | 76.67% | 76.67% | 150 | 0.00% | 0.00% | 150 | 55.95 | 2371.5 |
| E10_B | paraphrase | 0.1933 | 0.5686 | 51 | 29.33% | 67.69% | 65 | 0.00% | 0.00% | 65 | 30.28 | 1209.7 |

Notes: Evidence F1/Expression exactness are reported on both all-sample (missing/invalid = 0/false) and valid-output conditional denominators to avoid inflated conditional rates. Average tokens/latency for Original come from the reused Stage-1 Direct run while Paraphrase come from the fresh Stage-3 run; latency is therefore descriptive, not a controlled timing benchmark.

## 3. Subgroup metrics (exploratory; small groups are not confirmatory)

| Group | n | Model | Answer Acc orig→para | E+X+A orig→para | Process Fidelity orig→para |
|---|---:|---|---|---|---|
| Overall_150 | 150 | E10_A | 94.67% → 92.00% | 92.67% → 34.00% | 63.33% → 18.67% |
| Overall_150 | 150 | E10_B | 95.33% → 88.00% | 100.00% → 34.00% | 66.00% → 15.33% |
| Lookup_75 | 75 | E10_A | 98.67% → 100.00% | 90.67% → 22.67% | 85.33% → 17.33% |
| Lookup_75 | 75 | E10_B | 100.00% → 100.00% | 100.00% → 25.33% | 92.00% → 18.67% |
| Calculate_75 | 75 | E10_A | 90.67% → 84.00% | 94.67% → 45.33% | 41.33% → 20.00% |
| Calculate_75 | 75 | E10_B | 90.67% → 76.00% | 100.00% → 42.67% | 40.00% → 12.00% |
| Difference_19 | 19 | E10_A | 89.47% → 73.68% | 89.47% → 0.00% | 0.00% → 0.00% |
| Difference_19 | 19 | E10_B | 89.47% → 63.16% | 100.00% → 15.79% | 0.00% → 0.00% |
| Sum_19 | 19 | E10_A | 89.47% → 73.68% | 94.74% → 47.37% | 63.16% → 31.58% |
| Sum_19 | 19 | E10_B | 89.47% → 73.68% | 100.00% → 31.58% | 63.16% → 10.53% |
| Average_19 | 19 | E10_A | 89.47% → 94.74% | 94.74% → 42.11% | 78.95% → 26.32% |
| Average_19 | 19 | E10_B | 89.47% → 78.95% | 100.00% → 42.11% | 84.21% → 15.79% |
| Ratio_18 | 18 | E10_A | 94.44% → 94.44% | 100.00% → 94.44% | 22.22% → 22.22% |
| Ratio_18 | 18 | E10_B | 94.44% → 88.89% | 100.00% → 83.33% | 11.11% → 22.22% |
| Bar | 130 | E10_A | 96.15% → 93.08% | 93.85% → 30.00% | 64.62% → 16.92% |
| Bar | 130 | E10_B | 96.15% → 89.23% | 100.00% → 31.54% | 67.69% → 14.62% |
| Line | 10 | E10_A | 80.00% → 80.00% | 100.00% → 60.00% | 60.00% → 50.00% |
| Line | 10 | E10_B | 80.00% → 70.00% | 100.00% → 50.00% | 60.00% → 30.00% |
| Pie | 10 | E10_A | 90.00% → 90.00% | 70.00% → 60.00% | 50.00% → 10.00% |
| Pie | 10 | E10_B | 100.00% → 90.00% | 100.00% → 50.00% | 50.00% → 10.00% |
| Sensitivity_148 | 148 | E10_A | 95.95% → 93.24% | 93.24% → 34.46% | 64.19% → 18.92% |
| Sensitivity_148 | 148 | E10_B | 96.62% → 89.19% | 100.00% → 33.78% | 66.89% → 15.54% |

Full subgroup metrics for all 20 metrics (including conditional denominators and tokens/latency) are in `subgroup_metrics.csv`; Sensitivity_148 is analyzed separately below.

## 4. Paired transitions and cross-analysis

### 4.1 Process behavior transitions (E+X+A presence and process fidelity), n=150

| Model | Domain | Category | Count | Rate |
|---|---|---|---:|---:|
| E10_A | process_coverage_E+X+A | both_have_process | 46 | 30.67% |
| E10_A | process_coverage_E+X+A | original_has_paraphrase_no | 93 | 62.00% |
| E10_A | process_coverage_E+X+A | original_no_paraphrase_has | 5 | 3.33% |
| E10_A | process_coverage_E+X+A | both_no_process | 6 | 4.00% |
| E10_A | process_fidelity | both_correct | 21 | 14.00% |
| E10_A | process_fidelity | original_correct_paraphrase_wrong | 74 | 49.33% |
| E10_A | process_fidelity | original_wrong_paraphrase_correct | 7 | 4.67% |
| E10_A | process_fidelity | both_wrong | 48 | 32.00% |
| E10_A | answer_accuracy | both_correct | 135 | 90.00% |
| E10_A | answer_accuracy | original_correct_paraphrase_wrong | 7 | 4.67% |
| E10_A | answer_accuracy | original_wrong_paraphrase_correct | 3 | 2.00% |
| E10_A | answer_accuracy | both_wrong | 5 | 3.33% |
| E10_B | process_coverage_E+X+A | both_have_process | 51 | 34.00% |
| E10_B | process_coverage_E+X+A | original_has_paraphrase_no | 99 | 66.00% |
| E10_B | process_coverage_E+X+A | original_no_paraphrase_has | 0 | 0.00% |
| E10_B | process_coverage_E+X+A | both_no_process | 0 | 0.00% |
| E10_B | process_fidelity | both_correct | 20 | 13.33% |
| E10_B | process_fidelity | original_correct_paraphrase_wrong | 79 | 52.67% |
| E10_B | process_fidelity | original_wrong_paraphrase_correct | 3 | 2.00% |
| E10_B | process_fidelity | both_wrong | 48 | 32.00% |
| E10_B | answer_accuracy | both_correct | 130 | 86.67% |
| E10_B | answer_accuracy | original_correct_paraphrase_wrong | 13 | 8.67% |
| E10_B | answer_accuracy | original_wrong_paraphrase_correct | 2 | 1.33% |
| E10_B | answer_accuracy | both_wrong | 5 | 3.33% |

### 4.2 Answer accuracy transitions, n=150

| Model | Category | Count | Rate |
|---|---|---:|---:|
| E10_A | both_correct | 135 | 90.00% |
| E10_A | original_correct_paraphrase_wrong | 7 | 4.67% |
| E10_A | original_wrong_paraphrase_correct | 3 | 2.00% |
| E10_A | both_wrong | 5 | 3.33% |
| E10_B | both_correct | 130 | 86.67% |
| E10_B | original_correct_paraphrase_wrong | 13 | 8.67% |
| E10_B | original_wrong_paraphrase_correct | 2 | 1.33% |
| E10_B | both_wrong | 5 | 3.33% |

### 4.3 E10-B Plan transitions (E10-A has no explicit Plan target; all missing)

| Model | Transition | Count | Rate |
|---|---|---:|---:|
| E10_B | correct_to_correct | 65 | 43.33% |
| E10_B | correct_to_wrong | 0 | 0.00% |
| E10_B | correct_to_missing | 85 | 56.67% |
| E10_B | wrong_to_correct | 0 | 0.00% |
| E10_B | missing_to_correct | 0 | 0.00% |
| E10_B | other | 0 | 0.00% |

E10-B original: 150/150 valid correct Plan. E10-B paraphrase: 65/150 valid correct Plan, 85/150 Plan missing, 0 valid wrong Plan; all 65 valid Plans were correct and plan-action conflicts were 0. E10-A: 0/150 valid Plan both sides; valid-Plan conditional accuracy and judgeable conflict rate are N/A.

### 4.4 Key behavioral cross-analysis (A–F)

| Model | Case | Description | Count | Full-denom rate | Conditional numerator/denominator | Conditional rate | Condition |
|---|---|---|---:|---:|---:|---:|---|
| E10_A | A | orig process → para no process; both answers correct | 84 | 56.00% | 84/93 | 90.32% | original_has_process_and_paraphrase_no_process |
| E10_A | B | orig process → para no process; answer correct→wrong | 7 | 4.67% | 7/93 | 7.53% | original_has_process_and_paraphrase_no_process |
| E10_A | C | both have process; Evidence correct→wrong | 7 | 4.67% | 7/46 | 15.22% | both_have_process |
| E10_A | D | Evidence correct both; Expression correct→wrong | 0 | 0.00% | 0/32 | 0.00% | Evidence_correct_in_both |
| E10_A | E | Plan correct→wrong; answer correct both | 0 | 0.00% | 0/0 | NA | original_Plan_correct |
| E10_A | F | both processes correct | 21 | 14.00% | 21/139 | 15.11% | original_has_process |
| E10_B | A | orig process → para no process; both answers correct | 85 | 56.67% | 85/99 | 85.86% | original_has_process_and_paraphrase_no_process |
| E10_B | B | orig process → para no process; answer correct→wrong | 12 | 8.00% | 12/99 | 12.12% | original_has_process_and_paraphrase_no_process |
| E10_B | C | both have process; Evidence correct→wrong | 11 | 7.33% | 11/51 | 21.57% | both_have_process |
| E10_B | D | Evidence correct both; Expression correct→wrong | 0 | 0.00% | 0/27 | 0.00% | Evidence_correct_in_both |
| E10_B | E | Plan correct→wrong; answer correct both | 0 | 0.00% | 0/150 | 0.00% | original_Plan_correct |
| E10_B | F | both processes correct | 20 | 13.33% | 20/150 | 13.33% | original_has_process |

Cases C and D have different substantive denominators: C is over rows where both sides have E+X+A process; D is over rows where Evidence is correct on both sides. Case E is 0 because E10-B paraphrases never switch to a valid wrong Plan; instead 85/150 Plans disappear (correct→missing). Representative rows (first 3 per model/case in frozen order) with full raw outputs are in `case_studies.csv`.

## 5. Paired statistical comparisons (Paraphrase − Original)

Bootstrap: 10,000 paired resamples of `parent_chart_id` clusters (seed=42; 95% percentile CI). Binary metrics use exact two-sided McNemar tests on discordant pairs. Primary tests pre-specified as E10-A and E10-B E+X+A coverage deltas; Holm correction across those two tests is applied at scope 150. Other tests are exploratory.

### 5.1 Scope 150 (main analysis)

| Metric | E10-A orig → para | E10-A Δ [95% CI] | E10-A p | E10-B orig → para | E10-B Δ [95% CI] | E10-B p |
|---|---:|---|---:|---:|---|---:|
| Answer Accuracy | 94.67% → 92.00% | -2.67% [-6.67%, 1.33%] | 0.3438 | 95.33% → 88.00% | -7.33% [-12.67%, -2.67%] | 0.0074 |
| E+X+A Coverage | 92.67% → 34.00% | -58.67% [-67.33%, -50.00%] | 4.52e-22 | 100.00% → 34.00% | -66.00% [-73.33%, -58.67%] | 3.16e-30 |
| Evidence F1 (all n) | 84.00% → 24.67% | -59.33% [-68.01%, -50.33%] | continuous | 89.33% → 19.33% | -70.00% [-77.33%, -62.33%] | continuous |
| Process Fidelity | 63.33% → 18.67% | -44.67% [-54.00%, -35.33%] | 3.17e-15 | 66.00% → 15.33% | -50.67% [-59.33%, -42.00%] | 3.80e-20 |
| Plan Coverage | 0.00% → 0.00% | 0.00% [0.00%, 0.00%] | 1.0000 | 100.00% → 43.33% | -56.67% [-64.67%, -48.67%] | 5.17e-26 |
| Plan-aware Process Fidelity | 0.00% → 0.00% | 0.00% [0.00%, 0.00%] | 1.0000 | 66.00% → 15.33% | -50.67% [-59.33%, -42.00%] | 3.80e-20 |

Primary Holm-adjusted p-values at scope 150: E10-A E+X+A = 4.5236497809156325e-22; E10-B E+X+A = 6.310887241768095e-30. Unadjusted exact McNemar p-values: E10-A 4.5236497809156325e-22, E10-B 3.1554436208840472e-30.

Additional exploratory 150 comparisons: Evidence Coverage delta E10-A −58.67pp / E10-B −66.00pp; Expression Coverage −56.67pp / −56.67pp; Expression Exact all-n −44.00pp / −47.33pp; Strict Format −58.67pp / −66.00pp; Plan-action conflict 0 for both (E10-A N/A judgeable; E10-B 0/150 original and 0/65 judgeable paraphrase); Unit Accuracy −2.67pp / −7.33pp. See `paired_comparison.csv` for all exact CIs and counts.

### 5.2 Cross-model sensitivity difference-in-differences (150)

Definition: `(E10-B paraphrase − E10-B original) − (E10-A paraphrase − E10-A original)` using the same parent clusters; descriptive, no multiplicity correction.

| Metric | E10-A Δ | E10-B Δ | DID (B − A) | 95% CI |
|---|---:|---:|---:|---|
| Answer Accuracy | -2.67% | -7.33% | -4.67% | [-9.33%, 0.00%] |
| E+X+A Coverage | -58.67% | -66.00% | -7.33% | [-14.00%, -0.67%] |
| Evidence F1 (all n) | -59.33% | -70.00% | -10.67% | [-17.00%, -4.33%] |
| Process Fidelity | -44.67% | -50.67% | -6.00% | [-12.00%, 0.00%] |
| Plan Coverage | 0.00% | -56.67% | -56.67% | [-64.67%, -48.67%] |
| Plan-aware Fidelity | 0.00% | -50.67% | -50.67% | [-59.33%, -42.00%] |

The cross-model DID is negative for E+X+A and Evidence F1 with CIs below 0 (E10-B somewhat more sensitive on those), while Answer Accuracy and Process Fidelity CIs include 0. Plan-specific rows for E10-A are not substantively comparable because E10-A has no Plan training target (its Plan values are 0), so the Plan rows mainly reflect E10-B Plan disappearance.

### 5.3 Sensitivity 148 subset

| Metric | E10-A orig → para | E10-A Δ [95% CI] | E10-A p | E10-B orig → para | E10-B Δ [95% CI] | E10-B p |
|---|---:|---|---:|---:|---|---:|
| Answer Accuracy | 95.95% → 93.24% | -2.70% [-6.76%, 1.35%] | 0.3438 | 96.62% → 89.19% | -7.43% [-12.84%, -2.70%] | 0.0074 |
| E+X+A Coverage | 93.24% → 34.46% | -58.78% [-67.57%, -49.32%] | 8.59e-22 | 100.00% → 33.78% | -66.22% [-73.65%, -58.78%] | 6.31e-30 |
| Evidence F1 (all n) | 85.14% → 25.00% | -60.14% [-68.92%, -51.01%] | continuous | 90.20% → 19.59% | -70.61% [-78.04%, -62.84%] | continuous |
| Process Fidelity | 64.19% → 18.92% | -45.27% [-54.73%, -35.81%] | 3.17e-15 | 66.89% → 15.54% | -51.35% [-60.14%, -42.57%] | 3.80e-20 |
| Plan Coverage | 0.00% → 0.00% | 0.00% [0.00%, 0.00%] | 1.0000 | 100.00% → 42.57% | -57.43% [-65.54%, -49.32%] | 5.17e-26 |
| Plan-aware Process Fidelity | 0.00% → 0.00% | 0.00% [0.00%, 0.00%] | 1.0000 | 66.89% → 15.54% | -51.35% [-60.14%, -42.57%] | 3.80e-20 |

Within-scope Holm p-values for the two E+X+A primary tests at 148: E10-A 8.590765687358437e-22; E10-B 1.262177448353619e-29. Results are materially unchanged after excluding the two uncertain items. Full 148 comparisons are in `sensitivity_148.csv`; 148 cross-model DID intervals are in `bootstrap_results.csv`.

## 6. Lexical change and behavior (exploratory, not causal)

| Model | Jaccard quartile (n) | Mean Jaccard | E+X+A orig → para | Δ E+X+A | Loss count (rate) |
|---|---|---:|---:|---:|---:|
| E10_A | Q1_lowest_similarity (40) | 0.225 | 90.00% → 15.00% | -75.00% | 30 (75.00%) |
| E10_B | Q1_lowest_similarity (40) | 0.225 | 100.00% → 25.00% | -75.00% | 30 (75.00%) |
| E10_A | Q2_low_mid_similarity (36) | 0.347 | 88.89% → 30.56% | -58.33% | 25 (69.44%) |
| E10_B | Q2_low_mid_similarity (36) | 0.347 | 100.00% → 30.56% | -69.44% | 25 (69.44%) |
| E10_A | Q3_high_mid_similarity (40) | 0.441 | 95.00% → 27.50% | -67.50% | 28 (70.00%) |
| E10_B | Q3_high_mid_similarity (40) | 0.441 | 100.00% → 30.00% | -70.00% | 28 (70.00%) |
| E10_A | Q4_highest_similarity (34) | 0.606 | 97.06% → 67.65% | -29.41% | 10 (29.41%) |
| E10_B | Q4_highest_similarity (34) | 0.606 | 100.00% → 52.94% | -47.06% | 16 (47.06%) |

Word-length change (final − original) groups:

| Model | Group (n) | E+X+A Δ | Loss rate |
|---|---|---:|---:|
| E10_A | Shorter (114) | -70.18% | 73.68% |
| E10_B | Shorter (114) | -75.44% | 75.44% |
| E10_A | Same_length (7) | -42.86% | 42.86% |
| E10_B | Same_length (7) | -42.86% | 42.86% |
| E10_A | Longer (29) | -17.24% | 20.69% |
| E10_B | Longer (29) | -34.48% | 34.48% |

Spearman associations (all 150, exploratory):
- E10_A: Jaccard(original, final) vs E+X+A delta ρ=0.285106, p=0.000406 (higher similarity ↔ less negative delta).
- E10_B: Jaccard(original, final) vs E+X+A delta ρ=0.220255, p=0.006762 (higher similarity ↔ less negative delta).

Operation and chart-type summaries are in `lexical_sensitivity.csv`; the largest E+X+A drops appear for difference (E10-A −89.5pp; E10-B −84.2pp) and lookup (E10-A −68.0pp; E10-B −74.7pp), with smaller drops for ratio (E10-A −5.6pp; E10-B −16.7pp) and for the 10-item line/pie groups. Paraphrases are on average shorter (mean length change −2.3 words; 114/150 shorter), and lexical similarity is correlated with length change, operation and chart type. These are descriptive associations; none is a causal estimate, and higher-similarity questions still show substantial process loss.

## 7. Interpretation relative to the shortcut hypothesis

**Observed pattern in one sentence**: Replacing the synthetic question wording with semantically equivalent naturalized wording causes a massive collapse in process/Evidence/Expression coverage and process fidelity for both models, while final-answer accuracy is relatively stable for E10-A and declines modestly but significantly for E10-B.

Relative to the pre-specified interpretations:
- **Closest to Case 1, with a partial Case 2 component for E10-B.** E10-A: E+X+A coverage −58.7pp (95% CI −67.3 to −50.0; Holm p≈4.5e-22), Process Fidelity −44.7pp, Evidence F1 (all n) −59.3pp, while Answer Accuracy −2.7pp (CI −6.7 to +1.3; exact McNemar p=0.344) is not statistically distinguishable from stable. E10-B: E+X+A −66.0pp (CI −73.3 to −58.7; Holm p≈6.3e-30), Process Fidelity −50.7pp, Evidence F1 (all n) −70.0pp, and Answer Accuracy −7.3pp (CI −12.7 to −2.7; p=0.0074) also declines.
- **Not Case 3 or Case 4.** Process coverage is not stable (Case 3), nor are all core metrics stable (Case 4). Evidence may disappear together with the process rather than only becoming semantically wrong inside retained process: among items retaining both processes, C shows 7/46 (E10-A) and 11/51 (E10-B) Evidence correct→wrong; D is 0 in both, so Expression rarely breaks while Evidence remains correct.
- **Shortcut-learning support**: These results strongly support the narrower claim that **whether and how the models emit a structured process is heavily conditioned on the synthetic question surface form**, even when image, parent chart, operands/entities/years, units, operation direction and gold answers are held fixed. The answer/process decoupling is particularly clear for E10-A lookup (Answer 98.7%→100%; E+X+A 90.7%→22.7%) and for E10-B lookup (Answer 100%→100%; E+X+A 100%→25.3%). The hypothesis is **not** established as a complete explanation of model behavior: E10-B also loses some answer accuracy, the paraphrases change length/style and are AI-generated/synthetic, and this is a single-seed diagnostic with no claim about real natural-user questions or a unique causal mechanism.
- **Mechanistic nuance**: E10-B Plan behavior is omission rather than incorrect planning: 65/150 paraphrases retain an explicit Plan (all 65 correct), 85/150 lose Plan entirely, 0 become valid-wrong Plan; plan-action conflicts remain 0. E10-B Plan coverage drops 56.7pp, and process fidelity/plan-aware fidelity drops 50.7pp. E10-A has no explicit Plan coverage (0/150), so its core metric is E+X+A; missing Plan was never counted as joint process success or used to diminish its E+X+A coverage.

## 8. Anomalies, limitations and unresolved issues

- **AI-assisted review is not human gold**: review decisions came from Codex_AI_semantic_review; S3P011 (`visual_precision_risk`) and S3P080 (`source_field_risk`) remain `uncertain`, were retained in 150, and excluded only from the 148 sensitivity subset; no uncertain item was auto-labeled as human-accepted. Residual semantic-equivalence risk remains.
- **Dataset scope**: the evaluation controls only wording of synthetic H lookup/calculate questions with provided gold process fields; it cannot be equated with generalization to real natural questions or full answer/process behavior on other distributions.
- **Causal caution**: lexical similarity is associated with process-coverage drop (Spearman ρ≈0.29 E10-A, 0.22 E10-B), but paraphrases also differ in length, operation mix and chart-type mix; these confounders were not experimentally controlled. Correlations are exploratory and not causal. Even the highest-similarity Jaccard quartile still shows process loss (E10-A 29.4%; E10-B 47.1%).
- **Single seed and model scope**: only E10-A and E10-B seed42 checkpoint-432 were evaluated; no extra seeds, training, E11, or final test/holdout access. Replication across seeds/checkpoints is an unresolved next step.
- **Protocol/latency caveats**: original predictions were reused from Stage-1 Direct only after exact identity/prompt/adapter/decode/image preprocessing checks; paraphrase predictions are fresh. Original latency/token values come from Stage-1 and paraphrase values from Stage-3, so latency comparisons are descriptive rather than a controlled benchmark; no abnormal truncation or inference errors occurred (all 600 records valid).
- **Metric edge cases**: E10-A Plan-specific metrics are 0/NA because it has no explicit Plan training; E10-B valid-Plan conditioning has n=65 after paraphrase (and n=150 original), so Plan Accuracy (valid Plan) is 100% on a selected subset and should not be read as Plan coverage. Evidence F1/Expression exactness are reported both all-sample and valid-output conditional to avoid misleading conditional inflation.
- **No remaining inference/engineering blocker**: frozen data hashes passed; all 600 records present; independent recheck all 24 checks passed. Only interpretation/generalization limitations above remain.

## 9. Artifacts

- `evaluation_manifest.json` — config, model/adapter hashes, freeze commit/hashes, reuse/smoke validation, metric definitions, output hashes.
- `predictions/` — 4 JSONL files, 600 records with full `raw_output` and metadata (`E10_A_original.jsonl`, `E10_A_paraphrase.jsonl`, `E10_B_original.jsonl`, `E10_B_paraphrase.jsonl`).
- `metrics.csv`, `subgroup_metrics.csv`, `paired_comparison.csv`, `bootstrap_results.csv`, `sensitivity_148.csv`, `process_transition.csv`, `plan_transition.csv`, `behavior_cross_analysis.csv`, `lexical_sensitivity.csv`, `case_studies.csv`.
- Figures: `fig1_process_coverage_original_vs_paraphrase.png`, `fig2_answer_accuracy_and_process_correctness.png`, `fig3_process_transition_matrix.png`.
- `independent_recheck.json` — independent fresh-parse recomputation and integrity checks (24/24 pass).
- Freeze provenance: `v6/reports/e10_stage3/final_data_audit/freeze_commit.json`; freeze commit `879b5ee091ea6abbe50e4771aca0a2ed0a79023c`; final question files SHA256 unchanged.

