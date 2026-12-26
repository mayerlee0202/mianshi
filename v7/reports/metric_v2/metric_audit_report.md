# E10 / Metric v2 audit report: raw generation vs parseable process and semantic expression evaluation

Status: **Phase A evaluator correction + Phase B historical re-scoring complete (CPU only; no model load/re-inference).** All historical files in `v6/` remain untouched; v2 fields are additive and existing metrics were retained.

## 1. Scope and integrity

- Inputs: E10 Stage-3 frozen 600 predictions (`v6/reports/e10_stage3/paired_eval/predictions/`), Stage-1 27 prediction files (E9, E10-A, E10-B × H-full/H-lookup/dev300 × Direct/P2/P3), and Stage-2 D3/D4 recovered raw outputs (18 files). No GPU/model loading was performed.
- Metric implementation: `v7/scripts/metric_v2.py`; definitions: `metric_definition.md`; unit tests: 22/22 pass (`unit_test_results.txt`); independent recheck: **10/10 checks pass** (`independent_recheck.json`).
- Frozen data and historical v6 evaluation files were read only; no v4/v5/v6 frozen data, labels, or model weights were modified. Natural dev300 rows without gold Evidence/Expression remain NA for process-quality metrics, not zero.

## 2. Raw tag generation vs parseable process (expected check)

| Model | Variant | Raw process | Parseable process | Raw plan process | Strict format | Parse failure given generated |
|---|---|---:|---:|---:|---:|---|
| E10_A | original | 139/150 (92.67%) | 139/150 (92.67%) | 0/150 (0.00%) | 92.67% | 0/139 (0.00%) |
| E10_A | paraphrase | 54/150 (36.00%) | 51/150 (34.00%) | 0/150 (0.00%) | 34.00% | 3/54 (5.56%) |
| E10_B | original | 150/150 (100.00%) | 150/150 (100.00%) | 150/150 (100.00%) | 100.00% | 0/150 (0.00%) |
| E10_B | paraphrase | 65/150 (43.33%) | 51/150 (34.00%) | 65/150 (43.33%) | 34.00% | 14/65 (21.54%) |

Expected check: E10-A Original raw 139/150 and E10-A Paraphrase raw 54/150 (parseable 51/150), E10-B Original raw 150/150, E10-B Paraphrase raw 65/150 (parseable 51/150) — **all match exactly**. E10-A Paraphrase has 3 complete-tag outputs with field parse failure (5.56% conditional); E10-B Paraphrase has 14/65 (21.54%) due to complete tags whose Evidence fields fail the frozen parser (e.g. missing series/extra unit fields).

Raw coverage counts complete open/close tag pairs only; duplicates and order anomalies are recorded separately (`raw_tag_duplicate_count`, `raw_tag_order_anomaly_count`) and do not silently replace historical `strict_format_rate`. Raw plan tag coverage is 0 for E10-A and 150→65 for E10-B, matching raw plan generation rather than valid-plan coverage.

## 3. Stage-3 Metric v2 (Overall and prespecified groups)

### 3.1 Overall n=150

| Model | Variant | Raw Proc | Parse Proc | Strict | Ev F1 | Orig Expr Exact | Aligned Expr Exact | Semantic Expr | Instance Expr | Orig PF | Semantic PF | Sem Plan-aware PF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_A | original | 92.67% | 92.67% | 92.67% | 0.8400 | 53.33% | 37.33% | 58.67% | 86.67% | 63.33% | 71.33% | 0.00% |
| E10_A | paraphrase | 36.00% | 34.00% | 34.00% | 0.2467 | 33.33% | 22.67% | 32.00% | 41.33% | 18.67% | 24.67% | 0.00% |
| E10_B | original | 100.00% | 100.00% | 100.00% | 0.8933 | 53.33% | 36.00% | 60.00% | 89.33% | 66.00% | 75.33% | 75.33% |
| E10_B | paraphrase | 43.33% | 34.00% | 34.00% | 0.1933 | 32.00% | 16.00% | 17.33% | 33.33% | 15.33% | 18.00% | 18.00% |

Expression metrics use the 75 calculate items as denominator; lookup empty-expression accuracy is separate (E10-A 68/75 orig, 17/75 para; E10-B 75/75 orig, 20/75 para). Semantic expression requires valid `aligned` variable mapping; original exact strings whose Evidence cannot be aligned are recorded separately as `original_exact_but_alignment_failed` and are not counted as semantic successes.

### 3.2 Group breakdown (raw process → parseable process; semantic process fidelity)

| Group | n | Model | Raw orig→para | Parseable orig→para | Semantic PF orig→para |
|---|---:|---|---|---|---|
| Overall_150 | 150 | E10_A | 92.67% → 36.00% | 92.67% → 34.00% | 71.33% → 24.67% |
| Overall_150 | 150 | E10_B | 100.00% → 43.33% | 100.00% → 34.00% | 75.33% → 18.00% |
| Lookup_75 | 75 | E10_A | 90.67% → 22.67% | 90.67% → 22.67% | 85.33% → 17.33% |
| Lookup_75 | 75 | E10_B | 100.00% → 26.67% | 100.00% → 25.33% | 92.00% → 18.67% |
| Calculate_75 | 75 | E10_A | 94.67% → 49.33% | 94.67% → 45.33% | 57.33% → 32.00% |
| Calculate_75 | 75 | E10_B | 100.00% → 60.00% | 100.00% → 42.67% | 58.67% → 17.33% |
| Difference_19 | 19 | E10_A | 89.47% → 0.00% | 89.47% → 0.00% | 0.00% → 0.00% |
| Difference_19 | 19 | E10_B | 100.00% → 42.11% | 100.00% → 15.79% | 0.00% → 0.00% |
| Sum_19 | 19 | E10_A | 94.74% → 52.63% | 94.74% → 47.37% | 63.16% → 31.58% |
| Sum_19 | 19 | E10_B | 100.00% → 52.63% | 100.00% → 31.58% | 63.16% → 10.53% |
| Average_19 | 19 | E10_A | 94.74% → 52.63% | 94.74% → 42.11% | 78.95% → 26.32% |
| Average_19 | 19 | E10_B | 100.00% → 52.63% | 100.00% → 42.11% | 84.21% → 15.79% |
| Ratio_18 | 18 | E10_A | 100.00% → 94.44% | 100.00% → 94.44% | 88.89% → 72.22% |
| Ratio_18 | 18 | E10_B | 100.00% → 94.44% | 100.00% → 83.33% | 88.89% → 44.44% |

All group metrics (including Evidence F1, original/aligned/semantic/instance expression accuracy, original PF/Plan-aware PF) are in `stage3_metrics_v2.csv`. Small operation groups (n=18–19) are exploratory.

### 3.3 Paired Original → Paraphrase changes (Overall 150; bootstrap 10k parent clusters, seed 42)

| Model | Metric | Original | Paraphrase | Δ (para−orig) [95% CI] | exact McNemar p |
|---|---|---:|---:|---|---:|
| E10_A | raw_process_coverage | 92.67% | 36.00% | -56.67% [-65.33%, -48.00%] | 3.09e-21 |
| E10_A | parseable_process_coverage | 92.67% | 34.00% | -58.67% [-67.33%, -50.00%] | 4.52e-22 |
| E10_A | strict_format_rate | 92.67% | 34.00% | -58.67% [-67.33%, -50.00%] | 4.52e-22 |
| E10_A | evidence_f1 | 84.00% | 24.67% | -59.33% [-68.01%, -50.33%] | continuous |
| E10_A | original_expression_exact_accuracy | 53.33% | 33.33% | -20.00% [-30.67%, -9.33%] | 7.29e-04 |
| E10_A | aligned_expression_exact_accuracy | 37.33% | 22.67% | -14.67% [-24.00%, -5.33%] | 0.0074 |
| E10_A | expression_semantic_accuracy | 58.67% | 32.00% | -26.67% [-38.67%, -14.67%] | 8.80e-05 |
| E10_A | expression_instance_accuracy | 86.67% | 41.33% | -45.33% [-57.33%, -33.33%] | 1.08e-09 |
| E10_A | original_process_fidelity | 63.33% | 18.67% | -44.67% [-54.00%, -35.33%] | 3.17e-15 |
| E10_A | plan_aware_process_fidelity | 0.00% | 0.00% | 0.00% [0.00%, 0.00%] | 1.0000 |
| E10_A | semantic_process_fidelity | 71.33% | 24.67% | -46.67% [-56.00%, -37.33%] | 1.57e-16 |
| E10_A | semantic_plan_aware_fidelity | 0.00% | 0.00% | 0.00% [0.00%, 0.00%] | 1.0000 |
| E10_B | raw_process_coverage | 100.00% | 43.33% | -56.67% [-64.67%, -48.67%] | 5.17e-26 |
| E10_B | parseable_process_coverage | 100.00% | 34.00% | -66.00% [-73.33%, -58.67%] | 3.16e-30 |
| E10_B | strict_format_rate | 100.00% | 34.00% | -66.00% [-73.33%, -58.67%] | 3.16e-30 |
| E10_B | evidence_f1 | 89.33% | 19.33% | -70.00% [-77.33%, -62.33%] | continuous |
| E10_B | original_expression_exact_accuracy | 53.33% | 32.00% | -21.33% [-32.00%, -10.67%] | 4.02e-04 |
| E10_B | aligned_expression_exact_accuracy | 36.00% | 16.00% | -20.00% [-29.33%, -10.67%] | 2.75e-04 |
| E10_B | expression_semantic_accuracy | 60.00% | 17.33% | -42.67% [-54.67%, -30.67%] | 4.07e-09 |
| E10_B | expression_instance_accuracy | 89.33% | 33.33% | -56.00% [-68.00%, -44.00%] | 4.55e-13 |
| E10_B | original_process_fidelity | 66.00% | 15.33% | -50.67% [-59.33%, -42.00%] | 3.80e-20 |
| E10_B | plan_aware_process_fidelity | 66.00% | 15.33% | -50.67% [-59.33%, -42.00%] | 3.80e-20 |
| E10_B | semantic_process_fidelity | 75.33% | 18.00% | -57.33% [-65.33%, -49.33%] | 5.75e-25 |
| E10_B | semantic_plan_aware_fidelity | 75.33% | 18.00% | -57.33% [-65.33%, -49.33%] | 5.75e-25 |

Full group/scope paired rows (including Sensitivity_148) are in `stage3_paired_comparison_v2.csv`.

## 4. Variable alignment and semantic recovery cases

- Stage-3 calculate alignment status (n=75 each): E10-A original 60 aligned / 15 failed / 0 ambiguous; E10-A paraphrase 24 aligned / 51 failed / 0 ambiguous; E10-B original 62 aligned / 13 failed / 0 ambiguous; E10-B paraphrase 14 aligned / 61 failed / 0 ambiguous. Ambiguous cases were not forced; failures remain explicit.
- Semantic recovery (original exact false → semantic true) counts vs expected minimum:

| Model | Variant | Recovered semantic cases | Expected minimum | All ratio variable-swap? |
|---|---|---:|---:|---|
| E10_A | original | 12 | 9 | True |
| E10_A | paraphrase | 9 | 4 | True |
| E10_B | original | 14 | 10 | True |
| E10_B | paraphrase | 4 | 3 | True |

All 39 recovery cases are **ratio variable swaps** where predicted Evidence entities are in the opposite variable order and the expression is `b/a`, mapping to gold `a/b`; every mapping is a bijective category+series+unit+value match. Examples:

| Model | Variant | Pair | Gold expr | Pred expr | Mapping | Reason |
|---|---|---|---|---|---|---|
| E10_A | original | S3P009 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P032 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P038 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P042 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P046 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P069 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P075 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P095 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P121 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P132 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P136 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |
| E10_A | original | S3P140 | `a/b` | `b/a` | `{"a": "b", "b": "a"}` | variable_alignment_exact |

Per-question details for all 39 are in `semantic_recovery_cases.csv`; alignment/failure/abs/instance-only diagnostic rows (255 rows) are in `expression_alignment_cases.csv`. Counts exceed the stated minimum (9/4/10/3); rules were not tuned to match expected counts. Additional recovered cases are the same verified ratio variable-swap rule, not looser matching.

### 4.1 Score-rule recovery vs model capability

- These 39 recoveries are **scoring-rule corrections**, not model capability improvements; raw outputs are unchanged. Original `process_fidelity` vs `semantic_process_fidelity` (Overall 150): E10-A original 63.33%→71.33% (+8.00pp; 95/150→107/150), E10-A paraphrase 18.67%→24.67% (+6.00pp; 28→37), E10-B original 66.00%→75.33% (+9.33pp; 99→113), E10-B paraphrase 15.33%→18.00% (+2.67pp; 23→27).
- Semantic expression accuracy is not simply exact accuracy: safe entity alignment is required. Of originally exact expression strings, some have malformed/swapped Evidence fields and are `original_exact_but_alignment_failed` (8 A-orig, 10 A-para, 9 B-orig, 15 B-para), so they are not counted as semantic successes. This preserves the distinction between surface expression match and justified entity mapping.

## 5. Mathematical semantics vs current-instance numeric agreement

- Stage-3 instance-correct count is much larger than semantic-expression-correct count: e.g. E10-A original instance 86.67% vs semantic expression 58.67%; E10-B original 89.33% vs 60.00%. Instance-only rows (instance true, semantic false) are 21/7/22/12 for E10-A-original/paraphrase and E10-B-original/paraphrase (calculate n=75).
- `abs_difference_variant` occurs 17/0/19/3 times among Stage-3 calculate outputs for E10-A-original/paraphrase and E10-B-original/paraphrase. `abs(a-b)` is semantically distinct from directed `a-b` even when the current numeric result happens to match; it is never promoted to semantic equivalence by this evaluator.

## 6. Difference-direction audit (audit only; no labels changed)

| Source | Model | Prompt | n diff | a>b | a<b | a=b | Gold a-b | Gold abs(a-b) | NL direction explicit | Pred abs count | Rate all diff | Rate valid expr |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E10-A training synthetic | - | - | 293 | 216 | 77 | 0 | 0 | 293 | 143 | - | - | - |
| H-full gold | - | - | 76 | 76 | 0 | 0 | 76 | 0 | 2 | - | - | - |
| Stage3 difference (original question) | - | - | 19 | 19 | 0 | 0 | 19 | 0 | 0 | - | - | - |
| Stage3 difference (paraphrase question) | - | - | 19 | 19 | 0 | 0 | 19 | 0 | 19 | - | - | - |
| stage1_h_full_predictions | E9 | direct | 76 | - | - | - | - | - | - | 65 | 85.53% | 100.00% |
| stage1_h_full_predictions | E9 | p2 | 76 | - | - | - | - | - | - | 49 | 64.47% | 64.47% |
| stage1_h_full_predictions | E9 | p3 | 76 | - | - | - | - | - | - | 0 | 0.00% | 0.00% |
| stage1_h_full_predictions | E10_A | direct | 76 | - | - | - | - | - | - | 66 | 86.84% | 100.00% |
| stage1_h_full_predictions | E10_A | p2 | 76 | - | - | - | - | - | - | 68 | 89.47% | 89.47% |
| stage1_h_full_predictions | E10_A | p3 | 76 | - | - | - | - | - | - | 0 | 0.00% | - |
| stage1_h_full_predictions | E10_B | direct | 76 | - | - | - | - | - | - | 76 | 100.00% | 100.00% |
| stage1_h_full_predictions | E10_B | p2 | 76 | - | - | - | - | - | - | 46 | 60.53% | 60.53% |
| stage1_h_full_predictions | E10_B | p3 | 76 | - | - | - | - | - | - | 0 | 0.00% | 0.00% |
| stage2_h_full_predictions | E9 | D3 | 76 | - | - | - | - | - | - | 45 | 59.21% | 93.75% |
| stage2_h_full_predictions | E9 | D4 | 76 | - | - | - | - | - | - | 0 | 0.00% | 0.00% |
| stage2_h_full_predictions | E10_A | D3 | 76 | - | - | - | - | - | - | 75 | 98.68% | 98.68% |
| stage2_h_full_predictions | E10_A | D4 | 76 | - | - | - | - | - | - | 54 | 71.05% | 72.97% |
| stage2_h_full_predictions | E10_B | D3 | 76 | - | - | - | - | - | - | 19 | 25.00% | 95.00% |
| stage2_h_full_predictions | E10_B | D4 | 76 | - | - | - | - | - | - | 53 | 69.74% | 98.15% |
| stage3_difference_E10_A_original | E10_A | Direct | 19 | - | - | - | - | - | - | 17 | 89.47% | 100.00% |
| stage3_difference_E10_A_paraphrase | E10_A | Direct | 19 | - | - | - | - | - | - | 0 | 0.00% | - |
| stage3_difference_E10_B_original | E10_B | Direct | 19 | - | - | - | - | - | - | 19 | 100.00% | 100.00% |
| stage3_difference_E10_B_paraphrase | E10_B | Direct | 19 | - | - | - | - | - | - | 3 | 15.79% | 37.50% |

**Key risk finding**: E10-A training synthetic difference has 293 `abs(a-b)` targets (216 a>b, 77 a<b, 0 a=b; no `a-b` targets); H-full has 76 directed `a-b` targets all with a>b (stage-3 difference subset 19 also all a>b); H-full natural-language direction is explicit in only 2/76, while stage-3 paraphrased difference questions explicitly mark direction in 19/19. Existing models frequently emit `abs(a-b)` on H-full/Stage-3 differences (e.g. E10-B Direct H-full 76/76; E10-A Direct 66/76; E10-B Stage-3 original 19/19; E10-B Stage-3 paraphrase 3/19). Thus the training target cannot teach directed subtraction vs absolute difference, and current-instance agreement cannot be treated as semantic equality. This is an audit finding only; no difference samples or labels were modified in this phase.

## 7. Common-subset analysis (fixed composition check)

| Model | Common subset | n pairs | n metric | Answer orig→para | Evidence F1 orig→para | Semantic expr orig→para | Original PF orig→para | Semantic PF orig→para |
|---|---|---:|---:|---|---|---|---|---|
| E10_A | both_raw_process_generated | 49 | 49 | 91.84% → 93.88% | 0.8571 → 0.6939 | 83.33% → 63.89% | 59.18% → 51.02% | 81.63% → 69.39% |
| E10_A | both_parseable_evidence | 46 | 46 | 93.48% → 95.65% | 0.8696 → 0.7391 | 84.85% → 69.70% | 58.70% → 54.35% | 82.61% → 73.91% |
| E10_A | both_evidence_correct | 32 | 32 | 96.88% → 100.00% | 1.0000 → 1.0000 | 100.00% → 100.00% | 65.62% → 71.88% | 96.88% → 100.00% |
| E10_B | both_raw_process_generated | 65 | 65 | 89.23% → 83.08% | 0.8231 → 0.4462 | 64.44% → 28.89% | 47.69% → 35.38% | 67.69% → 41.54% |
| E10_B | both_parseable_evidence | 51 | 51 | 90.20% → 92.16% | 0.7843 → 0.5686 | 68.75% → 40.62% | 50.98% → 45.10% | 72.55% → 52.94% |
| E10_B | both_evidence_correct | 27 | 27 | 100.00% → 100.00% | 1.0000 → 1.0000 | 92.31% → 92.31% | 74.07% → 81.48% | 96.30% → 96.30% |

On the fixed **both raw process generated** subset (n=49 E10-A, 65 E10-B), Evidence F1 and semantic process fidelity still decline (E10-A evidence F1 85.71%→69.39%, semantic PF 81.63%→69.39%; E10-B 82.31%→44.62%, semantic PF 67.69%→41.54%), so the Overall drop is not solely composition of which rows generate tags. On the tiny **both evidence correct** subset (n=32/27), quality is high and semantic PF is roughly stable (E10-A 96.88%→100%; E10-B 96.30%→96.30%). Small common subsets are descriptive; no causal claim.

## 8. Historical re-scoring summary (no re-inference)

`historical_metrics.csv` has 45 rows: 27 Stage-1 combinations (3 models × 3 datasets × Direct/P2/P3) and 18 Stage-2 D3/D4 combinations (3 models × 2 prompts × 3 datasets). Natural dev300 rows have NA process-quality metrics (no gold Evidence/Expression). Representative rows:

| Stage | Model | Dataset | Prompt | n | Raw proc | Parseable | Strict | Ev F1 | Orig Expr Exact | Semantic Expr | Instance | Orig PF | Semantic PF |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stage1 | E10_A | h_full | direct | 300 | 93.67% | 92.67% | 92.67% | 0.8333 | 52.67% | 59.67% | 84.67% | 43.67% | 59.33% |
| stage1 | E10_A | h_lookup | direct | 150 | 85.33% | 85.33% | 85.33% | 0.7867 | NA | NA | NA | 78.67% | 78.67% |
| stage1 | E10_B | h_full | direct | 300 | 99.67% | 99.67% | 99.67% | 0.8683 | 53.33% | 62.67% | 91.33% | 43.67% | 61.67% |
| stage1 | E10_B | h_lookup | direct | 150 | 99.33% | 99.33% | 99.33% | 0.8933 | NA | NA | NA | 89.33% | 89.33% |
| stage1 | E10_A | h_full | p2 | 300 | 98.67% | 96.33% | 94.00% | 0.7883 | 72.67% | 54.33% | 87.33% | 54.33% | 54.00% |
| stage1 | E10_A | h_lookup | p2 | 150 | 98.67% | 92.00% | 92.00% | 0.7111 | NA | NA | NA | 42.00% | 42.00% |
| stage1 | E10_B | h_full | p2 | 300 | 100.00% | 98.33% | 95.67% | 0.8367 | 73.67% | 64.33% | 88.67% | 58.33% | 62.67% |
| stage1 | E10_B | h_lookup | p2 | 150 | 100.00% | 51.33% | 51.33% | 0.7778 | NA | NA | NA | 4.67% | 4.67% |
| stage2 | E10_A | h_full | D3 | 300 | 77.33% | 73.33% | 0.00% | 0.6033 | 58.00% | 44.67% | 79.00% | 0.00% | 0.00% |
| stage2 | E10_A | h_full | D4 | 300 | 20.33% | 18.67% | 18.33% | 0.1506 | 18.00% | 12.67% | 52.00% | 13.33% | 12.67% |
| stage2 | E10_B | h_full | D3 | 300 | 96.33% | 69.33% | 66.00% | 0.4722 | 7.00% | 3.00% | 13.33% | 2.67% | 2.67% |
| stage2 | E10_B | h_full | D4 | 300 | 98.67% | 71.00% | 59.00% | 0.6100 | 35.67% | 23.00% | 44.67% | 17.33% | 17.00% |

E9 rows and all remaining protocols/datasets are in `historical_metrics.csv`; all scores come from frozen raw outputs. `stage3_metrics_v2.csv` and `stage3_paired_comparison_v2.csv` contain stage-3 group and paired details. No historical metric file in `v6/` was overwritten.

## 9. Interpretation and limitations

- Raw tag generation and parseable process are different: E10-B paraphrase raw 43.33% vs parseable 34.00% (14/65 generated processes fail field parsing), while E10-A paraphrase 36.00% vs 34.00% (3/54). Treating raw coverage and strict/parseable coverage interchangeably would overstate usable process supervision.
- The semantic-expression recovery is a **scoring correction**: 39 ratio variable-swap cases are recovered, all supported by bijective entity/value/unit alignment; no model output changed. Conversely, alignment failures and original-exact-but-alignment-failed cases are explicitly not counted as semantic successes.
- Current-instance numeric correctness overstates mathematical correctness (especially for `abs(a-b)` and swapped ratio variables); `expression_instance_correct != expression_semantic_correct`. The difference audit shows training uses absolute differences while H-full uses directed `a-b` and stage-3 observations are all a>b; directed difference generalization remains an unresolved data/label risk, not fixed here.
- Historical metrics show that semantic expression re-scoring changes fidelity specifically where variable-swapped ratios or semantically equivalent forms occur; these are rule-recovery effects, not evidence of new model capability. Historical natural dev300 has no process labels, so all process-quality fields are NA.
- Independent recheck `10/10` passed; unit tests `22/22` passed. This phase did not load any model, re-infer, train, or access Clean/Official Test/ChartQAPro Holdout.
