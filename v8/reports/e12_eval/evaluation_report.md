# E12 evaluation report — paired instruction supervision vs corrected equal-budget control

**Status:** core canonical Direct/Structured + keyword evaluation complete (no final test/holdout access; no training during evaluation).

- Models: E12_PAIRED / E12_CONTROL, fresh LoRA checkpoints at 432 steps, seed42; adapters verified by SHA against training runs.
- Evaluation sets: frozen `gold_eval_1050` (Direct 1050), process 750 (Stage3 original/paraphrase, H-full, H-lookup), keyword structured 450 (2x2 300 + minimal 150 new variants).
- Primary causal contrast: E12_PAIRED vs E12_CONTROL (same 3,448 rows/432 steps, per-base 4 Direct/4 Structured supervision, target multiset and 72,512 supervised tokens identical; difference is within-question both-mode pairing).

## Target table

| Model | Target | Dataset | Metric | Value | Threshold | Met |
|---|---|---|---|---:|---:|---|
| E12_PAIRED | structured_process_coverage | stage3_paraphrase | parseable_process_coverage | 0.9733 | >= 0.9 | True |
| E12_PAIRED | direct_answer_only_compliance | all_1050 | direct_compliance | 1.0000 | >= 0.95 | True |
| E12_PAIRED | naturalized_evidence_f1 | stage3_paraphrase | evidence_f1_all_samples | 0.7400 | >= 0.65 | True |
| E12_PAIRED | naturalized_answer_accuracy_structured | stage3_paraphrase | answer_accuracy | 0.9400 | >= 0.92 | True |
| E12_PAIRED | naturalized_answer_accuracy_direct | stage3_paraphrase | answer_accuracy | 0.8533 | >= 0.92 | False |
| E12_PAIRED | dev300_direct_answer_accuracy | dev300 | answer_accuracy | 0.7767 | >= 0.76 | True |
| E12_PAIRED | keyword_gap_synthetic_minimal | keyword_structured_450 | abs_structured_process_coverage_gap_A_vs_A_minus_series | 0.0000 | <= 0.1 | True |
| E12_PAIRED | keyword_gap_natural_minimal | keyword_structured_450 | abs_structured_process_coverage_gap_D_vs_D_minus_series | 0.0000 | <= 0.1 | True |
| E12_CONTROL | structured_process_coverage | stage3_paraphrase | parseable_process_coverage | 0.9400 | >= 0.9 | True |
| E12_CONTROL | direct_answer_only_compliance | all_1050 | direct_compliance | 1.0000 | >= 0.95 | True |
| E12_CONTROL | naturalized_evidence_f1 | stage3_paraphrase | evidence_f1_all_samples | 0.7533 | >= 0.65 | True |
| E12_CONTROL | naturalized_answer_accuracy_structured | stage3_paraphrase | answer_accuracy | 0.9467 | >= 0.92 | True |
| E12_CONTROL | naturalized_answer_accuracy_direct | stage3_paraphrase | answer_accuracy | 0.8333 | >= 0.92 | False |
| E12_CONTROL | dev300_direct_answer_accuracy | dev300 | answer_accuracy | 0.7633 | >= 0.76 | True |
| E12_CONTROL | keyword_gap_synthetic_minimal | keyword_structured_450 | abs_structured_process_coverage_gap_A_vs_A_minus_series | 0.0000 | <= 0.1 | True |
| E12_CONTROL | keyword_gap_natural_minimal | keyword_structured_450 | abs_structured_process_coverage_gap_D_vs_D_minus_series | 0.0000 | <= 0.1 | True |

## Key findings for the three requested questions

- **1) Instruction-conditioned mode switching:** both arms switch output behavior almost perfectly: Direct compliance 1.0000 with 0.0000 process coverage; Structured process coverage 0.9787 (PAIRED) vs 0.9720 (CONTROL) on process-750 and 0.9733 vs 0.9400 on Stage3 Paraphrase. The mode separation is large and consistent, but the PAIRED−CONTROL difference is not statistically significant (overall +0.67pp, 95% CI [-0.80, +2.13]pp, McNemar p=0.359; paraphrase +3.33pp, CI [-0.67, +7.33]pp, p=0.180). Evidence does **not** show that within-question pairing is necessary for switching; the equal-budget unpaired control also learns it.
- **2) Keyword intervention gap:** both arms show a 0.0000 structured process-coverage gap on the minimal series-deletion lookup probes (synthetic A vs A_minus and natural D vs D_minus; 75 paired parents each), and 0.0000 on the 2x2 style pairs. Given canonical Structured instruction, process coverage is 1.0000 for every keyword variant; this is a large improvement over the historical Direct-protocol E11 gaps (≈88–92pp synthetic, 88pp natural). Again, PAIRED and CONTROL are identical on this target, so the mitigation is attributable to instruction-conditioned mode supervision/prompting, not specifically to pairing.
- **3) Evidence quality and answer accuracy:** Structured naturalized Evidence F1 = 0.7400 (PAIRED) / 0.7533 (CONTROL), both ≥0.65; Structured naturalized answer accuracy = 0.9400 / 0.9467, both ≥0.92; dev300 Direct accuracy = 0.7767 / 0.7633, both ≥0.76; Direct mode has 100% answer-only compliance. **However, naturalized Direct answer accuracy is 0.8533 (PAIRED) / 0.8333 (CONTROL), failing the ≥0.92 target in both arms** and materially below their Structured accuracy (94.0% / 94.67%). Across all 1,050 Direct items PAIRED is +1.24pp vs CONTROL (95% CI [-0.39, +2.95]pp, McNemar p=0.066), not significant; Structured overall Evidence F1 difference is -0.0007 (95% CI [-0.0213, +0.0193]) and answer accuracy difference -0.0027 (95% CI [-0.0213, +0.0147]).
- **Bottom line:** the mode-switching and keyword-gap questions look strong for both arms, but the primary causal contrast (PAIRED vs corrected CONTROL) shows no statistically significant advantage for pairing, and the naturalized Direct answer-accuracy target fails (7/8 targets met per arm). Do not treat all three questions as fully passed or move directly to final closeout without addressing the Direct naturalized answer gap and completing held-out instruction diagnostics.

## 1. Instruction-conditioned mode switching

| Model | Direct compliance (all 1050) | Direct parseable process (all 1050) | Structured process coverage (process 750) | Structured parseable process | Structured direct-compliance | Structured Evidence F1 | Structured answer acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | 1.0000 | 0.0000 | 0.9787 | 0.9733 | 0.0000 | 0.7400 | 0.9400 |
| E12-CONTROL | 1.0000 | 0.0000 | 0.9720 | 0.9400 | 0.0000 | 0.7533 | 0.9467 |

## 2. Keyword intervention coverage gaps (canonical Structured)

| Model | Contrast | Present coverage | Absent coverage | Absolute gap | 95% CI present−absent |
|---|---|---:|---:|---:|---|
| E12-PAIRED | synthetic_minimal | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-PAIRED | natural_minimal | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-PAIRED | synthetic_2x2 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-PAIRED | natural_2x2 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-CONTROL | synthetic_minimal | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-CONTROL | natural_minimal | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-CONTROL | synthetic_2x2 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |
| E12-CONTROL | natural_2x2 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] |

Historical E11 direct reference (from frozen v7 keyword experiments): minimal synthetic average gap 82.67pp (E10-A)/92.00pp (E11); minimal natural gap 48.00pp (E10-A)/88.00pp (E11). E12 values above are structured-instruction results and are not directly identical protocol; use for context only.

## 3. Evidence quality and answer accuracy (naturalized + direct)

| Model | Set | Run | N | Evidence F1 | Answer acc | Process coverage | Direct compliance |
|---|---|---|---:|---:|---:|---:|---:|
| E12-PAIRED | stage3_original | canonical_structured_750 | 150 | 0.8667 | 0.9400 | 0.9800 | 0.0000 |
| E12-PAIRED | stage3_original | canonical_direct_1050 | 150 | 0.0000 | 0.8600 | 0.0000 | 1.0000 |
| E12-PAIRED | stage3_paraphrase | canonical_structured_750 | 150 | 0.7400 | 0.9400 | 0.9733 | 0.0000 |
| E12-PAIRED | stage3_paraphrase | canonical_direct_1050 | 150 | 0.0000 | 0.8533 | 0.0000 | 1.0000 |
| E12-PAIRED | h_full | canonical_structured_750 | 300 | 0.8567 | 0.9233 | 0.9767 | 0.0000 |
| E12-PAIRED | h_full | canonical_direct_1050 | 300 | 0.0000 | 0.7633 | 0.0000 | 1.0000 |
| E12-PAIRED | h_lookup | canonical_structured_750 | 150 | 0.8800 | 0.9800 | 0.9867 | 0.0000 |
| E12-PAIRED | h_lookup | canonical_direct_1050 | 150 | 0.0000 | 0.9733 | 0.0000 | 1.0000 |
| E12-PAIRED | dev300 | canonical_direct_1050 | 300 | — | 0.7767 | 0.0000 | 1.0000 |
| E12-CONTROL | stage3_original | canonical_structured_750 | 150 | 0.8800 | 0.9533 | 0.9867 | 0.0000 |
| E12-CONTROL | stage3_original | canonical_direct_1050 | 150 | 0.0000 | 0.8467 | 0.0000 | 1.0000 |
| E12-CONTROL | stage3_paraphrase | canonical_structured_750 | 150 | 0.7533 | 0.9467 | 0.9400 | 0.0000 |
| E12-CONTROL | stage3_paraphrase | canonical_direct_1050 | 150 | 0.0000 | 0.8333 | 0.0000 | 1.0000 |
| E12-CONTROL | h_full | canonical_structured_750 | 300 | 0.8450 | 0.9233 | 0.9733 | 0.0000 |
| E12-CONTROL | h_full | canonical_direct_1050 | 300 | 0.0000 | 0.7500 | 0.0000 | 1.0000 |
| E12-CONTROL | h_lookup | canonical_structured_750 | 150 | 0.8800 | 0.9733 | 0.9867 | 0.0000 |
| E12-CONTROL | h_lookup | canonical_direct_1050 | 150 | 0.0000 | 0.9733 | 0.0000 | 1.0000 |
| E12-CONTROL | dev300 | canonical_direct_1050 | 300 | — | 0.7633 | 0.0000 | 1.0000 |

## Primary paired comparisons (E12_PAIRED − E12_CONTROL)

| Run | Dataset | Metric | N | E12_PAIRED | E12_CONTROL | Delta (PAIRED−CONTROL) | 95% CI | McNemar p |
|---|---|---|---:|---:|---:|---:|---|---:|
| canonical_structured_750 | overall | parseable_process_coverage | 750 | 0.9787 | 0.9720 | 0.0067 | [-0.0080, 0.0213] | 0.3593 |
| canonical_structured_750 | overall | raw_process_coverage | 750 | 0.9973 | 1.0000 | -0.0027 | [-0.0080, 0.0000] | 0.5000 |
| canonical_structured_750 | overall | semantic_process_fidelity | 750 | 0.6773 | 0.6787 | -0.0013 | [-0.0227, 0.0187] | 1.0000 |
| canonical_structured_750 | overall | evidence_f1_all_samples | 750 | 0.8400 | 0.8407 | -0.0007 | [-0.0213, 0.0193] | — |
| canonical_structured_750 | overall | answer_accuracy | 750 | 0.9413 | 0.9440 | -0.0027 | [-0.0213, 0.0147] | 0.8388 |
| canonical_structured_750 | stage3_original | parseable_process_coverage | 150 | 0.9800 | 0.9867 | -0.0067 | [-0.0333, 0.0133] | 1.0000 |
| canonical_structured_750 | stage3_original | evidence_f1_all_samples | 150 | 0.8667 | 0.8800 | -0.0133 | [-0.0467, 0.0200] | — |
| canonical_structured_750 | stage3_original | answer_accuracy | 150 | 0.9400 | 0.9533 | -0.0133 | [-0.0400, 0.0133] | 0.6250 |
| canonical_structured_750 | stage3_paraphrase | parseable_process_coverage | 150 | 0.9733 | 0.9400 | 0.0333 | [-0.0067, 0.0733] | 0.1797 |
| canonical_structured_750 | stage3_paraphrase | evidence_f1_all_samples | 150 | 0.7400 | 0.7533 | -0.0133 | [-0.0634, 0.0400] | — |
| canonical_structured_750 | stage3_paraphrase | answer_accuracy | 150 | 0.9400 | 0.9467 | -0.0067 | [-0.0400, 0.0267] | 1.0000 |
| canonical_structured_750 | h_full | parseable_process_coverage | 300 | 0.9767 | 0.9733 | 0.0033 | [-0.0133, 0.0200] | 1.0000 |
| canonical_structured_750 | h_full | evidence_f1_all_samples | 300 | 0.8567 | 0.8450 | 0.0117 | [-0.0083, 0.0317] | — |
| canonical_structured_750 | h_full | answer_accuracy | 300 | 0.9233 | 0.9233 | 0.0000 | [-0.0233, 0.0233] | 1.0000 |
| canonical_structured_750 | h_lookup | parseable_process_coverage | 150 | 0.9867 | 0.9867 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_structured_750 | h_lookup | evidence_f1_all_samples | 150 | 0.8800 | 0.8800 | 0.0000 | [-0.0333, 0.0333] | — |
| canonical_structured_750 | h_lookup | answer_accuracy | 150 | 0.9800 | 0.9733 | 0.0067 | [0.0000, 0.0200] | 1.0000 |
| canonical_direct_1050 | overall | direct_compliance | 1050 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | overall | answer_accuracy | 1050 | 0.8238 | 0.8114 | 0.0124 | [-0.0039, 0.0295] | 0.0660 |
| canonical_direct_1050 | overall | raw_process_coverage | 1050 | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | overall | parseable_process_coverage | 1050 | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | stage3_original | direct_compliance | 150 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | stage3_original | answer_accuracy | 150 | 0.8600 | 0.8467 | 0.0133 | [-0.0133, 0.0400] | 0.6250 |
| canonical_direct_1050 | stage3_paraphrase | direct_compliance | 150 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | stage3_paraphrase | answer_accuracy | 150 | 0.8533 | 0.8333 | 0.0200 | [-0.0200, 0.0600] | 0.5078 |
| canonical_direct_1050 | h_full | direct_compliance | 300 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | h_full | answer_accuracy | 300 | 0.7633 | 0.7500 | 0.0133 | [-0.0200, 0.0467] | 0.5034 |
| canonical_direct_1050 | h_lookup | direct_compliance | 150 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | h_lookup | answer_accuracy | 150 | 0.9733 | 0.9733 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | dev300 | direct_compliance | 300 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| canonical_direct_1050 | dev300 | answer_accuracy | 300 | 0.7767 | 0.7633 | 0.0133 | [-0.0067, 0.0333] | 0.3438 |

## Boundaries

- E12 tests instruction-conditioned output behavior. It does **not** claim generated process equals internal reasoning or that internal reasoning is absent; report only observable output/mode compliance.
- Single seed42, 244 unique base parents vs 974 in E10-A/E11; 4 natural auxiliary rows dropped for exact row/step budget. No claim of final generalization beyond these seen diagnostic sets.
- Keyword targets are lookup-only controlled probes (75 parents) disjoint from E12 training; held-out instruction paraphrases are a separate diagnostic (not run in this core report unless heldout files exist).
