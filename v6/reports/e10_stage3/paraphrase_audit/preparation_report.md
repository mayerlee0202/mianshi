# E10 Stage-3 Phase B paraphrase preparation report

Generated: 2026-12-27T00:44:22
Scope: frozen 150-pair synthetic naturalization set from H-full/H-lookup only. **This is a naturalized rewrite of synthetic questions, NOT a human-authored real-user test set.** No model predictions/performance were read for sampling; no inference/training was run in Phase B.

## Sampling

- 150 pairs = 75 lookup (H-lookup) + 75 calculate (H-full), one question per 150 distinct parents; calculate operations: {'average': 19, 'sum': 19, 'difference': 19, 'ratio': 18}; seed 42.
- Chart types: {'bar': 130, 'pie': 10, 'line': 10}; template families: {'h_lookup_eval_a': 42, 'h_lookup_eval_b': 33, 'avg_u1': 13, 'sum_s2': 12, 'diff_s1': 14, 'sum_u2': 7, 'ratio_s2': 13, 'avg_s1': 6, 'ratio_u2': 5, 'diff_u1': 5}.
- Selection algorithm, SHA256 of source data/config, and actual distributions: `v6/data/e10_stage3/sampling_config.json`, `distribution.csv`.

## Validation and lexical analysis

- Structural checks all pass: `True`; unique pair/ID/parent 150/150; gold answer/evidence/expression preserved exactly; no duplicate/identical rewrite.
- Automatic risk flags on **1** pairs: `{'very_high_lexical_overlap': 1}`. Risk pair IDs: `['S3P048']`.
- Token Jaccard mean 0.4813, median 0.4706, min 0.1429, max 0.9474; word lengths mean original 15.27 vs paraphrase 12.36; unique 3-word openings 57 (top [('what is the', 44), ('how much larger', 9), ('how much higher', 9), ('what number of', 9), ('what value does', 6)]).
- Automatic checks cannot prove semantic equivalence. Risk cases and all 150 items require manual review; auto-pass is not human approval.

## Review materials

- Offline standalone HTML (original PNG images embedded base64, 150 cards, accept/revise/reject/uncertain, notes/modified question, localStorage save, CSV export; no model outputs or accuracies): `v6/reports/e10_stage3/paraphrase_audit/paraphrase_review_offline.html`.
- CSV with initial `pending` status: `v6/reports/e10_stage3/paraphrase_audit/paraphrase_review_150.csv`; risk table `risk_cases.csv`; lexical table `lexical_analysis.csv`; validation report `validation_report.json`.

## Semantic rewrite discipline

- Each rewrite was authored individually from the question's entities/series/period/operation; no single fixed template per operation.
- Same image, operands, entities, periods, series, units, operation direction and gold answers are preserved. Difference rewrites use directional larger/higher/subtract wording consistent with `a-b` gold expression; ratio rewrites use quotient/ratio/times wording consistent with `a/b`; average uses mean/midpoint; sum uses total/add/combined.
- No answer values, model behavior, or extra background entities were introduced; automatic checks flag risk items separately.
