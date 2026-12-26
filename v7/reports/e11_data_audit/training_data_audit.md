# E11 training-data construction audit

Generated: 2026-12-27T04:11:34

Status: **E11 full data constructed (974 rewrites in place; 3448 rows); NOT trained.** No v4/v5/v6 files modified; no final test/holdout access.

## 1. Composition and invariants

- E10-A source: 3448 rows = synthetic arithmetic 974 + synthetic lookup 974 + natural answer-supervision 1500. E11: 487 original arithmetic + 487 rewritten arithmetic + 487 original lookup + 487 rewritten lookup + 1500 original natural = **3448**.
- Every one of 974 parent charts has exactly one rewritten side and one original side (487 lookup rewritten, 487 calculate rewritten), so all 974 parents see both language styles.
- Target consistency: assistant targets byte-identical for 3448/3448; image lists identical; row order identical; only 974 user questions changed; natural 1500 rows identical; natural/supervised target hash multiset preserved; supervised tokens E10-A=117954 vs E11=117954.
- Original synthetic questions are retained for the other side of each parent pair; no duplicate images/tables were added; no extra samples or target tokens were introduced.

## 2. Selection and rewrite quality

- Selection frozen before rewrite generation in `rewrite_selection.jsonl` / `rewrite_selection_config.json` (seed 42, binary MILP over parent pairs, no model predictions used).
- Rewrite tasks: lookup 487, calculate 487; operations: {'difference': 146, 'lookup': 487, 'average': 121, 'sum': 123, 'ratio': 97}; chart types: {'bar': 882, 'line': 77, 'pie': 15}; template families: 11.
- Rewrites: 974/974 unique; 974/974 pass automatic entity/number/unit/operation/answer-leakage checks; validation failures = 0.
- Rewrite templates used: 190 distinct template ids; top-5 template shares: [('lookup_v20', 0.0287), ('lookup_v06', 0.0287), ('lookup_v14', 0.0277), ('lookup_v13', 0.0246), ('lookup_v04', 0.0246)] (top 2.87%).
- Lexical: word length mean 14.80 → 15.82 (mean delta 1.02); token Jaccard mean 0.589; char edit similarity mean 0.591; token edit similarity mean 0.494.
- First-word top-5 original: [('what', 685), ('for', 160), ('how', 121), ('report', 4), ('find', 4)]; rewrite: [('what', 478), ('for', 86), ('how', 53), ('in', 42), ('taking', 32)] (no mechanical first-word quota; multiple interrogative/imperative patterns).
- Informational risk flags (not validation failures): {'multiword_entity_quoted_for_clarity': 17, 'high_lexical_overlap': 44, 'multiword_entity_with_and': 3}; risk cases table: `semantic_risk_cases.csv` (all 58 risk-flagged rows reviewed in the AI-assisted screening pass; multiword entities with 'and' are quoted in arithmetic prompts for clarity; high lexical overlap documented, not hidden; no unresolved validation-risk rows).

## 3. Pilot and final review

- Pilot: 100 items (50 lookup / 50 calculate) under frozen selection; validation all pass; AI-assisted review (assistant; not human gold; Codex CLI authentication unavailable) reviewed 100/100, decision accept 100, risk-flagged 4 with notes; 0 substantive semantic errors found; pre-generation template adjustments recorded in `pilot_review_history.json`; no post-generation per-item edits.
- Full expansion only after pilot passed auto + AI-assisted review. Final batch review sample: 100 items drawn from non-pilot rows with seed 42 (stratified); no validation-risk rows existed outside sample; reported risk-flagged items reviewed with notes; all dispositions recorded in `final_review_*` files. Materials remain suitable for human/Codex follow-up; auto pass is not human approval.

## 4. Overlap and leakage audit

- E11 training parents vs eval/training sets: {'H-full': {'set': 'H-full', 'e11_n': 1929, 'other_n': 150, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'H-lookup': {'set': 'H-lookup', 'e11_n': 1929, 'other_n': 150, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'dev300': {'set': 'dev300', 'e11_n': 1929, 'other_n': 300, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'Stage3_150': {'set': 'Stage3_150', 'e11_n': 1929, 'other_n': 150, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'E9_train': {'set': 'E9_train', 'e11_n': 1929, 'other_n': 1940, 'overlap': 1929, 'overlap_ratio_of_e11': 1.0}, 'H-clean': {'set': 'H-clean', 'e11_n': 1929, 'other_n': 143, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}}
- Stage3 rewritten-question similarity: exact=0, Jaccard>=0.8 pairs=0, max=0.7778; H-full exact=0 max=0.8667; H-lookup exact=0 max=0.7059; dev300 exact=0 max=0.4737.
- Template-family overlap with Stage3: ['avg_s1', 'diff_s1', 'ratio_s2', 'sum_s2']. Stage3 was not used as generation examples or target templates; it is a seen diagnostic set, not an independent held-out set.
- Table SHA overlap with eval sets: {'H-full': {'set': 'H-full', 'e11_n': 1928, 'other_n': 150, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'H-lookup': {'set': 'H-lookup', 'e11_n': 1928, 'other_n': 150, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'dev300': {'set': 'dev300', 'e11_n': 1928, 'other_n': 300, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'Stage3': {'set': 'Stage3', 'e11_n': 1928, 'other_n': 150, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}, 'H-clean': {'set': 'H-clean', 'e11_n': 1928, 'other_n': 143, 'overlap': 0, 'overlap_ratio_of_e11': 0.0}}
- Candidate independent-eval pool from ChartQA train clean index: available parents 22071; after specified exclusions 19681 (with table file 19681); strict exclusion also removing all v3 allocated parents: 18346 (with table 18346); sufficient=True.
- No independent evaluation questions were generated in this phase; only candidate-pool availability was counted; no final test or holdout was accessed.

## 5. Token and length checks

- qwen/Qwen3-VL-2B-Instruct AutoTokenizer (CPU, add_special_tokens=False for question text); {'e10a_total': 64130, 'e11_total': 65352, 'delta_total': 1222, 'orig_mean': 18.6, 'e11_mean': 18.95, 'delta_mean_overall': 0.35, 'delta_mean_rewritten_974': 1.25, 'delta_min': -3, 'delta_max': 9}
- {'e10a_index_max_input_tokens': 1342, 'max_question_token_delta': 9, 'estimated_e11_max_input_tokens': 1342, 'max_length_limit': 4096, 'within_4096': True, 'note': 'Conservative estimate adds tokenizer question-text delta to E10-A index input_tokens (image tokens unchanged); exact processor max_length should be verified when training is authorized.'}
- Supervised token totals unchanged: {'e10a': 117954, 'e11': 117954, 'evidence': 66056, 'expression': 11058, 'answer': 40840, 'plan': 0}.
- Token length is a conservative estimate from question-text token delta; exact processor max_length should be verified when training is authorized. Target segments/loss masks are byte-identical, so supervised masks are unchanged.

## 6. Remaining risks / limitations

- Rewrites are AI-generated/AI-assisted naturalizations of synthetic questions, not human-authored natural questions. Pilot/final AI review is not human gold.
- Utility-value/high-overlap risk cases are recorded; multiword entity ambiguity is mitigated with quotation marks in arithmetic prompts.
- Training questions cover only ChartQA train synthetic lookup/arithmetic; no new plan labels, no new algorithm modules, no loss/weight changes.
- Phase C is data-only; no training or model evaluation was performed. Candidate independent eval pool is available but not yet instantiated.
