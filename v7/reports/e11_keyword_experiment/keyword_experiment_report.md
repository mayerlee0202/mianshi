# E11 keyword × language-style controlled experiment report

Generated: 2026-12-27T18:40:24

Status: **complete**; 75 lookup parent charts × 4 controlled question variants × 2 models (E10-A checkpoint432, E11 checkpoint432) = **600 fresh Direct predictions**; 0 errors, 0 truncation. No training; no Clean/Official Test or ChartQAPro Holdout access.

## 1. 2×2 design and controls

- All 75 lookup rows come from the frozen Stage3 lookup half (75 unique parent charts; same H-lookup lookup items). For every parent the four versions keep **identical image, category/entity, series/entity, value/unit, gold Evidence, gold Expression, gold Answer and task (lookup)**; only the question wording changes.
- Controlled templates: A = synthetic + keyword (`What is the value for {category} in the {series} series?`); B = synthetic − keyword (`What is the value for {category} in {series}?`); C = natural − keyword (`Looking at {series}, what was recorded for {category}?`); D = natural + keyword (`Looking at the {series} series, what was recorded for {category}?`).
- Keyword is the whole word `series` (one occurrence in A/D; zero `series` and zero `column` in B/C). Validation: 300/300 questions unique per model, 4 variants per each of 75 parents, same image/gold, exact entities preserved, numbers from entities only, exact frozen Direct prompt `{question}\nAnswer the question using the chart.`.
- Models: E10-A seed42 checkpoint432 vs E11 seed42 checkpoint432 (the current primary pair); BF16/SDPA/greedy/max_new_tokens512, image pixels 16777216/65536, same chat template/parser/metric v2. Inference run fresh for both models: E10-A 300/300 and E11 300/300 records complete, adapter/config hashes verified.

## 2. Per-variant results (n=75 each)

| Model | Variant | Style | Keyword | Raw process | Parseable process | Evidence F1 all | Evidence F1 valid | Semantic PF | Answer Acc | Lookup empty Expr | Avg tokens |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_A | A | synthetic | True | 97.33% | 97.33% | 0.9200 | 0.9452 | 92.00% | 100.00% | 97.33% | 37.85 |
| E10_A | B | synthetic | False | 8.00% | 8.00% | 0.0800 | 1.0000 | 8.00% | 97.33% | 8.00% | 12.57 |
| E10_A | C | natural | False | 1.33% | 1.33% | 0.0133 | 1.0000 | 1.33% | 94.67% | 1.33% | 10.77 |
| E10_A | D | natural | True | 50.67% | 50.67% | 0.4933 | 0.9737 | 49.33% | 97.33% | 50.67% | 25.13 |
| E11 | A | synthetic | True | 96.00% | 96.00% | 0.9067 | 0.9444 | 90.67% | 98.67% | 96.00% | 37.64 |
| E11 | B | synthetic | False | 1.33% | 1.33% | 0.0133 | 1.0000 | 1.33% | 97.33% | 1.33% | 10.68 |
| E11 | C | natural | False | 12.00% | 12.00% | 0.1067 | 0.8889 | 10.67% | 96.00% | 12.00% | 13.72 |
| E11 | D | natural | True | 96.00% | 96.00% | 0.9067 | 0.9444 | 90.67% | 100.00% | 96.00% | 37.28 |

Exact pattern: **adding `series` increases process coverage dramatically and deleting it collapses process coverage for both models**:
- E10-A: A (synthetic+keyword) raw/parseable **97.33%**, B (synthetic−keyword) **8.00%**, C (natural−keyword) **1.33%**, D (natural+keyword) **50.67%**.
- E11: A **96.00%**, B **1.33%**, C **12.00%**, D **96.00%**.
- Evidence F1 and semantic process fidelity follow the coverage pattern (E10-A .9200/.9200 A vs .0800/.0800 B vs .0133/.0133 C vs .4933/.4933 D; E11 .9067/.9067 A vs .0133/.0133 B vs .1067/.1067 C vs .9067/.9067 D). Answer accuracy stays high in every cell (E10-A 94.67–100%; E11 96.00–100%), showing the process presence can be switched while final answer ability remains largely intact.

## 3. 2×2 effects and interaction

Contrast definitions: A−B = keyword effect in synthetic style; D−C = keyword effect in natural style; C−B = style effect without keyword; D−A = style effect with keyword; keyword main = (A+D−B−C)/2; style main = (C+D−A−B)/2; interaction = (D−C)−(A−B). Positive interaction = larger keyword effect in natural style. Bootstrap: 10,000 parent-cluster resamples (seed 42); binary adjacent contrasts also exact McNemar.

| Model | Metric | A | B | C | D | A−B [exact p] | D−C [exact p] | C−B | D−A | Keyword main | Style main | Interaction [95% CI] |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| E10_A | raw_process_coverage | 97.33% | 8.00% | 1.33% | 50.67% | 89.33%  (p=1.36e-20) | 49.33%  (p=1.46e-11) | -6.67% | -46.67% | 69.33% | -26.67% | -40.00% [-54.67%, -25.33%] |
| E10_A | parseable_process_coverage | 97.33% | 8.00% | 1.33% | 50.67% | 89.33%  (p=1.36e-20) | 49.33%  (p=1.46e-11) | -6.67% | -46.67% | 69.33% | -26.67% | -40.00% [-54.67%, -25.33%] |
| E10_A | evidence_f1_all_samples | 0.9200 | 0.0800 | 0.0133 | 0.4933 | 84.00%  | 48.00%  | -6.67% | -42.67% | 66.00% | -24.67% | -36.00% [-49.33%, -21.33%] |
| E10_A | semantic_process_fidelity | 92.00% | 8.00% | 1.33% | 49.33% | 84.00%  (p=2.17e-19) | 48.00%  (p=2.91e-11) | -6.67% | -42.67% | 66.00% | -24.67% | -36.00% [-49.33%, -21.33%] |
| E10_A | answer_accuracy | 100.00% | 97.33% | 94.67% | 97.33% | 2.67%  (p=0.5000) | 2.67%  (p=0.5000) | -2.67% | -2.67% | 2.67% | -2.67% | 0.00% [-4.00%, 4.00%] |
| E10_A | evidence_correct_rate | 92.00% | 8.00% | 1.33% | 49.33% | 84.00%  (p=2.17e-19) | 48.00%  (p=2.91e-11) | -6.67% | -42.67% | 66.00% | -24.67% | -36.00% [-49.33%, -21.33%] |
| E11 | raw_process_coverage | 96.00% | 1.33% | 12.00% | 96.00% | 94.67%  (p=8.47e-22) | 84.00%  (p=2.17e-19) | 10.67% | 0.00% | 89.33% | 5.33% | -10.67% [-20.00%, -1.33%] |
| E11 | parseable_process_coverage | 96.00% | 1.33% | 12.00% | 96.00% | 94.67%  (p=8.47e-22) | 84.00%  (p=2.17e-19) | 10.67% | 0.00% | 89.33% | 5.33% | -10.67% [-20.00%, -1.33%] |
| E11 | evidence_f1_all_samples | 0.9067 | 0.0133 | 0.1067 | 0.9067 | 89.33%  | 80.00%  | 9.33% | 0.00% | 84.67% | 4.67% | -9.33% [-17.33%, -1.33%] |
| E11 | semantic_process_fidelity | 90.67% | 1.33% | 10.67% | 90.67% | 89.33%  (p=1.36e-20) | 80.00%  (p=1.73e-18) | 9.33% | 0.00% | 84.67% | 4.67% | -9.33% [-17.33%, -1.33%] |
| E11 | answer_accuracy | 98.67% | 97.33% | 96.00% | 100.00% | 1.33%  (p=1.0000) | 4.00%  (p=0.2500) | -1.33% | 1.33% | 2.67% | -0.00% | 2.67% [0.00%, 6.67%] |
| E11 | evidence_correct_rate | 90.67% | 1.33% | 10.67% | 90.67% | 89.33%  (p=1.36e-20) | 80.00%  (p=1.73e-18) | 9.33% | 0.00% | 84.67% | 4.67% | -9.33% [-17.33%, -1.33%] |

Key effects:
- **Keyword main effect is large and statistically clear**: raw/parseable process coverage keyword main **+69.33pp** E10-A (CI from A−B +89.33pp, exact p=1.4e-20; D−C +49.33pp, p=1.5e-11), and **+89.33pp** E11 (A−B +94.67pp, p=8.5e-22; D−C +84.00pp, p=2.2e-19). Evidence F1 / semantic PF show the same keyword main effect (+66.00pp E10-A, +84.67pp E11).
- **Style×keyword interaction is significant**: E10-A interaction **−40.00pp** CI [−54.67, −25.33] (keyword benefit is smaller in natural style: D−C +49.33pp vs A−B +89.33pp); E11 interaction **−10.67pp** CI [−20.00, −1.33] (D−C +84.00pp vs A−B +94.67pp). Natural-style wording alone does not rescue process when keyword is absent: C is 1.33% (E10-A) / 12.00% (E11), though E11 shows a small style main effect (+5.33pp raw coverage, C−B +10.67pp exact p=0.0078; D−A 0.00pp).
- **Answer accuracy is not controlled by the keyword**: E10-A A−B +2.67pp (p=0.50), D−C +2.67pp (p=0.50), answer 100% A / 97.33% B / 94.67% C / 97.33% D; E11 A−B +1.33pp (p=1.0), D−C +4.00pp (p=0.25), answer 98.67% A / 97.33% B / 96.00% C / 100% D. No significant answer interaction (E10-A 0; E11 +2.67pp CI [0, +6.67] bootstrap p=.266).

## 4. Conditional evidence when process is activated

| Model | Variant | n total | Raw process n | Evidence correct among raw process | Mean F1 among raw process | Answer Acc among raw process | Parseable process n | Evidence correct among parseable | Answer Acc among parseable |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E10_A | A | 75 | 73 | 94.52% | 0.9452 | 100.00% | 73 | 94.52% | 100.00% |
| E10_A | B | 75 | 6 | 100.00% | 1.0000 | 100.00% | 6 | 100.00% | 100.00% |
| E10_A | C | 75 | 1 | 100.00% | 1.0000 | 100.00% | 1 | 100.00% | 100.00% |
| E10_A | D | 75 | 38 | 97.37% | 0.9737 | 100.00% | 38 | 97.37% | 100.00% |
| E11 | A | 75 | 72 | 94.44% | 0.9444 | 100.00% | 72 | 94.44% | 100.00% |
| E11 | B | 75 | 1 | 100.00% | 1.0000 | 100.00% | 1 | 100.00% | 100.00% |
| E11 | C | 75 | 9 | 88.89% | 0.8889 | 100.00% | 9 | 88.89% | 100.00% |
| E11 | D | 75 | 72 | 94.44% | 0.9444 | 100.00% | 72 | 94.44% | 100.00% |

- **When process is actually activated, Evidence is usually correct**: among raw-process rows, evidence-correct rate is E10-A 94.52% (A, n=73), 100% (B, n=6), 100% (C, n=1), 97.37% (D, n=38); E11 94.44% (A, n=72), 100% (B, n=1), 88.89% (C, n=9), 94.44% (D, n=72). Parseable-process conditional evidence is the same in these cells; answer accuracy among activated rows is **100% in every model/variant cell**.
- The bottleneck is therefore **whether the model enters the structured process mode at all** (triggered by the keyword), not evidence extraction quality once the mode is active. In B/C the few activated rows still have high evidence correctness and answer accuracy; in A/D many rows enter process mode with ~94–97% evidence-correct conditional rate. Evidence F1 all-sample is low in B/C because most rows emit no process tags, not because activated evidence is wrong.

## 5. Decision for E12

**Go recommendation: the experiment strongly supports the keyword-gating/shortcut-learning hypothesis; proceed with E12 as the final improvement, subject to explicit training authorization.**

- Evidence: the single word `series` acts as a near-deterministic switch for structured process output (E10-A A−B +89.33pp; E11 A−B +94.67pp; D−C +49.33pp/+84.00pp; exact McNemar p<1e-10). Removing it collapses process coverage to 1–12% even with identical chart/entity/value/gold answer. The language-style main effect and style×keyword interaction are real (natural style reduces the keyword benefit: interaction −40pp E10-A, −10.67pp E11; E11 already narrowed the interaction slightly but still has 96% vs 1–12% presence/absence gap), but the keyword effect dominates.
- E11 (trained with 974 naturalized questions) **did not break the keyword dependency**: B 1.33% and C 12.00% remain low, A/D 96%; the conditional evidence quality when activated is comparable to E10-A. This supports the proposal to explicitly control output mode through instructions and decouple supervision (same image/question, direct-answer mode vs structured Evidence+Expression+Answer mode) rather than relying on further surface-form naturalization alone.
- E12 design guardrails (not started): keep same image/question, pair two explicit instruction modes; direct-answer target should be answer-only, structured mode target Evidence+Expression+Answer; balance lookup/calculate and natural language, reduce synthetic markers; keep frozen loss weights/seed/config controls; evaluate mode compliance on both modes and all key sets, including this keyword 2×2 as a diagnostic; do not start E12 training without separate authorization. No E12 training/config/data changes were made in this experiment.

## 6. Limitations and artifacts

- Scope: 75 lookup parents only, one controlled keyword (`series`), lexical/entity-preserving synthetic stimuli; A/B use a synthetic template and C/D a natural template, so the style manipulation is broader than word insertion; results would need replication on arithmetic/holdout and human natural questions. Single seed/checkpoint each; E10-A vs E11 not causal training-source attribution; no final test/holdout access; no human semantic review.
- Artifacts: `questions_300.jsonl`, `manifest_freeze.json`, `question_validation.json`, `metrics_by_variant.csv`, `conditional_evidence.csv`, `keyword_2x2_summary.csv`, `contrasts.csv`, `predictions/{E10_A,E11}.jsonl` (600 full-`raw_output` records), `evaluation_manifest.json`, `independent_recheck.json` (11/11 checks pass), `logs/`. Raw run outputs under ignored `v7/runs/e11_keyword_eval/`; no model weights uploaded.
