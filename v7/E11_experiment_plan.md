# E11 Experiment Plan (pre-registered before training)

**Status: pre-registered plan only. E11 training has NOT started. No GPU optimization step, smoke training, formal training, or E11 inference has been performed.** E11 is the single E11 research arm; E10-A is its strict seed-42 control.

## 1. Research question and hypothesis

**Core question**: Can naturalizing the wording of synthetic training questions (without changing images, operands, evidence, expressions, answers, task labels, or loss) improve the generalization of structured visual evidence extraction and reasoning from synthetic to naturalized question phrasing, rather than triggering process output by fixed language templates?

**Primary hypothesis**: Replacing only the language form of half of each synthetic parent chart's lookup/calculate questions with semantically equivalent naturalizations increases **parseable process coverage, semantic process fidelity, and Evidence F1 on paraphrased questions** relative to E10-A, while preserving original-question performance. The hypothesis is falsifiable; **no shortcut-learning outcome is assumed in advance**.

**Non-goals**: No new algorithm module, no Plan supervision change (E11 has no explicit Plan target), no GRPO/DPO/distillation, no new random seeds, no E10-C, no loss/weight changes, no training-sample count change, no final-test/holdout access.

## 2. Strict control design

- **Primary comparison**: E10-A (seed 42, checkpoint 432, trained on `v6/data/e10_a.jsonl`) vs E11 (seed 42, checkpoint 432, trained on `v7/data/e11/e11_train.jsonl`).
- **Historical supplementary only**: E10-B (seed 42, checkpoint 432) is a historical reference for Plan comments, **not** a primary E11 comparison and is not retrained.
- **Only changed variable**: for 974 of 1948 synthetic question rows (487 lookup + 487 calculate; one rewritten side per each of 974 parents), only the user-question text is naturalized. The remaining 2474 rows are original (974 retained synthetic + 1500 natural).
- **Held fixed**:
  - same 3448 samples, same sample IDs, same order (seed-42 file permutation), same 974 parent charts and images/tables;
  - same assistant targets byte-for-byte (Evidence/Expression/Answer; no Plan prefix), so supervised token counts and loss segmentation are identical per sample;
  - same loss: `v10_e10_a` / `E10ALoss` (E9 field-weighted loss: Evidence 0.30, Expression 0.20, Answer 0.50; Evidence value weight 4.0, value-separator 3.0; natural samples answer-only; gradient-accumulation denominator 8 normal, 4 at tail steps 216/432);
  - same model base Qwen3-VL-2B-Instruct, fresh LoRA from Base (no E10 adapter init, no resume), rank16/alpha32/dropout0.05/all-linear, frozen ViT/aligner, BF16, SDPA, gradient checkpointing, max_length4096, packing false, optimizer AdamW torch, lr1e-4 cosine warmup0.05, weight_decay0.01, max_grad_norm1.0, 2 epochs, per-device batch2, accumulation8, effective batch16, 432 optimizer steps, save every 54 steps, seed/data_seed 42, dataset_shuffle=false, train_dataloader_shuffle=false;
  - same inference protocol and scorer (see below).
- E11 build args are compared to real `v6/runs/full_e10_a_s42/args.json` in `v7/reports/e11_preflight/preflight_report.json`; only dataset and output_dir are allowed to differ.

## 3. Frozen inference and evaluation protocol

For every evaluation set, evaluate E10-A checkpoint 432 and E11 checkpoint 432 with the same frozen protocol:

- **Primary protocol: Direct** (training-consistent): `{question}\nAnswer the question using the chart.` — no Plan/Evidence/Expression instruction, no extra few-shot examples.
- **Supplementary diagnostic protocol: P2** (frozen `v4/prompts/v3/P2.txt`, optional Plan), same frozen code/config. P2 is not the primary generalization endpoint.
- Base `qwen/Qwen3-VL-2B-Instruct` + checkpoint adapter; BF16; SDPA; greedy `do_sample=false`; `max_new_tokens=512`; image max/min pixels 16777216/65536; same chat template and frozen parser/evaluator; no re-inference with a different prompt/config; no training on evaluation data.
- Evaluation data/model outputs never feed back into E11 training or question selection.

### Evaluation datasets and roles

| dataset | n | role / availability | gold process fields |
|---|---:|---|---|
| Stage3 Original 150 | 150 | **seen diagnostic** (used in earlier analysis) | yes (H-full/H-lookup subset) |
| Stage3 Paraphrase 150 | 150 | **seen diagnostic** naturalized set (AI-assisted review; 2 uncertain retained in 150) | yes |
| Stage3 Sensitivity 148 | 148 | seen diagnostic excluding S3P011(pattern visual risk)/S3P080(source field risk) | yes |
| H-full 300 | 300 | seen synthetic diagnostic | yes |
| H-lookup 150 | 150 | seen synthetic diagnostic | yes |
| dev300 | 300 | seen natural diagnostic; no gold process labels → process metrics NA | no (answer only) |
| Future independent unseen paraphrase set | TBD | **not yet constructed**; only candidate parent pool counted (see `v7/reports/e11_data_audit/parent_overlap.json`); freeze after E11 if authorized | would be defined prospectively |

Because Stage3, H-full, H-lookup, and dev300 have already been observed during E10 diagnostics, improvements only on them support a **seen-diagnostic** claim, not an unseen-natural-generalization claim. No Clean Test, Official Test, or ChartQAPro Holdout is accessed at any point.

## 4. Primary and secondary metrics (Metric v2)

Use the additive v2 definitions in `v7/reports/metric_v2/metric_definition.md`; preserve all historical v6 metrics as secondary references and never overwrite historical files.

**Primary metrics**:
1. **Raw Process Coverage** — complete `<evidence>`, `<expression>`, `<answer>` tag pairs present / n.
2. **Parseable Process Coverage** — parseable Evidence + valid Expression + non-empty Answer tag / n (E+X+A).
3. **Semantic Process Fidelity** — answer correct + Evidence exact + valid empty lookup Expression or semantic-expression-correct calculate Expression + strict format; alignment-gated; Plan-aware version reported separately for models with Plan.
4. **Evidence F1** — frozen evidence F1 (all-sample and valid-output conditional reported).
5. **Answer Accuracy** — frozen content answer accuracy.
6. **Original–Paraphrase Coverage Gap** — define explicitly as `Coverage(Original) − Coverage(Paraphrase)`; primary coverage is **Parseable Process Coverage** (E+X+A), with Raw coverage gap reported in parallel. Positive gap = paraphrase lower.

**Secondary / mechanism metrics**: Plan Coverage, Plan Accuracy (all n and valid-Plan conditional), Evidence Coverage, Expression Coverage, Expression semantic/exact/instance accuracy, Process Parse Failure Given Generated, Plan-aware Process Fidelity, Strict Format Rate, raw tag duplicate/order diagnostics, conditional Evidence F1, generated tokens/latency descriptive.

All tests are reported with all-sample denominators; natural data rows without gold process remain NA, never 0. Evidence F1 and Expression exactness are always reported both all-sample and valid-output conditional.

## 5. Pre-specified comparisons and statistics

### Primary comparison family (Holm-corrected)

Primary endpoint set for **E10-A vs E11 at checkpoint 432 on Stage3 Paraphrase-150 (Direct)** evaluated by parent_chart_id paired tests:
1. E11 − E10-A difference in **Parseable Process Coverage** (binary; exact McNemar; paired bootstrap CI);
2. E11 − E10-A difference in **Semantic Process Fidelity** (binary; exact McNemar; paired bootstrap CI);
3. **Difference-in-differences for process-coverage sensitivity**:
   `DiD = (E11_Paraphrase − E11_Original) − (E10-A_Paraphrase − E10-A_Original)` using Parseable Process Coverage on the 150 paired items, estimated by paired parent_chart_id cluster bootstrap (95% CI). This is the key contrast; sign convention explicitly: more positive DiD = less negative paraphrase sensitivity for E11 relative to E10-A.

Holm correction is applied across the three primary p-values (for binary endpoints exact McNemar; for DiD bootstrap CI is primary interval and a two-sided bootstrap p-value if computed; otherwise report CI and label p exploratory). All other metrics/comparisons are exploratory unless explicitly added in a later frozen amendment.

### Secondary and sensitivity analyses

- Repeat primary endpoints on **Stage3 Original-150**, **Sensitivity-148**, **H-full-300**, **H-lookup-150**, and **dev300** (answer-only for process-less fields), keeping original-vs-paraphrase pairing where available.
- For H-full/H-lookup/dev300 compare E11 vs E10-A with paired parent bootstrap and exact McNemar on binary metrics; report CIs and multiplicity labels.
- Report absolute ability changes E11 vs E10-A on **both** Original and Paraphrase conditions, not only the gap, to rule out a smaller gap caused by degrading Original performance.
- Paired bootstrap: 10,000 resamples of `parent_chart_id` clusters, seed=42, 95% percentile CI; exact two-sided McNemar on discordant pairs; Holm within the pre-specified primary family.
- Paired transitions and common-subset checks (following Phase B methodology): process coverage/fidelity/answer transition counts, plus fixed common subsets (both raw process generated, both parseable Evidence, both Evidence correct) to avoid composition-driven conditional artifacts.
- Lexical sensitivity: exploratory grouping of behavior change by original→paraphrase token Jaccard, edit distance, length change, operation and chart type; descriptive associations only, not causal.
- E10-B historical comparison remains descriptive only; no new training/adaptation.

## 6. Exploratory E11 targets (research targets, NOT hard gates)

On Direct Stage3 Paraphrase-150, using metric v2:
- Parseable Process Coverage **≥ 75%**;
- Evidence F1 **≥ 60%** (all-sample, or clearly labeled conditional if reported);
- Paraphrase Answer Accuracy **≥ 92%**;
- Original Answer Accuracy **≥ 92%**;
- dev300 Direct Answer Accuracy **≥ 76%**.

Failure to meet any target is a reported result, not a licence to alter test sets, selection, or metrics. Success requires comparison to E10-A and absolute checks; targets are not forced thresholds.

## 7. Interpretation rules (pre-registered)

- **Do not preset that shortcut learning is confirmed or disproven.** Interpret actual results among: (i) process coverage falls on paraphrase while answers remain stable; (ii) process/evidence/answer all fall; (iii) process coverage stable but Evidence/Expression quality falls; (iv) all core metrics stable.
- **No reasoning claim from label generation alone**: if E11 improves raw/parseable label-generation rate but does **not** improve Evidence F1 and Semantic Process Fidelity, do not claim improved visual reasoning/evidence extraction.
- **No natural-generalization claim from seen diagnostics alone**: if improvement appears only on seen Stage3/H-full/H-lookup/dev300, describe it as seen-diagnostic improvement, not solved natural-question generalization.
- **Guard against gap shrinkage via Original degradation**: report both absolute Original and Paraphrase performance; a reduced Original–Paraphrase gap caused by lower Original performance is not a gain.
- **Separate scoring-rule recovery from capability change**: metric v2 corrections (semantic expression alignment, raw vs parseable coverage, instance vs semantic execution) are reported separately from model performance changes.
- **Single seed / model scope**: primary conclusions are limited to seed42 checkpoint432; no seed/checkpoint cherry-picking; checkpoints are saved every 54 steps but endpoint is fixed at 432.
- **Boundary**: no final-test/holdout access, no retraining of E10-A/B, no new algorithms or loss weights, no post-hoc question changes based on model outputs.

## 8. Required E11 evaluation artifacts (future, after authorization)

When E11 training and evaluation are separately authorized, write to a new `v7/reports/e11_eval/` (never overwrite v6): frozen manifest/config/adapter/prompt hashes, per-item predictions with full raw_output for E10-A and E11 on all sets/protocols, metric v2 tables and paired stats/transitions/common-subset/DID, independent recheck, and report distinguishing absolute change, coverage gap, and mechanism. This plan file is the frozen source for that future evaluation.

## 9. Current stop point

Phase D preflight is static + CPU data loading + loss unit tests + dry-run only. **Do not launch E11 training.** No GPU optimization step, no smoke training, no formal training, no inference, no Clean/Official Test/ChartQAPro Holdout access has occurred.
