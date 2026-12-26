# E10 Stage-3 Phase-C inference plan (PLAN ONLY — DO NOT EXECUTE YET)

Status: draft plan pending semantic-equivalence human review of the 150 paraphrase pairs. **No paraphrase inference, no training, no final-test/holdout access has been performed.** Execute only after `paraphrase_review_150.csv` / offline review is complete and approved.

## 1. Inputs and approval gate

- Use only approved pairs from `v6/data/e10_stage3/paraphrase_pairs_150.jsonl` / `paraphrase_index.csv`, incorporating any reviewed `revise` edits and excluding `reject` pairs; report accept/revise/reject/uncertain counts separately.
- Frozen original questions: `frozen_original_150.jsonl`; original data source hashes and sampling config: `v6/data/e10_stage3/checksums.sha256`, `sampling_config.json`.
- Models: E10-A checkpoint432 (`v6/runs/full_e10_a_s42/checkpoint-432`) and E10-B checkpoint432 (`v6/runs/full_e10_b_s42/checkpoint-432`) only. No new training, no E11, no extra seeds.
- Prompt: frozen training-consistent Direct prompt (`{question}\nAnswer the question using the chart.`), identical for original and paraphrase questions and both models. Use frozen inference settings: Qwen3-VL-2B base, bfloat16, SDPA, greedy `do_sample=false`, `max_new_tokens=512`, image max/min pixels 16777216/65536, same image.
- Original-question predictions: reuse verified Stage-1 Direct predictions (`v6/reports/e10_stage1_eval/predictions/{model}/{dataset}_direct.jsonl`, 75 lookup + 75 calculate source questions as frozen) only after re-verifying data/prompt/decode/config hashes; otherwise rerun original Direct under the same frozen config. Paraphrase questions must be inferred separately; no paraphrase inference exists yet.

## 2. Paired inference matrix (future)

- Models: E10-A, E10-B.
- Questions: 150 frozen/approved original questions + 150 approved paraphrase questions, same chart image and same parent.
- Total calls at full 150 accepted: 2 models × 150 paraphrases = 300 new inference calls; original predictions reused where validation passes. Save raw outputs, run config, prompt hashes and per-item parsed/scored fields in a future new directory (e.g. `v6/reports/e10_stage3/inference/`); never overwrite Stage-1/2/Phase-A files.

## 3. Metrics (report lookup, calculate, overall)

For each model and original/paraphrase side:
- Answer Accuracy (`chart_eval.evaluate` content accuracy)
- Evidence Coverage (parseable nonempty Evidence)
- Evidence F1 on gold-evidence rows
- Expression Accuracy (normalized exact match where gold expression exists; lookup expects valid empty)
- Plan Coverage (valid explicit Plan)
- Plan Accuracy (valid Plan matches true task, all-sample denominator)
- Process Coverage: component Plan / Evidence / Expression / Evidence+Expression+Answer / Plan+Evidence+Expression+Answer
- Process Fidelity (original process conditions; Stage-3 definition)
- Plan-aware Process Fidelity (requires correct explicit Plan label)
- Plan Action Conflict Rate (conflict/all samples, conflict/judgeable, judgeable coverage; separate single-variable/other/invalid/missing states)

Paired transition metrics (original → paraphrase, same id/parent):
- original has process → paraphrase no process proportion
- original correct → paraphrase wrong proportion
- original wrong → paraphrase correct proportion
- paired accuracy/process/fidelity differences; exact McNemar test on discordant binary outcomes; 95% CI by cluster bootstrap resampling `parent_chart_id` (fixed seed; report B).

## 4. Analysis plan and interpretation

Primary comparison is same chart, same task semantics, same gold evidence/expression/answer, original vs naturalized paraphrase under the same frozen Direct instruction. Compare E10-A and E10-B separately and lookup/calculate/overall.
- If paraphrase process coverage (and/or plan-aware fidelity) drops significantly while image, operands/entities/periods and task semantics are fixed and answer accuracy does not improve, this supports the language-template shortcut hypothesis: the model relied on synthetic surface form for process generation.
- If no meaningful drop occurs, consider alternative explanations: chart type distribution, question complexity/length, supervision-format mismatch, sample selection, or genuine semantic process transfer; do not preset a conclusion.
- Report both original and paraphrase Answer Accuracy and all coverage/fidelity/conflict metrics; preserve negative/non-significant outcomes; do not select models by these diagnostic results or touch Clean/Official Test or ChartQAPro Holdout.

## 5. Guardrails and outputs

- Stop after Phase A/B now; wait for human semantic-equivalence review. Phase C is not executed here.
- Future run must freeze review state and question versions before inference; record prompt/config/model/adapter/prediction hashes.
- No training, no E11, no seed changes, no final-test access, no modification of Stage-1/2 historical files or training data.
