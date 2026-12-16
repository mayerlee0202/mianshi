# D6.4 Final Evaluation Report (Frozen Template)

Status: template frozen before final inference. Fill placeholders only from frozen predictions and frozen scorers; do not tune prompts, checkpoints, or thresholds on test/holdout results.

## 1. Provenance and freeze verification

- Frozen protocol: `v5/d6/d64_protocol.json` (SHA256: `{{protocol_sha256}}`)
- Freeze manifest: `v5/reports/d6/d64/freeze_manifest.json` (SHA256: `{{freeze_manifest_sha256}}`)
- Frozen policy: `v5_d63_execution_policy_v2` (SHA256: `{{execution_policy_sha256}}`)
- Datasets:
  - ChartQA Clean Test: `{{clean_path}}`, n=`{{clean_n}}`, SHA256 `{{clean_sha256}}`
  - ChartQA Official Test: `{{official_path}}`, n=`{{official_n}}`, SHA256 `{{official_sha256}}`
  - ChartQAPro Holdout: `{{qpro_path}}`, records=`{{qpro_n}}`, SHA256 `{{qpro_sha256}}`
- Clean == exact subset of Official: `{{clean_subset_official}}`; overlap with ChartQAPro Holdout: `{{test_holdout_overlap}}`
- Frozen models: `{{model_table}}`
- Prompt/scoring files verified: `{{verification_summary}}`
- Final inference: `{{inference_integrity_summary}}` (expected 5 models x 2 prompt runs x 2,800 unique evaluation records; Clean reused from Official; no duplicate inference for Clean)
- Holdout independence: prompts, model list, scoring, and thresholds were frozen before any ChartQAPro Holdout model inference; no holdout-based selection or prompt tuning.

## 2. Protocol definitions

| protocol | prompt | final answer extraction | primary scoring |
|---|---|---|---|
| Direct | Native direct QA (`{{direct_prompt_description}}`) | direct answer extraction (bare or `<answer>` tag) | `chart_eval.evaluate(..., prompt="P0")["content_answer_accuracy"]`; ChartQAPro official scorer |
| Structured Answer | P2 structured prompt (`<evidence>`, `<expression>`, `<answer>`) | P2 final `<answer>` tag; missing tag fallback per frozen extractor | same frozen answer scorer; no expression execution |
| Structured Execution | same P2 outputs | D6.3 policy v2: safe execution of model expression over model evidence; direct fallback; no_answer if both fail | same frozen answer scorer applied to policy final answer; unexecutable outputs retained in full denominators |

### Datasets, reuse, and exclusions

- Official Test n=`{{official_n}}` is the inference superset; Clean Test n=`{{clean_n}}` predictions are produced by exact ID filtering of Official predictions, with record equality verified.
- ChartQAPro Holdout n=`{{qpro_n}}` records uses the frozen official ChartQAPro prompt for Direct and the frozen P2-context prompt for Structured; scored with frozen official `evaluate_predictions_chartqapro`; evaluation unit is the record's final question (`answers[-1]`), with official question-type/year rules.
- Full denominators: no missing/error/unexecutable/fallback predictions are dropped; any failure is reported explicitly and counted as incorrect where applicable.

## 3. Primary results

### 3.1 ChartQA Clean Test (n=`{{clean_n}}`)

| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |
|---|---:|---:|---:|---:|
{{clean_main_table}}

### 3.2 ChartQA Official Test (n=`{{official_n}}`)

| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |
|---|---:|---:|---:|---:|
{{official_main_table}}

### 3.3 ChartQAPro Holdout (n=`{{qpro_n}}` records)

| model | Direct | Structured Answer | Structured Execution | Δ Exec vs Direct (95% CI) |
|---|---:|---:|---:|---:|
{{qpro_main_table}}

### 3.4 Breakdowns

- Clean/Official by `source`, `chart_type`, and operation/unknown group: `{{clean_official_breakdown_tables}}`
- ChartQAPro by `Question Type` and `Year`: `{{qpro_breakdown_tables}}`
- Structured execution diagnostics (execution coverage, direct fallback rate, no_answer rate, policy errors): `{{execution_diagnostics_table}}`
- Evidence/format diagnostics for structured protocols: `{{structured_diagnostics_tables}}`
- Efficiency (latency mean/p95, output tokens, truncation, memory): `{{efficiency_table}}`

## 4. Three required questions

### Q1. Compared with original Qwen3-VL-2B, does the method improve real chart QA?

- Clean/original comparison: `{{q1_clean_statement}}`
- Official/original comparison: `{{q1_official_statement}}`
- Holdout/original comparison: `{{q1_holdout_statement}}`
- Paired bootstrap deltas (1,000 resamples; seed `20261209`; 95% percentile CI): `{{q1_bootstrap}}`

### Q2. Compared with ordinary LoRA and mixed-training baselines, can E9 preserve general QA while improving structured reasoning?

- E9 vs E7-150 (ordinary LoRA), E9 vs Mix-432, E9 vs E8-432 on Clean/Official native and structured protocols: `{{q2_comparison_tables}}`
- E9 structured execution vs baselines, full denominators and paired CIs: `{{q2_execution_comparison}}`
- Claim boundary: any non-positive or CI-crossing result is reported as not demonstrated; no selective metric reporting.

### Q3. Does the improvement transfer to unseen ChartQAPro Holdout?

- Holdout primary results and deltas vs original Qwen3-VL-2B and baselines: `{{q3_transfer_statement}}`
- Holdout per-question-type results and failure examples: `{{q3_breakdowns}}`
- Transfer conclusion: `{{q3_conclusion}}` (must be based on official scorer; no holdout prompt tuning).

## 5. Failure analysis and representative cases

- ChartQA structured execution failures/fallbacks: `{{failure_table}}`
- ChartQAPro representative failures: `{{qpro_failure_cases}}`
- Error categories and case IDs: `{{error_case_table}}`

## 6. Final conclusions and limitations

- Supported claims: `{{supported_claims}}`
- Unsupported / not demonstrated claims: `{{unsupported_claims}}`
- Remaining limitations: `{{limitations}}`

## 7. Artifact index

- Predictions: `{{prediction_artifact_index}}`
- Summary CSV/JSON: `{{summary_artifacts}}`
- Paired bootstrap and per-example files: `{{per_example_artifacts}}`
- Frozen protocol/freeze manifest/report: `v5/d6/d64_protocol.json`, `v5/reports/d6/d64/freeze_manifest.json`, `v5/reports/d6/d64/final_report.md`
