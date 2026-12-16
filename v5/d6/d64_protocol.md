# D6.4 Frozen Final-Evaluation Protocol

Status: frozen before final inference; no test/holdout model output has been used for prompt, threshold, or checkpoint tuning.

## Models

| key | label | role | adapter | frozen checkpoint |
|---|---|---|---|---|
| E0 | E0 | original Qwen3-VL-2B-Instruct base | none | base model path |
| E7 | E7-150 | ordinary LoRA baseline, structured SFT, standard token CE | `v4/runs/full_E7_s42/checkpoint-150` | step 150 |
| Mix | Mix-432 | mixed S+N training, standard token CE | `v5/runs/full_mix_s42/checkpoint-432` | step 432, seed 42 |
| E8 | E8-432 | mixed S+N training, segment-weighted baseline | `v5/runs/full_e8_s42/checkpoint-432` | step 432, seed 42 |
| E9 | E9-432 | mixed S+N training, field-aware E9 main method | `v5/runs/full_e9_s42/checkpoint-432` | step 432, seed 42 |

All adapter/model file hashes, dataset hashes, prompt hashes, scorer hashes, and previous D6.3 policy hashes are recorded in `v5/d6/d64_protocol.json` and `v5/reports/d6/d64/freeze_manifest.json`.

## Datasets and reuse

- ChartQA Official Test: 2,500 records; inference superset.
- ChartQA Clean Test: 2,471 records; exact subset of Official Test; predictions reused by ID filtering, no duplicate inference.
- ChartQAPro Holdout: 300 records; independent external validation set; never used for model/checkpoint/prompt tuning. Official ChartQAPro scoring applies to the final question (`answers[-1]`) with official question-type/year rules.

## Three frozen protocols

1. **Direct**: v5 native direct-QA prompt (`{question}\nAnswer the question using the chart.`) on ChartQA; official ChartQAPro prompt (`prompt_for`) plus paragraph block for Holdout. Final answer extraction and frozen answer scorer; no process execution.
2. **Structured Answer**: P2 prompt (`v4/prompts/v3/P2.txt`, SHA256 `33cb97b9...`) producing `<evidence>`, `<expression>`, `<answer>`; answer scored directly from the structured output without execution. For ChartQAPro, P2 prompt uses the frozen context builder (paragraph, Conversational history, final question) from `v5/d6/d64_prompts.py`.
3. **Structured Execution**: same P2 output; apply frozen D6.3 execution policy v2 (`v5_d63_execution_policy_v2`) using only model-generated evidence/expression; safe AST whitelist; all evidence finite; expression must reference a valid evidence variable; direct `<answer>` fallback on failure; `no_answer` if no direct answer. Final answer is scored by the same frozen answer scorer; unexecutable/fallback outputs stay in full denominators.

## Scoring and report

- Prompt builders: `v5/d6/d64_prompts.py` (5 unit tests).
- Execution policy: `v5/d6/execution_policy.py` v2, verified in D6.3 (`v5/reports/d6/d63/policy_v2_manifest.json`).
- Frozen scoring scripts: `scripts/chart_eval.py`, `scripts/scoring.py`, `scripts/run_chartqapro_eval.py`, `v5/d6/run_final_eval.py`, `v5/d6/evaluate_counterfactual.py`.
- Primary ChartQA metric: `content_answer_accuracy` from frozen `chart_eval.evaluate` (`prompt="P0"` for Direct; `prompt="P2"` for Structured Answer/Execution answer tag; policy final answer scored with the frozen answer scorer). Secondary diagnostics: strict/unit-aware/format/evidence/execution metrics where defined, truncation, latency, output tokens.
- ChartQAPro primary metric: official `evaluate_predictions_chartqapro` Overall and per-Question-Type; no custom replacement metric.
- Paired comparisons: 1,000 paired bootstrap resamples, seed `20261209`, 95% percentile CI; report negative/non-significant findings without suppression.
- Report template: `v5/reports/d6/d64/report_template.md`; final report path: `v5/reports/d6/d64/final_report.md`.
- Inference settings: Qwen3-VL-2B bfloat16, greedy (`do_sample=false`), max_new_tokens 512, attn sdpa, image max_pixels 16777216, min_pixels 65536, batch size 1; no table/evidence/operands supplied beyond frozen prompt; no retraining or checkpoint changes.

## Inference budget and execution order

Total frozen inference records: 5 models × 2 prompt runs (Direct + P2) × 2,800 unique datasets records (Official 2,500 + Holdout 300) = 28,000 calls; Clean Test predictions are filtered from Official Test predictions and are not re-inferred. Execute Official/P2 and Direct first, filter Clean, then ChartQAPro Holdout once. Do not inspect or tune on Holdout predictions before the single frozen evaluation.
