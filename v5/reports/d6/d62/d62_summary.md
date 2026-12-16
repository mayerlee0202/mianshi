# D6.2 Counterfactual Evaluation Report

Schema: `v5_d6_2_counterfactual_results_v1`
Frozen commit: `e9f2cc5`
Counterfactual manifest SHA256: `0343d06ffb7565e5ef8fe1a18e2dc48281bd55e8deb9820536df21730e4ed132`
Eval manifest SHA256: `6fd639d061c6109e6927de171549e336c7a4719e96dd9eb9985b31b4b1e89b04`
P2 prompt SHA256: `33cb97b9f76adc69b17041f1274f8db46a9c1b83c95a61e58373f67493fe3e23`
Frozen scoring script SHA256: `2bd1a0e859d6f9d6c5e6b11fa46966f85f106cd43c6efada6406e797a93c80ce`

Scope: 4 models x 40 pairs x 2 images = 320 independent greedy P2 inferences. No final test set was read; no retraining or scoring-rule changes.

## Protocol and verification

All four adapters were verified against the frozen checkpoint list and SHA256 before inference; each model used the frozen seed42 selected checkpoint.

| model | adapter | adapter SHA256 | inference records | run checks |
|---|---|---|---:|---|
| E7-150 | `v4/runs/full_E7_s42/checkpoint-150` | `a19f871a80ac4823...` | 80 | 18/18 |
| Mix | `v5/runs/full_mix_s42/checkpoint-432` | `f2829d1e41a19f93...` | 80 | 18/18 |
| E8 | `v5/runs/full_e8_s42/checkpoint-432` | `828c0ecd101a36aa...` | 80 | 18/18 |
| E9-432 | `v5/runs/full_e9_s42/checkpoint-432` | `0037e21b2b1e6b1f...` | 80 | 18/18 |

## Main metrics (rate; numerator/denominator)

| metric | E7-150 | Mix | E8 | E9-432 |
|---|---|---|---|---|
| Original Answer Accuracy | 97.50% (39/40) | 95.00% (38/40) | 97.50% (39/40) | 100.00% (40/40) |
| Counterfactual Answer Accuracy | 97.50% (39/40) | 100.00% (40/40) | 97.50% (39/40) | 100.00% (40/40) |
| Paired Answer Accuracy | 97.50% (39/40) | 95.00% (38/40) | 97.50% (39/40) | 100.00% (40/40) |
| Evidence Update Accuracy | 100.00% (37/37) | 100.00% (14/14) | 96.00% (24/25) | 96.55% (28/29) |
| Answer Update Accuracy | 100.00% (39/39) | 100.00% (38/38) | 100.00% (39/39) | 100.00% (40/40) |
| Non-target Evidence Consistency | 92.50% (37/40) | 35.00% (14/40) | 60.00% (24/40) | 70.00% (28/40) |
| Non-target Evidence Consistency (both-present) | 100.00% (37/37) | 100.00% (14/14) | 100.00% (24/24) | 100.00% (28/28) |
| Evidence Parse Success Rate | 100.00% (80/80) | 95.00% (76/80) | 91.25% (73/80) | 97.50% (78/80) |
| Output Truncation Rate | 0.00% (0/80) | 0.00% (0/80) | 0.00% (0/80) | 0.00% (0/80) |

Evidence Parse Success split: original / counterfactual outputs:
- E7-150: 100.00% (40/40) / 100.00% (40/40)
- Mix: 95.00% (38/40) / 95.00% (38/40)
- E8: 90.00% (36/40) / 92.50% (37/40)
- E9-432: 97.50% (39/40) / 97.50% (39/40)

Truncation split: original / counterfactual outputs:
- E7-150: 0.00% (0/40) / 0.00% (0/40)
- Mix: 0.00% (0/40) / 0.00% (0/40)
- E8: 0.00% (0/40) / 0.00% (0/40)
- E9-432: 0.00% (0/40) / 0.00% (0/40)

## Operation breakdown (rate; numerator/denominator)

### E7-150

| operation | n pairs | Orig Answer | CF Answer | Paired Answer | Evidence Update | Answer Update | Non-target Consistency | Evidence Parse | Truncation |
|---|---:|---|---|---|---|---|---|---|---|
| sum | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (8/8) | 100.00% (10/10) | 80.00% (8/10) | 100.00% (20/20) | 0.00% (0/20) |
| difference | 10 | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (9/9) | 100.00% (10/10) | 100.00% (20/20) | 0.00% (0/20) |
| average | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 0.00% (0/20) |
| ratio | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (9/9) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (20/20) | 0.00% (0/20) |

### Mix

| operation | n pairs | Orig Answer | CF Answer | Paired Answer | Evidence Update | Answer Update | Non-target Consistency | Evidence Parse | Truncation |
|---|---:|---|---|---|---|---|---|---|---|
| sum | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (3/3) | 100.00% (10/10) | 30.00% (3/10) | 100.00% (20/20) | 0.00% (0/20) |
| difference | 10 | 80.00% (8/10) | 100.00% (10/10) | 80.00% (8/10) | 100.00% (5/5) | 100.00% (8/8) | 50.00% (5/10) | 80.00% (16/20) | 0.00% (0/20) |
| average | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (4/4) | 100.00% (10/10) | 40.00% (4/10) | 100.00% (20/20) | 0.00% (0/20) |
| ratio | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (2/2) | 100.00% (10/10) | 20.00% (2/10) | 100.00% (20/20) | 0.00% (0/20) |

### E8

| operation | n pairs | Orig Answer | CF Answer | Paired Answer | Evidence Update | Answer Update | Non-target Consistency | Evidence Parse | Truncation |
|---|---:|---|---|---|---|---|---|---|---|
| sum | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (6/6) | 100.00% (10/10) | 60.00% (6/10) | 100.00% (20/20) | 0.00% (0/20) |
| difference | 10 | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 100.00% (6/6) | 100.00% (9/9) | 60.00% (6/10) | 80.00% (16/20) | 0.00% (0/20) |
| average | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (8/8) | 100.00% (10/10) | 80.00% (8/10) | 90.00% (18/20) | 0.00% (0/20) |
| ratio | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 80.00% (4/5) | 100.00% (10/10) | 40.00% (4/10) | 95.00% (19/20) | 0.00% (0/20) |

### E9-432

| operation | n pairs | Orig Answer | CF Answer | Paired Answer | Evidence Update | Answer Update | Non-target Consistency | Evidence Parse | Truncation |
|---|---:|---|---|---|---|---|---|---|---|
| sum | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (6/6) | 100.00% (10/10) | 60.00% (6/10) | 100.00% (20/20) | 0.00% (0/20) |
| difference | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (7/7) | 100.00% (10/10) | 70.00% (7/10) | 90.00% (18/20) | 0.00% (0/20) |
| average | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (9/9) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (20/20) | 0.00% (0/20) |
| ratio | 10 | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 85.71% (6/7) | 100.00% (10/10) | 60.00% (6/10) | 100.00% (20/20) | 0.00% (0/20) |

## Error analysis

Counts out of 40 pairs per model (pair-level flags; definitions in `summary.json` and `pair_errors.csv`):

| error category | E7-150 | Mix | E8 | E9-432 |
|---|---:|---:|---:|---:|
| original_correct_counterfactual_wrong | 0 | 0 | 0 | 0 |
| still_outputs_original_answer | 1 | 0 | 0 | 0 |
| target_evidence_not_updated | 0 | 0 | 0 | 0 |
| target_evidence_updated_but_calculation_wrong | 1 | 0 | 1 | 0 |
| non_target_evidence_changed_wrong | 0 | 0 | 1 | 1 |
| evidence_missing_or_parse_failed | 0 | 2 | 4 | 1 |

Definitions:

- `original_correct_counterfactual_wrong`: original answer correct AND counterfactual answer not correct
- `still_outputs_original_answer`: counterfactual raw answer is correct for original gold under frozen scorer
- `target_evidence_not_updated`: counterfactual target evidence matches original target gold AND does not match counterfactual target gold
- `target_evidence_updated_but_calculation_wrong`: counterfactual target evidence matches changed gold BUT counterfactual answer not correct
- `non_target_evidence_changed_wrong`: original non-target evidence correct AND counterfactual non-target evidence not correct
- `evidence_missing_or_parse_failed`: original OR counterfactual output lacks complete non-empty parseable evidence

Per-pair raw outputs are in `v5/predictions/d62_<model>/predictions.jsonl`; paired raw outputs and flags are in `paired_records.jsonl`, and compact flags are in `pair_errors.csv`.

## Generation statistics

| model | output tokens mean / p95 / max | latency ms mean / p95 / max | truncation count / rate | errors |
|---|---:|---:|---:|---:|
| E7-150 | 64.88 / 81.00 / 109 | 2516.99 / 3085.79 / 4180.74 | 0/80 | 0 |
| Mix | 65.95 / 82.05 / 109 | 2543.79 / 3142.92 / 4290.21 | 0/80 | 0 |
| E8 | 65.53 / 81.00 / 107 | 3144.30 / 3842.16 / 4998.70 | 0/80 | 0 |
| E9-432 | 65.58 / 82.05 / 107 | 3225.21 / 4048.58 / 5179.54 | 0/80 | 0 |

## Frozen files

- Protocol: `v5/d6/d62_protocol.json`
- Frozen eval manifest: `v5/d6/d62_eval_manifest.jsonl`
- Frozen counterfactual manifest: `v5/d6/counterfactual_manifest.jsonl`
- Frozen evaluator: `v5/d6/evaluate_counterfactual.py`
- Model summaries: `model_summary.csv`, `operation_summary.csv`, `pair_errors.csv`, `paired_records.jsonl`, `summary.json`

