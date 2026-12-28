# E12 structured-reasoning gain analysis (existing frozen predictions)

Reuses scored E12 core predictions: Direct 1,050 and Structured 750 (Stage3 Original/Paraphrase, H-full, H-lookup). No new inference/training; no final test/holdout access.

## Direct → Structured per-question transitions (process 750)

| Model | Direct acc | Structured acc | Delta | Structured-only gains | Direct-only losses | Both correct | Both wrong | Structured process coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E12_PAIRED | 0.8427 | 0.9413 | +0.0987 | 86 | 12 | 620 | 32 | 0.9787 |
| E12_CONTROL | 0.8307 | 0.9440 | +0.1133 | 101 | 16 | 607 | 26 | 0.9720 |

## By operation

| Model | Operation | N | Direct acc | Structured acc | Delta | Gains | Losses | Structured Evidence F1 | Structured process cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E12_PAIRED | average | 112 | 0.7411 | 0.9643 | +0.2232 | 29 | 4 | 0.8527 | 0.9732 |
| E12_PAIRED | difference | 114 | 0.7193 | 0.8772 | +0.1579 | 20 | 2 | 0.8904 | 0.9912 |
| E12_PAIRED | ratio | 110 | 0.7182 | 0.8455 | +0.1273 | 19 | 5 | 0.8273 | 0.9273 |
| E12_PAIRED | sum | 114 | 0.8246 | 0.9561 | +0.1316 | 15 | 0 | 0.7105 | 0.9912 |
| E12_PAIRED | lookup | 300 | 0.9800 | 0.9867 | +0.0067 | 3 | 1 | 0.8700 | 0.9900 |
| E12_CONTROL | average | 112 | 0.6875 | 0.9196 | +0.2321 | 31 | 5 | 0.8125 | 0.9196 |
| E12_CONTROL | difference | 114 | 0.6754 | 0.9123 | +0.2368 | 29 | 2 | 0.8904 | 0.9912 |
| E12_CONTROL | ratio | 110 | 0.7636 | 0.8545 | +0.0909 | 17 | 7 | 0.8364 | 0.9727 |
| E12_CONTROL | sum | 114 | 0.7982 | 0.9737 | +0.1754 | 21 | 1 | 0.7368 | 0.9561 |
| E12_CONTROL | lookup | 300 | 0.9800 | 0.9867 | +0.0067 | 3 | 1 | 0.8733 | 0.9900 |

## Evidence / process correctness vs final answer correctness (Structured)

| Model | Factor | N | P(answer correct | factor true) | P(answer correct | factor false) | factor true & answer false | factor false & answer true |
|---|---|---:|---:|---:|---:|---:|
| E12_PAIRED | evidence_correct | 750 | 0.9724 | 0.7970 | 17 | 106 |
| E12_PAIRED | semantic_process_fidelity | 750 | 1.0000 | 0.8182 | 0 | 198 |
| E12_PAIRED | original_process_fidelity | 750 | 1.0000 | 0.8571 | 0 | 264 |
| E12_PAIRED | expression_semantic_correct | 750 | 0.9714 | 0.8534 | 16 | 163 |
| E12_CONTROL | evidence_correct | 750 | 0.9725 | 0.8106 | 17 | 107 |
| E12_CONTROL | semantic_process_fidelity | 750 | 1.0000 | 0.8257 | 0 | 199 |
| E12_CONTROL | original_process_fidelity | 750 | 1.0000 | 0.8614 | 0 | 261 |
| E12_CONTROL | expression_semantic_correct | 750 | 0.9731 | 0.8594 | 15 | 165 |

## Expression executes correctly but final answer wrong (Structured calculate)

- E12_PAIRED: **16/450** calculate structured outputs have `expression_instance_correct=True` but `answer_correct=False` (see `expression_instance_correct_answer_wrong.jsonl`).
- E12_CONTROL: **15/450** calculate structured outputs have `expression_instance_correct=True` but `answer_correct=False` (see `expression_instance_correct_answer_wrong.jsonl`).

## Output-token and latency cost of Structured vs Direct (matched process 750)

| Model | Scope | Group | N | Direct mean tokens | Structured mean tokens | Token delta | Token ratio | Direct mean latency ms | Structured mean latency ms | Latency delta ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E12_PAIRED | overall | overall_process_750 | 750 | 11.0 | 52.0 | +41.0 | 4.74x | 493 | 2091 | +1599 |
| E12_PAIRED | task_type | calculate | 450 | 11.1 | 61.1 | +50.0 | 5.51x | 498 | 2445 | +1947 |
| E12_PAIRED | task_type | lookup | 300 | 10.8 | 38.4 | +27.6 | 3.54x | 485 | 1561 | +1077 |
| E12_CONTROL | overall | overall_process_750 | 750 | 11.0 | 51.9 | +40.9 | 4.73x | 674 | 2502 | +1827 |
| E12_CONTROL | task_type | calculate | 450 | 11.1 | 60.9 | +49.8 | 5.50x | 680 | 2934 | +2254 |
| E12_CONTROL | task_type | lookup | 300 | 10.8 | 38.5 | +27.7 | 3.55x | 665 | 1853 | +1188 |

## Interpretation boundaries

- Direct and Structured scores come from distinct prompts for the same frozen items. This is a behavioral output-mode intervention, not proof about internal reasoning.
- Latency was collected during concurrent evaluation on shared GPUs and is approximate; token counts are exact output-token counts from generation. Structured emits extra process tags/evidence/expression tokens and therefore has a larger token/latency cost.
- Evidence/expression correctness relationships are associational and on seen diagnostic sets; single seed42; no final test/holdout access.

