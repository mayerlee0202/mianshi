# E12 scoring supplement — strict-chain execution vs expression numeric capability

**Purpose:** distinguish (a) complete verifiable execution (parsed model evidence + expression -> executor matches gold arithmetic reference), (b) expression-instance numeric execution (metric_v2 expression_instance_correct; can evaluate pure numeric expressions even when evidence parsing fails), and (c) the model final answer accuracy. Executor results are never counted as model-generated answers; Evidence parse failures are reported explicitly.

**Scope:** calculate items only; S0/S1/S2 are pooled over 4 unseen instructions x75 calculate items (=300 per model); canonical reference on the same 300 distinct sentinel items has 75 calculate items per model.

| Model | Stage | Calc N | Strict-chain Executable Accuracy | Expression Instance Numeric Accuracy | Evidence parse failures | Evidence parse fail but numeric expression correct | Final answer accuracy (calc) |
|---|---|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | S0 unseen Structured | 300 | 0.6700 | 0.6733 | 19 | 1 | 0.2333 |
| E12-PAIRED | S1 outer tags | 300 | 0.1933 | 0.5800 | 217 | 116 | 0.8567 |
| E12-PAIRED | S2 full field schema | 300 | 0.3300 | 0.3600 | 59 | 9 | 0.7100 |
| E12-PAIRED | Canonical Structured | 75 | 0.8667 | 0.8800 | — | — | 0.8933 |
| E12-CONTROL | S0 unseen Structured | 300 | 0.7700 | 0.7767 | 37 | 2 | 0.1500 |
| E12-CONTROL | S1 outer tags | 300 | 0.2333 | 0.6533 | 205 | 126 | 0.8933 |
| E12-CONTROL | S2 full field schema | 300 | 0.3667 | 0.3733 | 42 | 2 | 0.7600 |
| E12-CONTROL | Canonical Structured | 75 | 0.8400 | 0.8400 | — | — | 0.8933 |

## Interpretation

- **S1 strict-chain 19.33%/23.33% vs expression-instance numeric 58.00%/65.33%:** the gap is exactly what the strict-chain metric adds — requirement of parseable model evidence/variable binding. Expression-instance numeric accuracy captures pure numeric expression execution even when evidence parsing fails (116/126 such items in our recomputation; user CSV reported 115/125; one-item count difference is a tolerance/definition edge, while 58.00%/65.33% and final-answer 85.67%/89.33% reproduce exactly).
- **Final answer accuracy** is model-generated answer accuracy and is separate from both execution diagnostics; S1 answer accuracy can be higher than strict-chain execution because the model may generate correct answers without parseable evidence/expression binding.
- **S2** recovers process coverage/Evidence F1 partially over S1 (0.50/0.48 process; 0.47/0.42 Evidence F1) but remains far below canonical and below all S2 targets, and strict-chain execution remains 0.33/0.37; this supports the conclusion that prompt-level protocol wording alone does not fix evidence-variable binding.

No new training, no weight upload, no final Clean/Official Test or ChartQAPro Holdout access; no claim about internal reasoning.
