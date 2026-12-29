# E12 Phase S2 complete field-schema intervention

**Status:** `S2_FULL_SCHEMA_EVAL_COMPLETE`; inference-only, no training, same questions and decoding; no answer-containing demonstrations.

- S0 = unseen Structured instructions baseline; S1 = S1 outer tag schema; S2 = S1 + complete Evidence field/format/variable rules. Both arms, 4 unseen Structured instructions, same 300 sentinel items/instruction (2,400 S2 predictions).
- S2 full schema suffix:

```
Use exactly these XML tags in this order:

<evidence>...</evidence>
<expression>...</expression>
<answer>...</answer>

Evidence format:
variable=category|series|value|unit

Use a, b, c as variable names.
Separate multiple evidence entries with "; ".
Each evidence entry must contain all four fields.
Leave the unit field empty when no unit is available.

For lookup questions:
- Provide exactly one evidence entry.
- Leave the expression empty.

For calculation questions:
- Provide all required evidence entries.
- Write an arithmetic expression using the evidence variables.
- Do not replace evidence variables with literal chart values.

Always include the final answer inside <answer>.
Do not output additional explanations.
```

- S2 meets all five exploration targets for both models: **False** (all targets met for at least one model: False).

## Target evaluation (S2 pooled/mean across 4 unseen instructions)

| Model | Target | Metric | S0 | S1 | S2 | Canonical | Threshold | Met |
|---|---|---|---:|---:|---:|---:|---:|---|
| E12-PAIRED | outer_tag_compliance | strict_schema_rate | 0.3600 | 1.0000 | 0.9600 | 1.0000 | >= 0.98 | False |
| E12-PAIRED | valid_process_coverage | parseable_process_coverage | 0.3550 | 0.1067 | 0.5033 | 0.9867 | >= 0.9 | False |
| E12-PAIRED | evidence_f1 | evidence_f1_all_samples | 0.8096 | 0.0894 | 0.4687 | 0.8100 | >= 0.7 | False |
| E12-PAIRED | semantic_process_correctness | semantic_process_fidelity | 0.2800 | 0.0775 | 0.3200 | 0.7500 | >= 0.6 | False |
| E12-PAIRED | final_answer_accuracy | answer_accuracy | 0.3508 | 0.9375 | 0.8533 | 0.9667 | >= 0.9 | False |
| E12-CONTROL | outer_tag_compliance | strict_schema_rate | 0.3367 | 1.0000 | 0.9383 | 1.0000 | >= 0.98 | False |
| E12-CONTROL | valid_process_coverage | parseable_process_coverage | 0.3308 | 0.0958 | 0.4817 | 0.9700 | >= 0.9 | False |
| E12-CONTROL | evidence_f1 | evidence_f1_all_samples | 0.8014 | 0.0853 | 0.4181 | 0.8133 | >= 0.7 | False |
| E12-CONTROL | semantic_process_correctness | semantic_process_fidelity | 0.2692 | 0.0767 | 0.2958 | 0.7600 | >= 0.6 | False |
| E12-CONTROL | final_answer_accuracy | answer_accuracy | 0.3342 | 0.9625 | 0.8633 | 0.9700 | >= 0.9 | False |

## S0 → S1 → S2 comparison (pooled across 4 instructions)

| Model | Stage | Process cov | Strict schema | Strict Accuracy | Recoverable Accuracy | Evidence F1 | Semantic PF | Answer accuracy | Strict-chain exec (calc) | Expr numeric accuracy (calc) | Executor correct but evidence parse failed | Calc answer acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | S0 | 0.3550 | 0.3600 | 0.3500 | 0.5425 | 0.8096 | 0.2800 | 0.3508 | 0.6700 | 0.6733 | 1 | 0.2333 |
| E12-PAIRED | S1 | 0.1067 | 1.0000 | 0.9375 | 0.9375 | 0.0894 | 0.0775 | 0.9375 | 0.1933 | 0.5800 | 116 | 0.8567 |
| E12-PAIRED | S2 | 0.5033 | 0.9600 | 0.8275 | 0.8533 | 0.4687 | 0.3200 | 0.8533 | 0.3300 | 0.3600 | 9 | 0.7100 |
| E12-PAIRED | canonical | 0.9867 | 1.0000 | 0.9667 | 0.9667 | 0.8100 | 0.7500 | 0.9667 | 0.8667 | 0.8800 | 1 | 0.8933 |
| E12-CONTROL | S0 | 0.3308 | 0.3367 | 0.3308 | 0.4250 | 0.8014 | 0.2692 | 0.3342 | 0.7700 | 0.7767 | 2 | 0.1500 |
| E12-CONTROL | S1 | 0.0958 | 1.0000 | 0.9625 | 0.9625 | 0.0853 | 0.0767 | 0.9625 | 0.2333 | 0.6533 | 126 | 0.8933 |
| E12-CONTROL | S2 | 0.4817 | 0.9383 | 0.8125 | 0.8633 | 0.4181 | 0.2958 | 0.8633 | 0.3667 | 0.3733 | 2 | 0.7600 |
| E12-CONTROL | canonical | 0.9700 | 1.0000 | 0.9700 | 0.9700 | 0.8133 | 0.7600 | 0.9700 | 0.8400 | 0.8400 | 0 | 0.8933 |

## Per-instruction S2 vs S0/S1/canonical (process coverage / strict schema / Evidence F1 / semantic PF / answer acc)

| Model | Instruction | S0 process | S1 process | S2 process | Canonical process | S0 schema | S1 schema | S2 schema | S0 E-F1 | S1 E-F1 | S2 E-F1 | Canonical E-F1 | S0 semantic PF | S1 semantic PF | S2 semantic PF | S0 answer | S1 answer | S2 answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | heldout_structured_01 | 0.4033 | 0.2067 | 0.6300 | 0.9867 | 0.4067 | 1.0000 | 0.9700 | 0.8283 | 0.1611 | 0.4976 | 0.8100 | 0.3333 | 0.1500 | 0.4000 | 0.4100 | 0.9433 | 0.8867 |
| E12-PAIRED | heldout_structured_02 | 0.0333 | 0.1233 | 0.4700 | 0.9867 | 0.0333 | 1.0000 | 0.9633 | 0.8133 | 0.1067 | 0.4578 | 0.8100 | 0.0133 | 0.0767 | 0.3233 | 0.0333 | 0.9333 | 0.8467 |
| E12-PAIRED | heldout_structured_03 | 0.0033 | 0.0033 | 0.4767 | 0.9867 | 0.0033 | 1.0000 | 0.9633 | 0.7800 | 0.0033 | 0.4467 | 0.8100 | 0.0033 | 0.0033 | 0.2633 | 0.0033 | 0.9400 | 0.8533 |
| E12-PAIRED | heldout_structured_04 | 0.9800 | 0.0933 | 0.4367 | 0.9867 | 0.9967 | 1.0000 | 0.9433 | 0.8167 | 0.0867 | 0.4728 | 0.8100 | 0.7700 | 0.0800 | 0.2933 | 0.9567 | 0.9333 | 0.8267 |
| E12-CONTROL | heldout_structured_01 | 0.4633 | 0.0967 | 0.6533 | 0.9700 | 0.4667 | 1.0000 | 0.9533 | 0.8217 | 0.0767 | 0.4639 | 0.8133 | 0.3700 | 0.0667 | 0.4067 | 0.4600 | 0.9633 | 0.8933 |
| E12-CONTROL | heldout_structured_02 | 0.0000 | 0.1633 | 0.4167 | 0.9700 | 0.0000 | 1.0000 | 0.9367 | 0.8267 | 0.1567 | 0.4094 | 0.8133 | 0.0000 | 0.1433 | 0.2633 | 0.0000 | 0.9533 | 0.8567 |
| E12-CONTROL | heldout_structured_03 | 0.0000 | 0.0733 | 0.4367 | 0.9700 | 0.0033 | 1.0000 | 0.9300 | 0.7472 | 0.0583 | 0.3772 | 0.8133 | 0.0000 | 0.0567 | 0.2433 | 0.0167 | 0.9733 | 0.8633 |
| E12-CONTROL | heldout_structured_04 | 0.8600 | 0.0500 | 0.4200 | 0.9700 | 0.8767 | 1.0000 | 0.9333 | 0.8100 | 0.0494 | 0.4217 | 0.8133 | 0.7067 | 0.0400 | 0.2700 | 0.8600 | 0.9600 | 0.8400 |

## Conclusion

- S2 complete field schema does NOT meet all five targets in both arms; see target table for exact per-model pass/fail.
- Strict-chain Executable Accuracy requires parseable evidence + expression and is reported separately from Expression Instance Numeric Accuracy; neither executor output is counted as a model-generated answer.
- No demonstrations with concrete answers were provided; questions, decoding parameters, and adapters are unchanged from S1; original S0/S1 predictions are untouched.
- This is a prompt-level protocol constraint test; it does not train a new model and does not prove internal reasoning.

