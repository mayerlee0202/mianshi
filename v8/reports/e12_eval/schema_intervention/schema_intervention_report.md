# E12 Phase-2 explicit Schema instruction intervention

**Status:** `SCHEMA_INTERVENTION_EVAL_COMPLETE`; inference-only, no training; original held-out predictions untouched.

- Intervention: append exact schema suffix from user to each of the four unseen Structured instructions and run on the same 300 sentinel items per instruction (Stage3 Paraphrase 150 + keyword minimal 150), both E12 arms (2,400 new predictions).
- Schema suffix:

```
Use exactly these XML tags in this order:

<evidence>...</evidence>
<expression>...</expression>
<answer>...</answer>

Always include the answer tag.
For lookup questions, leave the expression empty.
```

- Recovered-most-instructions criterion (>=3/4 instructions with process coverage >=0.90 and mean >=0.90): **False**.

## Per-model summary: baseline no-schema → explicit Schema → canonical reference

| Model | Metric | No-schema baseline (mean of 4) | Explicit Schema (mean of 4) | Canonical same 300 items | Schema worst instruction | Recovery fraction |
|---|---|---:|---:|---:|---|---:|
| E12-PAIRED | parseable_process_coverage | 0.3550 | 0.1067 | 0.9867 | heldout_structured_03 (0.0033) | -0.3931 |
| E12-PAIRED | strict_schema_rate | 0.3600 | 1.0000 | 1.0000 | heldout_structured_01 (1.0000) | 1.0000 |
| E12-PAIRED | strict_accuracy | 0.3500 | 0.9375 | 0.9667 | — | 0.9527 |
| E12-PAIRED | recoverable_answer_accuracy | 0.5425 | 0.9375 | 0.9667 | — | 0.9312 |
| E12-PAIRED | executable_accuracy_calculate | 0.6700 | 0.1933 | 0.8667 | — | -2.4237 |
| E12-PAIRED | evidence_f1_all_samples | 0.8096 | 0.0894 | 0.8100 | — | — |
| E12-PAIRED | semantic_process_fidelity | 0.2800 | 0.0775 | 0.7500 | — | -0.4309 |
| E12-PAIRED | answer_accuracy | 0.3508 | 0.9375 | 0.9667 | heldout_structured_02 (0.9333) | 0.9526 |
| E12-CONTROL | parseable_process_coverage | 0.3308 | 0.0958 | 0.9700 | heldout_structured_04 (0.0500) | -0.3677 |
| E12-CONTROL | strict_schema_rate | 0.3367 | 1.0000 | 1.0000 | heldout_structured_01 (1.0000) | 1.0000 |
| E12-CONTROL | strict_accuracy | 0.3308 | 0.9625 | 0.9700 | — | 0.9883 |
| E12-CONTROL | recoverable_answer_accuracy | 0.4250 | 0.9625 | 0.9700 | — | 0.9862 |
| E12-CONTROL | executable_accuracy_calculate | 0.7700 | 0.2333 | 0.8400 | — | -7.6667 |
| E12-CONTROL | evidence_f1_all_samples | 0.8014 | 0.0853 | 0.8133 | — | -59.9535 |
| E12-CONTROL | semantic_process_fidelity | 0.2692 | 0.0767 | 0.7600 | — | -0.3922 |
| E12-CONTROL | answer_accuracy | 0.3342 | 0.9625 | 0.9700 | heldout_structured_02 (0.9533) | 0.9882 |

## Scoring supplement (pooled over 4 instructions; calculate items only)

| Model | Calculate N | Strict-chain Executable Accuracy | Expression Instance Numeric Accuracy | Evidence parse failures | Evidence parse fail but numeric expression correct | Final answer accuracy (calc) |
|---|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | 300 | 0.1933 | 0.5800 | 217 | 116 | 0.8567 |
| E12-CONTROL | 300 | 0.2333 | 0.6533 | 205 | 126 | 0.8933 |

## Per-instruction process coverage / strict schema / answer accuracy / Evidence F1

| Model | Instruction | N | Process cov before | Process cov schema | Process cov canonical | Strict schema before | Strict schema schema | Answer acc before | Answer acc schema | Evidence F1 before | Evidence F1 schema | Strict Acc schema | Recoverable Acc schema | Executable Acc schema (calc) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | heldout_structured_01 | 300 | 0.4033 | 0.2067 | 0.9867 | 0.4067 | 1.0000 | 0.4100 | 0.9433 | 0.8283 | 0.1611 | 0.9433 | 0.9433 | 0.3067 |
| E12-PAIRED | heldout_structured_02 | 300 | 0.0333 | 0.1233 | 0.9867 | 0.0333 | 1.0000 | 0.0333 | 0.9333 | 0.8133 | 0.1067 | 0.9333 | 0.9333 | 0.3467 |
| E12-PAIRED | heldout_structured_03 | 300 | 0.0033 | 0.0033 | 0.9867 | 0.0033 | 1.0000 | 0.0033 | 0.9400 | 0.7800 | 0.0033 | 0.9400 | 0.9400 | 0.0133 |
| E12-PAIRED | heldout_structured_04 | 300 | 0.9800 | 0.0933 | 0.9867 | 0.9967 | 1.0000 | 0.9567 | 0.9333 | 0.8167 | 0.0867 | 0.9333 | 0.9333 | 0.1067 |
| E12-CONTROL | heldout_structured_01 | 300 | 0.4633 | 0.0967 | 0.9700 | 0.4667 | 1.0000 | 0.4600 | 0.9633 | 0.8217 | 0.0767 | 0.9633 | 0.9633 | 0.2800 |
| E12-CONTROL | heldout_structured_02 | 300 | 0.0000 | 0.1633 | 0.9700 | 0.0000 | 1.0000 | 0.0000 | 0.9533 | 0.8267 | 0.1567 | 0.9533 | 0.9533 | 0.2667 |
| E12-CONTROL | heldout_structured_03 | 300 | 0.0000 | 0.0733 | 0.9700 | 0.0033 | 1.0000 | 0.0167 | 0.9733 | 0.7472 | 0.0583 | 0.9733 | 0.9733 | 0.2267 |
| E12-CONTROL | heldout_structured_04 | 300 | 0.8600 | 0.0500 | 0.9700 | 0.8767 | 1.0000 | 0.8600 | 0.9600 | 0.8100 | 0.0494 | 0.9600 | 0.9600 | 0.1600 |

## Breakdown by task type (pooled over 4 instructions)

| Model | Task | N per instruction | Process cov before | Process cov schema | Strict schema before | Strict schema schema | Answer acc before | Answer acc schema | Evidence F1 before | Evidence F1 schema | Executable before | Executable schema |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | lookup | 225 | 0.3911 | 0.0656 | 0.3944 | 1.0000 | 0.3900 | 0.9644 | 0.8578 | 0.0600 | — | — |
| E12-PAIRED | calculate | 75 | 0.2467 | 0.2300 | 0.2567 | 1.0000 | 0.2333 | 0.8567 | 0.6650 | 0.1778 | 0.6700 | 0.1933 |
| E12-CONTROL | lookup | 225 | 0.3933 | 0.0411 | 0.3956 | 1.0000 | 0.3956 | 0.9856 | 0.8552 | 0.0411 | — | — |
| E12-CONTROL | calculate | 75 | 0.1433 | 0.2600 | 0.1600 | 1.0000 | 0.1500 | 0.8933 | 0.6400 | 0.2178 | 0.7700 | 0.2333 |

## Interpretation

- Adding the explicit schema did NOT restore most instructions to near-canonical process coverage under the pre-stated criterion.
- Explicit schema did recover the **outer tag protocol**: strict schema compliance became 1.0000 for all instructions/models, Strict Accuracy rose from ~0.33–0.35 to 0.9375 (PAIRED) / 0.9625 (CONTROL), and Recoverable Answer Accuracy became identical to Strict Accuracy. Thus the fixed phrase/format wording was indeed insufficient for tag compliance and answer extraction.
- However process coverage and evidence content did **not** recover: mean parseable process coverage fell from ~0.33–0.36 to 0.1067 / 0.0958; Evidence F1 fell from ~0.80–0.81 to 0.0894 / 0.0853; Executable Accuracy fell from 0.67 / 0.77 to 0.1933 / 0.2333; semantic process fidelity fell to 0.0775 / 0.0767. The schema fixed tags/answers while collapsing the evidence field syntax/content (for example `<evidence>2010</evidence>` or value-only evidence missing `a=category|series|value|unit` variables, and unreliable calculate evidence/expression binding).
- Per-instruction schema process coverage is worst for heldout_structured_03 / heldout_structured_04; PAIRED worst 0.0033 (heldout_structured_03), CONTROL worst 0.0500 (heldout_structured_04).
- Therefore this is **not merely an under-described outer tag protocol**; the model also fails to bind visual evidence into the supervised variable/value schema under instruction paraphrase. Per the user decision rule (still severe degradation), a small multi-instruction template supervision experiment is a candidate next step, but no new training was launched here.
- Strict Accuracy and Recoverable Answer Accuracy use only explicit model answers; Executable Accuracy executes model-generated evidence+expression and is reported separately, never as a model-generated answer.
- Even where schema improves output protocol metrics, this intervention is a prompt-level fix; it does not create a new trained checkpoint and does not prove internal reasoning.

