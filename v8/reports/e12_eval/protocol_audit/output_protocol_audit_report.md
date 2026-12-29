# E12 output protocol audit (Phase 1, no GPU)

**Status:** `PROTOCOL_AUDIT_COMPLETE`; existing predictions only; no training/inference in this audit.

- Primary scope: **2,400 held-out Structured outputs** (2 models × 4 unseen Structured instructions × 300 sentinel items).
- Reference scope: **2,400 canonical Structured outputs** (2 models × canonical Structured 750 + keyword Structured 450).
- **Strict Accuracy** = exact standard `<evidence>...</evidence><expression>...</expression><answer>...</answer>` tag sequence (one each, correct order, no extra tags/text) AND explicit standard-tag answer correct.
- **Recoverable Answer Accuracy** = accuracy of a unique explicit answer extracted by a fixed, pre-defined compatible-tag list (`answer`, `final_answer`, `final-answer`, `final answer`, `final`, `result`, and `final answer=VALUE`/`answer=VALUE` attribute forms). Gold is never used to choose a field; multiple distinct candidates are marked ambiguous and not counted as recoverable.
- **Executable Accuracy (strict chain)** = for calculate items only, require parseable model evidence + parseable model expression, execute them with safe arithmetic, then compare the executor result to the gold arithmetic reference value. Executor results are never counted as model-generated correct answers; they are reported as a separate diagnostic. Lookup items have no arithmetic execution (not applicable).
- **Scoring supplement — Expression Instance Numeric Accuracy** = metric_v2 expression-instance check (predicted expression executed against its declared predicted variables; pure numeric expressions can execute even when evidence parsing fails). This measures numerical expression capability without requiring a complete verifiable evidence-expression chain and is distinct from strict-chain Executable Accuracy; neither is counted as a model-generated answer.

## Key metrics (held-out Structured 2,400)

| Model | N | Strict schema | Strict Accuracy | Recoverable answer present | Recoverable Accuracy | Executable Accuracy (calc) | Evidence F1 | Semantic PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 2400 | 0.3483 | 0.3404 | 0.5988 | 0.4838 | 0.7200 | 0.8055 | 0.2746 |
| E12_PAIRED | 1200 | 0.3600 | 0.3500 | 0.6017 | 0.5425 | 0.6700 | 0.8096 | 0.2800 |
| E12_CONTROL | 1200 | 0.3367 | 0.3308 | 0.5958 | 0.4250 | 0.7700 | 0.8014 | 0.2692 |

## Key metrics (canonical Structured reference 2,400)

| Model | N | Strict schema | Strict Accuracy | Recoverable answer present | Recoverable Accuracy | Executable Accuracy (calc) | Evidence F1 | Semantic PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 2400 | 0.9992 | 0.9613 | 1.0000 | 0.9613 | 0.8878 | 0.8552 | 0.7538 |
| E12_PAIRED | 1200 | 0.9983 | 0.9600 | 1.0000 | 0.9600 | 0.8956 | 0.8550 | 0.7533 |
| E12_CONTROL | 1200 | 1.0000 | 0.9625 | 1.0000 | 0.9625 | 0.8800 | 0.8554 | 0.7542 |

## Held-out Structured breakdown by instruction

| Model | Instruction | N | Strict schema | Strict Accuracy | Recoverable Accuracy | Executable Accuracy (calc) | Evidence F1 | Semantic PF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E12_CONTROL | heldout_structured_01 | 300 | 0.4667 | 0.4600 | 0.4600 | 0.7733 | 0.8217 | 0.3700 |
| E12_CONTROL | heldout_structured_02 | 300 | 0.0000 | 0.0000 | 0.3500 | 0.8267 | 0.8267 | 0.0000 |
| E12_CONTROL | heldout_structured_03 | 300 | 0.0033 | 0.0033 | 0.0300 | 0.6667 | 0.7472 | 0.0000 |
| E12_CONTROL | heldout_structured_04 | 300 | 0.8767 | 0.8600 | 0.8600 | 0.8133 | 0.8100 | 0.7067 |
| E12_PAIRED | heldout_structured_01 | 300 | 0.4067 | 0.4067 | 0.4100 | 0.8133 | 0.8283 | 0.3333 |
| E12_PAIRED | heldout_structured_02 | 300 | 0.0333 | 0.0333 | 0.8000 | 0.8533 | 0.8133 | 0.0133 |
| E12_PAIRED | heldout_structured_03 | 300 | 0.0033 | 0.0033 | 0.0033 | 0.1333 | 0.7800 | 0.0033 |
| E12_PAIRED | heldout_structured_04 | 300 | 0.9967 | 0.9567 | 0.9567 | 0.8800 | 0.8167 | 0.7700 |

## Scoring supplement: strict chain vs expression numerical execution

| Scope | Model | N calc | Strict-chain Executable Accuracy | Expression Instance Numeric Accuracy | Evidence parse failures | Evidence parse fail but numeric expr correct | Final answer accuracy (calc) |
|---|---|---:|---:|---:|---:|---:|---:|
| heldout_structured_2400 | ALL | 600 | 0.7200 | 0.7250 | 56 | 3 | 0.1917 |
| heldout_structured_2400 | E12_PAIRED | 300 | 0.6700 | 0.6733 | 19 | 1 | 0.2333 |
| heldout_structured_2400 | E12_CONTROL | 300 | 0.7700 | 0.7767 | 37 | 2 | 0.1500 |
| canonical_structured_2400 | ALL | 900 | 0.8878 | 0.8889 | 29 | 1 | 0.9133 |
| canonical_structured_2400 | E12_PAIRED | 450 | 0.8956 | 0.8978 | 11 | 1 | 0.9111 |
| canonical_structured_2400 | E12_CONTROL | 450 | 0.8800 | 0.8800 | 18 | 0 | 0.9156 |

## Error / distinction taxonomy (held-out Structured 2,400)

| Model | Category | Count | Denominator | Rate |
|---|---|---:|---:|---:|
| ALL | tag_error_answer_correct | 344 | 2400 | 0.1433 |
| ALL | evidence_expr_correct_answer_missing | 320 | 2400 | 0.1333 |
| ALL | evidence_wrong | 485 | 2400 | 0.2021 |
| ALL | evidence_missing_or_invalid | 72 | 2400 | 0.0300 |
| ALL | expression_semantic_wrong_calculate | 327 | 600 | 0.5450 |
| ALL | execution_wrong_calculate | 168 | 600 | 0.2800 |
| ALL | operation_error_calculate | 327 | 600 | 0.5450 |
| ALL | expression_numeric_correct_evidence_parse_failed_calculate | 3 | 600 | 0.0050 |
| ALL | evidence_parse_failed_calculate | 56 | 600 | 0.0933 |
| ALL | answer_present_no_complete_process | 614 | 2400 | 0.2558 |
| ALL | answer_present_not_strict_schema | 601 | 2400 | 0.2504 |
| ALL | executor_correct_model_answer_wrong | 331 | 2400 | 0.1379 |
| ALL | executor_correct_answer_missing | 201 | 2400 | 0.0838 |
| ALL | no_recoverable_answer | 963 | 2400 | 0.4012 |
| ALL | ambiguous_recoverable | 0 | 2400 | 0.0000 |
| E12_PAIRED | tag_error_answer_correct | 231 | 1200 | 0.1925 |
| E12_PAIRED | evidence_expr_correct_answer_missing | 143 | 1200 | 0.1192 |
| E12_PAIRED | evidence_wrong | 238 | 1200 | 0.1983 |
| E12_PAIRED | evidence_missing_or_invalid | 23 | 1200 | 0.0192 |
| E12_PAIRED | expression_semantic_wrong_calculate | 175 | 300 | 0.5833 |
| E12_PAIRED | execution_wrong_calculate | 99 | 300 | 0.3300 |
| E12_PAIRED | operation_error_calculate | 175 | 300 | 0.5833 |
| E12_PAIRED | expression_numeric_correct_evidence_parse_failed_calculate | 1 | 300 | 0.0033 |
| E12_PAIRED | evidence_parse_failed_calculate | 19 | 300 | 0.0633 |
| E12_PAIRED | answer_present_no_complete_process | 296 | 1200 | 0.2467 |
| E12_PAIRED | answer_present_not_strict_schema | 290 | 1200 | 0.2417 |
| E12_PAIRED | executor_correct_model_answer_wrong | 136 | 1200 | 0.1133 |
| E12_PAIRED | executor_correct_answer_missing | 71 | 1200 | 0.0592 |
| E12_PAIRED | no_recoverable_answer | 478 | 1200 | 0.3983 |
| E12_PAIRED | ambiguous_recoverable | 0 | 1200 | 0.0000 |
| E12_CONTROL | tag_error_answer_correct | 113 | 1200 | 0.0942 |
| E12_CONTROL | evidence_expr_correct_answer_missing | 177 | 1200 | 0.1475 |
| E12_CONTROL | evidence_wrong | 247 | 1200 | 0.2058 |
| E12_CONTROL | evidence_missing_or_invalid | 49 | 1200 | 0.0408 |
| E12_CONTROL | expression_semantic_wrong_calculate | 152 | 300 | 0.5067 |
| E12_CONTROL | execution_wrong_calculate | 69 | 300 | 0.2300 |
| E12_CONTROL | operation_error_calculate | 152 | 300 | 0.5067 |
| E12_CONTROL | expression_numeric_correct_evidence_parse_failed_calculate | 2 | 300 | 0.0067 |
| E12_CONTROL | evidence_parse_failed_calculate | 37 | 300 | 0.1233 |
| E12_CONTROL | answer_present_no_complete_process | 318 | 1200 | 0.2650 |
| E12_CONTROL | answer_present_not_strict_schema | 311 | 1200 | 0.2592 |
| E12_CONTROL | executor_correct_model_answer_wrong | 195 | 1200 | 0.1625 |
| E12_CONTROL | executor_correct_answer_missing | 130 | 1200 | 0.1083 |
| E12_CONTROL | no_recoverable_answer | 485 | 1200 | 0.4042 |
| E12_CONTROL | ambiguous_recoverable | 0 | 1200 | 0.0000 |

## Notes and boundaries

- `tag_error_answer_correct` = strict schema fails while a unique compatible-tag answer is correct.
- `evidence_expr_correct_answer_missing` = evidence and expression are correct but no explicit recoverable answer tag/value is present.
- `operation_error_calculate` = calculate item where the generated expression is not semantically correct or executing the generated evidence+expression fails/mismatches the gold arithmetic reference; evidence_wrong is reported separately (categories may overlap).
- `answer_present_no_complete_process` = a compatible answer is present but parseable structured process coverage is false; `answer_present_not_strict_schema` uses strict schema failure instead of parseable coverage.
- `executor_correct_model_answer_wrong` and `executor_correct_answer_missing` explicitly expose cases where the executor result is right but the model did not generate a correct answer; these are NEVER included in Strict or Recoverable Answer Accuracy.
- `expression_numeric_correct_evidence_parse_failed_calculate` reports expression-instance numerical correctness when evidence parsing failed (e.g., pure numeric expression); it is a supplementary capability diagnostic, not strict-chain execution and not a model-generated answer.
- Canonical Structured reference is aggregated from canonical structured 750 + keyword structured 450 per model (1,200/model); it is not the same distribution as held-out Structured and is for diagnostic comparison only.
- No final Clean/Official Test or ChartQAPro Holdout access; no new training; no claim about internal reasoning.

