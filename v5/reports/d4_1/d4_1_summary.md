# D4.1 process-output error attribution and scoring audit

No retraining or re-inference was performed. Strict scores are unchanged; lenient parsing is a diagnostic only. Normalization only appends a trailing empty unit field to three-field numeric evidence; values, expressions, answers, and gold are not modified.

## Strict vs lenient (H-full 300)

| model | strict format | lenient format | strict exec | lenient exec | strict EvF1 | lenient EvF1 | strict invalid-format & answer-correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| E7 | 300/300 (100.00%) | 300/300 (100.00%) | 87.67% | 87.67% | 88.33% | 88.33% | 0 |
| Mix432 | 195/300 (65.00%) | 277/300 (92.33%) | 49.67% | 73.00% | 51.17% | 60.17% | 88 |
| E8432 | 77/300 (25.67%) | 257/300 (85.67%) | 20.67% | 74.67% | 16.33% | 37.17% | 203 |

Changed predictions and gold unit context:

- E7: changed=0, changed_items=0, gold_has_no_unit=0, gold_has_unit=0.
- Mix432: changed=89, changed_items=172, gold_has_no_unit=27, gold_has_unit=62.
- E8432: changed=195, changed_items=375, gold_has_no_unit=67, gold_has_unit=128.

## Evidence error categories (H-full 300, lenient-normalized parse)

Counts are prediction-level multi-label; a prediction can have multiple issues. `missing_unit_field` counts every prediction where normalization inserted at least one trailing `|`, including predictions that still fail another parse rule. `unit_error` includes missing-field cases; `unit_error_non_missing` excludes them.

| category | E7 | Mix-432 | E8-432 |
|---|---:|---:|---:|
| missing_evidence | 0 | 0 | 0 |
| malformed_evidence | 0 | 20 | 43 |
| missing_unit_field | 0 | 89 | 195 |
| unit_error | 19 | 79 | 124 |
| unit_error_non_missing | 19 | 23 | 11 |
| category_error | 2 | 7 | 4 |
| series_error | 4 | 7 | 9 |
| value_error | 20 | 15 | 18 |
| category_and_series_error | 0 | 4 | 1 |
| missing_or_extra_evidence | 6 | 18 | 14 |
| variable_mapping_error | 0 | 1 | 0 |
| expression_syntax_error | 0 | 2 | 0 |
| missing_expression | 0 | 0 | 0 |
| malformed_evidence_value | 0 | 17 | 42 |

Primary error categories:

| primary | E7 | Mix-432 | E8-432 |
|---|---:|---:|---:|
| category_error | 2 | 6 | 3 |
| expression_syntax_error | 0 | 1 | 0 |
| malformed_evidence | 0 | 20 | 43 |
| missing_or_extra_evidence | 0 | 4 | 1 |
| missing_unit_field | 0 | 83 | 180 |
| no_evidence_error | 261 | 148 | 47 |
| series_error | 4 | 7 | 9 |
| unit_error | 13 | 16 | 8 |
| value_error | 20 | 14 | 9 |
| variable_mapping_error | 0 | 1 | 0 |

## Execution failure decomposition (H-full 300)

| model | mode | success | unparseable evidence | unparseable expression | operand error | expression error | computation error |
|---|---|---:|---:|---:|---:|---:|---:|
| E7 | strict | 263 | 0 | 0 | 20 | 17 | 0 |
| E7 | lenient | 263 | 0 | 0 | 20 | 17 | 0 |
| Mix432 | strict | 149 | 103 | 2 | 23 | 23 | 0 |
| Mix432 | lenient | 219 | 20 | 3 | 33 | 25 | 0 |
| E8432 | strict | 62 | 223 | 0 | 14 | 1 | 0 |
| E8432 | lenient | 224 | 43 | 0 | 29 | 4 | 0 |

## Natural arithmetic 37: E8 vs Mix-432

- E8 corrections vs Mix: **5**; new errors: **0**; correction IDs: dev_h_0027, dev_h_0074, dev_h_0076, dev_h_0089, dev_h_0138.
- Correction classes: {'answer_only_change': 4, 'explicit_calculation_valid': 1}.

| id | gold | Mix raw | E8 raw | E8 P2 execution diagnostic | class |
|---|---|---|---|---:|---|
| dev_h_0027 | 17.05 | <answer>16.05</answer> | <answer>16.95</answer> | False | answer_only_change |
| dev_h_0074 | 39.5 | <answer>36</answer> | <answer>39</answer> | False | answer_only_change |
| dev_h_0076 | 0.4333 | <answer>0.23</answer> | <evidence>a=Across Russia|Sales|6.5|%; b=Across Russia|Average bill|15|%</evidence><expression>a/b</expression><answer>0.43</answer> | True | explicit_calculation_valid |
| dev_h_0089 | 48.3 | <answer>42.3</answer> | <answer>48.3</answer> | False | answer_only_change |
| dev_h_0138 | 38.6 | <answer>0.386</answer> | <answer>38.6</answer> | False | answer_only_change |

Interpretation: lenient normalization recovers most of E8's apparent execution collapse, showing that the dominant strict failure is the missing trailing unit delimiter, not arithmetic execution itself. This does not change the strict D4 result; the output defect is real. Only 1 of the 5 natural-37 corrections has a valid explicit evidence/expression execution; the other 4 are answer-only changes, so the 5/37 gain is exploratory and cannot be attributed entirely to improved calculation.

