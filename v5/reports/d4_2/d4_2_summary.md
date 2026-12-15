# D4.2 Evidence internal field token, loss, and unit diagnostic audit

No retraining or new generation was performed. The field CE audit uses teacher-forced H-full 300 P2 gold responses only; teacher forcing is an audit forward pass, not a new inference evaluation.

## Three-level Evidence F1 and unit diagnostic (H-full 300)

| model | strict F1 | lenient F1 | ignore-unit F1 | changed predictions | changed gold no-unit | changed gold has-unit |
|---|---:|---:|---:|---:|---:|---:|
| E7 | 88.33% | 88.33% | 93.50% | 0 | 0 | 0 |
| Mix432 | 51.17% | 60.17% | 85.00% | 89 | 27 | 62 |
| E8432 | 16.33% | 37.17% | 77.67% | 195 | 67 | 128 |

The corrected `missing_unit_field` count in D4.1 now matches the number of predictions changed by normalization: Mix-432 89, E8-432 195 (including 15 E8 predictions that still have another parse error). Among E8's 195 changed predictions, 67 gold evidences have no unit and 128 have at least one non-empty unit.

## Token counts in S training data (1,948 examples)

| field | tokens | share of evidence tokens | share of target tokens |
|---|---:|---:|---:|
| category | 15910 | 18.79% | 12.98% |
| series | 20078 | 23.71% | 16.38% |
| value | 13991 | 16.52% | 11.41% |
| unit | 2056 | 2.43% | 1.68% |
| variable | 3896 | 4.60% | 3.18% |
| separator | 17051 | 20.14% | 13.91% |
| evidence_tag | 11688 | 13.80% | 9.53% |
| expression_content | 5947 | 7.02% | 4.85% |
| answer_content | 8030 | 9.48% | 6.55% |
| answer_end | 3896 | 4.60% | 3.18% |

Grouped Evidence shares: content=59.03%, structure_without_tags=27.17%, tags=13.80%, all_evidence=84670 tokens. Unit content is only 2.43% of Evidence tokens; separators/variable/tags dominate the structural share.

## Field mean CE on H-full 300 P2 gold responses

| field | E7 | Mix-432 | E8-432 | tokens (per model) |
|---|---:|---:|---:|---:|
| category | 0.1914 | 0.1561 | 0.0744 | 2314 |
| series | 0.0314 | 0.0303 | 0.0222 | 3084 |
| value | 1.1425 | 0.9358 | 0.7648 | 2724 |
| unit | 0.0241 | 0.0378 | 0.0814 | 340 |
| variable | 0.0000 | 0.0000 | 0.0000 | 600 |
| separator | 0.0509 | 0.1356 | 0.2812 | 2618 |
| evidence_tag | 0.0009 | 0.0000 | 0.0001 | 1800 |
| evidence_content | 0.4496 | 0.3698 | 0.2861 | 8122 |
| evidence_structure_no_tags | 0.0397 | 0.1034 | 0.2147 | 3558 |
| evidence_all | 0.2815 | 0.2501 | 0.2291 | 13480 |
| expression_content | 0.3985 | 0.0991 | 0.0713 | 822 |
| answer_content | 0.0748 | 0.0885 | 0.0666 | 1212 |
| answer_tag | 0.0388 | 0.0428 | 0.0312 | 1796 |

## Field error rates (H-full 300, lenient parse; denominator all gold items unless stated)

| model | field | scope | errors / n | error rate |
|---|---|---|---:|---:|
| E7 | category | all_gold_items | 4/600 | 0.67% |
| E7 | series | all_gold_items | 8/600 | 1.33% |
| E7 | value | all_gold_items | 29/600 | 4.83% |
| E7 | unit | all_gold_items | 46/600 | 7.67% |
| E7 | unit | gold_unit_nonempty_all | 8/412 | 1.94% |
| E7 | structure | predictions_missing_trailing_unit_field | 0/300 | 0.00% |
| E7 | structure | predictions_lenient_parse_failure | 0/300 | 0.00% |
| Mix432 | category | all_gold_items | 62/600 | 10.33% |
| Mix432 | series | all_gold_items | 65/600 | 10.83% |
| Mix432 | value | all_gold_items | 74/600 | 12.33% |
| Mix432 | unit | all_gold_items | 208/600 | 34.67% |
| Mix432 | unit | gold_unit_nonempty_all | 160/412 | 38.83% |
| Mix432 | structure | predictions_missing_trailing_unit_field | 89/300 | 29.67% |
| Mix432 | structure | predictions_lenient_parse_failure | 20/300 | 6.67% |
| E8432 | category | all_gold_items | 98/600 | 16.33% |
| E8432 | series | all_gold_items | 106/600 | 17.67% |
| E8432 | value | all_gold_items | 118/600 | 19.67% |
| E8432 | unit | all_gold_items | 344/600 | 57.33% |
| E8432 | unit | gold_unit_nonempty_all | 314/412 | 76.21% |
| E8432 | structure | predictions_missing_trailing_unit_field | 195/300 | 65.00% |
| E8432 | structure | predictions_lenient_parse_failure | 43/300 | 14.33% |

## Audit conclusion

- Full-set ignore-unit F1 is E7 93.50%, Mix-432 85.00%, E8-432 77.67%; this includes lenient parse failures scoring zero. On the common parseable 251 subset (D4.3), ignore-unit F1 is E7 93.82%, Mix-432 90.84%, E8-432 91.04%, and execution accuracy is 88.05%, 77.29%, 87.65%. That subset is post-outcome selected and does not replace full-set metrics; the prior conclusion that full-set ignore-unit decline alone proves a visual evidence-extraction loss is too strong.
- Unit-kept Evidence F1 and field errors still differ materially: E7 87.85% vs Mix 61.16% vs E8 43.43% on the common parseable subset, and E8 unit errors are 76.21% on non-empty-unit gold items. The unit/structure defect is real.
- E8's CE profile is elevated on structure/unit tokens relative to Mix/E7: separator CE 0.281 vs 0.136/0.051, unit CE 0.081 vs 0.038/0.024, while value CE is lower. This is consistent with structure-aware supervision being a plausible next intervention, but it is diagnostic evidence, not proof that changing weights will improve execution.
- Unit content is a small token fraction (2.43% of Evidence tokens); separators, variable markers and tags are much larger structural parts. E9 should therefore specify which structure tokens receive weight and be evaluated against both strict and ignore-unit F1; do not jump directly to untested weight grids.
- D4.2 did not start E9; data, models, and existing scoring remained unchanged during this audit. See `v5/reports/e9/` for the subsequent field-aware implementation and smoke validation.

