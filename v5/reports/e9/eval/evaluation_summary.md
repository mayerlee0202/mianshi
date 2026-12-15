# E9 final ablation evaluation

No training was run; E9-216/E9-432 were evaluated on the fixed D4 dev protocol. Historical E5/E6/E7, Mix and E8 predictions were reused. Clean Test, Official Test and ChartQAPro Holdout were not used.

## Main ablation

| model | val Overall | val Human | val Aug | val Strict | val Expr rate | 37 Native | 37 P2 Answer | 37 P2 EvF1 | 37 P2 Exec | Hfull Answer | Hfull EvP/R/F1 | Hfull Exec | Hfull Format |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E5-25 | 75.00% | 65.33% | 84.67% | 75.00% | 0.00% | 22/37 | 56.76% | 0.00% | 8.11% | 70.00% | 4.67% / 4.67% / 4.67% | 38.67% | 45.33% |
| E6-250 | 72.67% | 64.00% | 81.33% | 72.33% | 0.00% | 25/37 | 56.76% | 22.12% | 29.73% | 90.33% | 86.50% / 86.50% / 86.50% | 37.00% | 40.67% |
| E7-150 | 62.67% | 54.00% | 71.33% | 61.33% | 97.67% | 26/37 | 62.16% | 15.87% | 51.35% | 91.33% | 88.33% / 88.33% / 88.33% | 87.67% | 100.00% |
| Mix-216 | 76.67% | 68.00% | 85.33% | 76.67% | 0.67% | 21/37 | 62.16% | 6.76% | 35.14% | 81.00% | 29.17% / 29.17% / 29.17% | 29.67% | 41.33% |
| Mix-432 | 75.67% | 65.33% | 86.00% | 75.67% | 0.33% | 18/37 | 70.27% | 11.00% | 48.65% | 84.67% | 51.17% / 51.17% / 51.17% | 49.67% | 65.00% |
| E8-216 | 77.00% | 68.67% | 85.33% | 77.00% | 0.33% | 21/37 | 64.86% | 5.86% | 29.73% | 91.33% | 8.33% / 8.33% / 8.33% | 15.33% | 18.33% |
| E8-432 | 75.67% | 65.33% | 86.00% | 75.67% | 0.67% | 23/37 | 59.46% | 3.15% | 27.03% | 89.67% | 16.33% / 16.33% / 16.33% | 20.67% | 25.67% |
| E9-216 | 77.00% | 68.00% | 86.00% | 77.00% | 0.00% | 22/37 | 64.86% | 16.22% | 43.24% | 90.00% | 75.67% / 75.67% / 75.67% | 82.33% | 92.00% |
| E9-432 | 75.33% | 64.67% | 86.00% | 75.33% | 0.33% | 20/37 | 56.76% | 14.86% | 40.54% | 92.00% | 78.33% / 78.33% / 78.33% | 85.00% | 96.00% |

## E9-432 fixed success criteria

| criterion | target | E9-432 | passed |
|---|---:|---:|---|
| val_selection_human | {'min_count': 95, 'n': 150, 'min_rate': 0.6333333333333333} | 64.67% (97/150) | True |
| hfull_strict_format_validity | {'min_rate': 0.85} | 96.00% | True |
| hfull_strict_execution_accuracy | {'min_rate': 0.7} | 85.00% | True |
| hfull_strict_evidence_f1 | {'min_rate': 0.65} | 78.33% | True |
| hfull_answer_accuracy | {'min_rate': 0.87} | 92.00% | True |

**All five criteria passed: True**.

## Paired comparisons

| comparison | set/subset/metric | n | both correct | both wrong | corrections | degradations | net | delta pp | 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E9_432_vs_E8_432 | val_native/all/content_answer_accuracy | 300 | 225 | 72 | 1 | 2 | -1 | -0.33 | [-1.67, +0.67] |
| E9_432_vs_E8_432 | val_native/human/content_answer_accuracy | 150 | 97 | 52 | 0 | 1 | -1 | -0.67 | [-2.00, +0.00] |
| E9_432_vs_E8_432 | nat37_native/all/content_answer_accuracy | 37 | 20 | 14 | 0 | 3 | -3 | -8.11 | [-18.92, +0.00] |
| E9_432_vs_E8_432 | hfull_p2/all/answer_accuracy | 300 | 266 | 21 | 10 | 3 | 7 | +2.33 | [+0.00, +5.00] |
| E9_432_vs_E8_432 | hfull_p2/all/evidence_f1 | 300 | None | None | None | None | None | +62.00 | [+54.50, +69.50] |
| E9_432_vs_E8_432 | hfull_p2/all/execution_accuracy | 300 | 59 | 42 | 196 | 3 | 193 | +64.33 | [+56.67, +71.67] |
| E9_432_vs_E8_432 | hfull_p2/all/format_validity | 300 | 73 | 8 | 215 | 4 | 211 | +70.33 | [+63.00, +77.33] |
| E9_432_vs_Mix_432 | val_native/all/content_answer_accuracy | 300 | 222 | 69 | 4 | 5 | -1 | -0.33 | [-2.33, +1.67] |
| E9_432_vs_Mix_432 | val_native/human/content_answer_accuracy | 150 | 95 | 50 | 2 | 3 | -1 | -0.67 | [-4.00, +2.00] |
| E9_432_vs_Mix_432 | nat37_native/all/content_answer_accuracy | 37 | 17 | 16 | 3 | 1 | 2 | +5.41 | [-5.41, +16.22] |
| E9_432_vs_Mix_432 | hfull_p2/all/answer_accuracy | 300 | 250 | 20 | 26 | 4 | 22 | +7.33 | [+3.33, +11.67] |
| E9_432_vs_Mix_432 | hfull_p2/all/evidence_f1 | 300 | None | None | None | None | None | +27.17 | [+19.50, +34.50] |
| E9_432_vs_Mix_432 | hfull_p2/all/execution_accuracy | 300 | 142 | 38 | 113 | 7 | 106 | +35.33 | [+27.67, +43.00] |
| E9_432_vs_Mix_432 | hfull_p2/all/format_validity | 300 | 191 | 8 | 97 | 4 | 93 | +31.00 | [+24.00, +38.00] |
| E9_432_vs_E7 | val_native/all/content_answer_accuracy | 300 | 174 | 60 | 52 | 14 | 38 | +12.67 | [+7.67, +17.67] |
| E9_432_vs_E7 | val_native/human/content_answer_accuracy | 150 | 69 | 41 | 28 | 12 | 16 | +10.67 | [+2.67, +18.67] |
| E9_432_vs_E7 | nat37_native/all/content_answer_accuracy | 37 | 17 | 8 | 3 | 9 | -6 | -16.22 | [-32.43, +0.00] |
| E9_432_vs_E7 | hfull_p2/all/answer_accuracy | 300 | 267 | 17 | 9 | 7 | 2 | +0.67 | [-2.33, +3.67] |
| E9_432_vs_E7 | hfull_p2/all/evidence_f1 | 300 | None | None | None | None | None | -10.00 | [-14.67, -5.83] |
| E9_432_vs_E7 | hfull_p2/all/execution_accuracy | 300 | 246 | 28 | 9 | 17 | -8 | -2.67 | [-7.00, +1.33] |
| E9_432_vs_E7 | hfull_p2/all/format_validity | 300 | 288 | 0 | 0 | 12 | -12 | -4.00 | [-7.00, -1.33] |
| E9_432_vs_E9_216 | val_native/all/content_answer_accuracy | 300 | 221 | 64 | 5 | 10 | -5 | -1.67 | [-4.33, +0.67] |
| E9_432_vs_E9_216 | val_native/human/content_answer_accuracy | 150 | 93 | 44 | 4 | 9 | -5 | -3.33 | [-8.00, +1.33] |
| E9_432_vs_E9_216 | nat37_native/all/content_answer_accuracy | 37 | 19 | 14 | 1 | 3 | -2 | -5.41 | [-16.22, +5.41] |
| E9_432_vs_E9_216 | hfull_p2/all/answer_accuracy | 300 | 267 | 21 | 9 | 3 | 6 | +2.00 | [-0.33, +4.33] |
| E9_432_vs_E9_216 | hfull_p2/all/evidence_f1 | 300 | None | None | None | None | None | +2.67 | [-0.17, +5.67] |
| E9_432_vs_E9_216 | hfull_p2/all/execution_accuracy | 300 | 237 | 35 | 18 | 10 | 8 | +2.67 | [-1.33, +6.67] |
| E9_432_vs_E9_216 | hfull_p2/all/format_validity | 300 | 272 | 8 | 16 | 4 | 12 | +4.00 | [+1.00, +7.33] |

## Mechanism: field CE and unit reliability

| field | E8-432 CE | E9-216 CE | E9-432 CE | E9-432 - E8-432 |
|---|---:|---:|---:|---:|
| category | 0.0741 | 0.0522 | 0.0610 | -0.0131 |
| series | 0.0223 | 0.0194 | 0.0301 | +0.0077 |
| value | 0.7648 | 0.7469 | 0.9933 | +0.2284 |
| unit | 0.0565 | 0.0123 | 0.0143 | -0.0422 |
| value_separator | 1.0259 | 0.1341 | 0.0824 | -0.9435 |
| separator | 0.0618 | 0.0979 | 0.0859 | +0.0241 |
| evidence_tag | 0.0001 | 0.0002 | 0.0002 | +0.0001 |
| expression_content | 0.0004 | 0.0069 | 0.0024 | +0.0020 |
| answer_content | 0.0659 | 0.0610 | 0.0622 | -0.0036 |

Unit/format reliability (H-full 300):

| model | missing-unit predictions | missing-unit operand count | unit error (gold unit nonempty) | strict format valid | strict exec | strict EvF1 | lenient exec | ignore-unit F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E7-150 | 0/300 | 0 | 2.91% | 300/300 | 87.67% | 88.33% | 87.67% | 93.50% |
| Mix-432 | 89/300 | 172 | 43.20% | 195/300 | 49.67% | 51.17% | 73.00% | 85.00% |
| E8-432 | 195/300 | 375 | 79.61% | 77/300 | 20.67% | 16.33% | 74.67% | 77.67% |
| E9-432 | 6/300 | 12 | 10.44% | 288/300 | 85.00% | 78.33% | 87.00% | 88.83% |

Common parseable subset across E7/Mix-432/E8-432/E9-432: n=249. Error attribution and execution decomposition are reported for both all_300 and this common parseable subset in CSV.

## E9-216 vs E9-432 (learning curve)

| model | val Human | 37 Native | 37 P2 Exec | Hfull Answer | Hfull EvF1 | Hfull Exec | Hfull Format |
|---|---:|---:|---:|---:|---:|---:|---:|
| E9-216 | 68.00% | 22/37 | 43.24% | 90.00% | 75.67% | 82.33% | 92.00% |
| E9-432 | 64.67% | 20/37 | 40.54% | 92.00% | 78.33% | 85.00% | 96.00% |

## Evaluation integrity

- New inference: 1348/1348; historical reused: 4718.
- Adapter/manifest/config/ID/empty/error checks: all_pass=True.
- EOS field was not stored by frozen D4 inference output; truncation and max-token behavior are audited via `truncated` and `output_tokens`.

Strict scoring remains primary; lenient/ignore-unit are diagnostics only.
