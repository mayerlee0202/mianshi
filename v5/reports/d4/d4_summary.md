# D4 core evaluation summary

Prompt protocol and scoring follow v5/D0; E5/E6/E7 predictions are reused from D0, and the four D3 checkpoints are newly evaluated. No Clean Test or ChartQAPro Holdout was used.

New inference: 2696 (expected 2696); reused D0 predictions: 2022. D0 metric match: True.

## Main metrics (all models; checkpoint-432 is the primary Mix/E8 comparison)

| model | val Overall | val Human | val Aug | 37 Native | 37 P2 EvF1 | 37 P2 Exec | Hfull Answer | Hfull EvF1 | Hfull Expr | Hfull Exec | Human native Expr rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E5-25 | 75.00% | 65.33% | 84.67% | 22/37 | 0.00% | 8.11% | 70.00% | 4.67% | 0.00% | 38.67% | 0.00% |
| E6-250 | 72.67% | 64.00% | 81.33% | 25/37 | 22.12% | 29.73% | 90.33% | 86.50% | 13.67% | 37.00% | 0.00% |
| E7-150 | 62.67% | 54.00% | 71.33% | 26/37 | 15.87% | 51.35% | 91.33% | 88.33% | 68.67% | 87.67% | 96.00% |
| Mix-216 | 76.67% | 68.00% | 85.33% | 21/37 | 6.76% | 35.14% | 81.00% | 29.17% | 89.33% | 29.67% | 1.33% |
| Mix-432 | 75.67% | 65.33% | 86.00% | 18/37 | 11.00% | 48.65% | 84.67% | 51.17% | 86.33% | 49.67% | 0.67% |
| E8-216 | 77.00% | 68.67% | 85.33% | 21/37 | 5.86% | 29.73% | 91.33% | 8.33% | 95.67% | 15.33% | 0.67% |
| E8-432 | 75.67% | 65.33% | 86.00% | 23/37 | 3.15% | 27.03% | 89.67% | 16.33% | 89.33% | 20.67% | 1.33% |

## Question 1: E7 vs Mix

| metric | E7 | Mix-432 | Mix-432 minus E7 | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| val_native all content_answer_accuracy | 62.67% | 75.67% | +13.00 pp | [+8.00, +18.00] |
| val_native human content_answer_accuracy | 54.00% | 65.33% | +11.33 pp | [+2.67, +19.33] |
| nat37_native all content_answer_accuracy | 70.27% | 48.65% | -21.62 pp | [-37.84, -5.41] |
| hfull_p2 all execution_accuracy | 87.67% | 49.67% | -38.00 pp | [-45.33, -30.67] |
| hfull_p2 all evidence_f1 | 88.33% | 51.17% | -37.17 pp | [-44.00, -30.33] |
| hfull_p2 all answer_accuracy | 91.33% | 84.67% | -6.67 pp | [-11.00, -2.33] |
| val_native human expression_present | 96.00% | 0.67% | -95.33 pp | [-98.67, -92.00] |
| nat37_native all expression_present | 100.00% | 8.11% | -91.89 pp | [-100.00, -81.08] |

## Question 2: Mix vs E8 (primary checkpoint-432)

| criterion | Mix-432 | E8-432 | E8 minus Mix | 95% paired bootstrap CI | fixed criterion | result |
|---|---:|---:|---:|---:|---|---|
| Human Native | 65.33% | 65.33% | +0.00 pp | [-3.33, +3.33] | >= +2 pp | False |
| Hfull P2 execution | 49.67% | 20.67% | -29.00 pp | [-36.67, -21.33] | >= -2 pp | False |
| Hfull P2 execution vs E7-150 | 87.67% (E7) | 20.67% (E8) | -67.00 pp | [-74.33, -59.67] | >= -5 pp (E8 vs E7) | False |

Preset primary success criteria all met: **False**.

## Question 3: arithmetic reasoning retention (E7 vs Mix vs E8)

| model | Hfull P2 Answer | Hfull P2 EvF1 | Hfull P2 Expr | Hfull P2 Exec | Hfull P2 Consistency | 37 P2 Answer | 37 P2 EvF1 | 37 P2 Exec | 37 Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E7-150 | 91.33% | 88.33% | 68.67% | 87.67% | 89.67% | 62.16% | 15.87% | 51.35% | 26/37 |
| Mix-432 | 84.67% | 51.17% | 86.33% | 49.67% | 56.33% | 70.27% | 11.00% | 48.65% | 18/37 |
| E8-432 | 89.67% | 16.33% | 89.33% | 20.67% | 23.67% | 59.46% | 3.15% | 27.03% | 23/37 |

## Learning curve (checkpoint-216 vs checkpoint-432)

| model | val Human | 37 Native | Hfull Answer | Hfull EvF1 | Hfull Expr | Hfull Exec | Human native Expr rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mix-216 | 68.00% | 21/37 | 81.00% | 29.17% | 89.33% | 29.67% | 1.33% |
| Mix-432 | 65.33% | 18/37 | 84.67% | 51.17% | 86.33% | 49.67% | 0.67% |
| E8-216 | 68.67% | 21/37 | 91.33% | 8.33% | 95.67% | 15.33% | 0.67% |
| E8-432 | 65.33% | 23/37 | 89.67% | 16.33% | 89.33% | 20.67% | 1.33% |

Expression generation rate is reported on natural questions under the Native prompt (and separately for 37 P2, where process tags are explicitly requested) in `expression_rates.csv`.

