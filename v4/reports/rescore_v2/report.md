# Rescore v2 report

## val_selection

| Model | Prompt | Answer | Content | Strict | Evidence F1 | Exec Acc | Format |
|---|---:|---:|---:|---:|---:|---:|---:|
| E5 | P0 | 0.773 | 0.773 | 0.773 | N/A | N/A | 1.000 |
| E5 | P1 | 0.553 | 0.553 | 0.553 | N/A | N/A | 0.100 |
| E5 | P2 | 0.323 | 0.323 | 0.323 | N/A | N/A | 0.240 |
| E6 | P0 | 0.717 | 0.733 | 0.717 | N/A | N/A | 0.057 |
| E6 | P1 | 0.617 | 0.617 | 0.617 | N/A | N/A | 0.843 |
| E6 | P2 | 0.520 | 0.520 | 0.520 | N/A | N/A | 0.870 |
| E7 | P0 | 0.573 | 0.587 | 0.573 | N/A | N/A | 0.020 |
| E7 | P1 | 0.640 | 0.640 | 0.640 | N/A | N/A | 0.960 |
| E7 | P2 | 0.353 | 0.353 | 0.353 | N/A | N/A | 0.530 |

## H-full

| Model | Prompt | Answer | Content | Strict | Evidence F1 | Exec Acc | Format |
|---|---:|---:|---:|---:|---:|---:|---:|
| E5 | P0 | 0.687 | 0.687 | 0.687 | N/A | N/A | 0.997 |
| E5 | P1 | 0.660 | 0.660 | 0.660 | 0.0016666666666666668 | N/A | 0.023 |
| E5 | P2 | 0.697 | 0.697 | 0.697 | 0.04666666666666667 | 0.38666666666666666 | 0.453 |
| E6 | P0 | 0.933 | 0.933 | 0.933 | N/A | N/A | 0.053 |
| E6 | P1 | 0.947 | 0.947 | 0.947 | 0.695 | N/A | 0.793 |
| E6 | P2 | 0.903 | 0.903 | 0.903 | 0.865 | 0.37 | 0.407 |
| E7 | P0 | 0.940 | 0.940 | 0.940 | N/A | N/A | 0.000 |
| E7 | P1 | 0.930 | 0.930 | 0.930 | 0.6316666666666667 | N/A | 0.727 |
| E7 | P2 | 0.913 | 0.913 | 0.913 | 0.8833333333333333 | 0.8766666666666667 | 1.000 |

## H-clean comparison

See `h_clean_comparison.csv`.

## Focus answers

1. E7 natural content answer: P0=0.587, P1=0.640, P2=0.353. P0/P1 are not high; P2 is lower.
2. E7 corrected Evidence F1: H-full P2=0.883. This is the strongest corrected evidence result.
3. Unseen template: compare by_template.csv. E7 P2 seen answer=0.933 vs unseen=0.893; evidence F1 seen=0.880 vs unseen=0.887. No clear unseen collapse.
4. E6 vs E7 execution accuracy: H-full P2 E6=0.370, E7=0.877; E7 gap is large, consistent with expression supervision value.

## Files

`summary.csv`, `integrity_check.json`, `format_analysis.csv`, `by_operation.csv`, `by_template.csv`, `by_chart_type.csv`, `by_source.csv`, `h_clean_comparison.csv`, `e4_p0_diagnosis.md`.
