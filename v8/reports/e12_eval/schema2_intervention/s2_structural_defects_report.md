# S2 structural defect audit (existing S2 raw outputs; no GPU)

Verifies the three user-reported S2 structural issues from raw model output only; no ground truth required.

| Model | Lookup N | Nonempty expression | Rate | Assignment-start among nonempty | Calc N | Duplicate evidence tags | Rate | Undeclared variable refs (strict AST) | Rate | Undeclared raw fallback | Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E12_PAIRED | 900 | 367 | 0.4078 | 265 (0.7221) | 300 | 47 | 0.1567 | 90 | 0.3000 | 120 | 0.4000 |
| E12_CONTROL | 900 | 283 | 0.3144 | 267 (0.9435) | 300 | 69 | 0.2300 | 78 | 0.2600 | 91 | 0.3033 |

## Notes

- Lookup nonempty expression = standard `<expression>` tag content nonempty on lookup items (900 per model = 4 instructions x 225 lookup).
- Duplicate evidence = more than one `<evidence>` opening or closing tag in calculate output (300 per model = 4 instructions x 75 calculate).
- Undeclared variable (strict AST) = parseable expression AST references a variable name not declared as `variable=` in any evidence tag; function names (`abs`) excluded. Raw fallback also scans expressions whose AST fails to parse; overlap with evidence parse failure is included in CSV.
- These are protocol defects independent of answer correctness and are treated as unresolved structured-output generalization limitations, not new training motivation.

Related: `v8/reports/e12_eval/schema2_intervention/schema2_report.md`, `scoring_supplement.md`.
