# D6.2 Supplemental Diagnostics Report

Frozen commit: `e9f2cc5`; existing 320 predictions only; no retraining/re-inference; frozen D6.2 reports were not overwritten.

## Inputs and boundaries

- Counterfactual manifest SHA256: `0343d06ffb7565e5ef8fe1a18e2dc48281bd55e8deb9820536df21730e4ed132`
- D6.2 protocol SHA256: `f0c606907edf4efd32cd253d2bb53f146797b632127a50baeb1bde9fb978f345`
- Eval manifest SHA256: `6fd639d061c6109e6927de171549e336c7a4719e96dd9eb9985b31b4b1e89b04`
- Frozen D6.2 paired records SHA256: `80e8d3488b3ce59a0e57a79da1ea1a05404f519258b6f3cb847fa49ca203ebee`
- Reliable explicit unit pair count: 19/40 (details in `supplement_reliable_units.csv`)
- Final test sets were not accessed; checkpoints and frozen scoring were not modified.

## 1. High-precision answer scoring

`5%` = preserved frozen D6.2 answer score; `HP` = absolute error <= 0.005000001 against unrounded manifest answer value.

| model | 5% Orig | 5% CF | 5% Paired | HP Orig | HP CF | HP Paired |
|---|---:|---:|---:|---:|---:|---:|
| E7-150 | 97.50% (39/40) | 97.50% (39/40) | 97.50% (39/40) | 85.00% (34/40) | 87.50% (35/40) | 80.00% (32/40) |
| Mix | 95.00% (38/40) | 100.00% (40/40) | 95.00% (38/40) | 82.50% (33/40) | 87.50% (35/40) | 77.50% (31/40) |
| E8 | 97.50% (39/40) | 97.50% (39/40) | 97.50% (39/40) | 80.00% (32/40) | 85.00% (34/40) | 72.50% (29/40) |
| E9-432 | 100.00% (40/40) | 100.00% (40/40) | 100.00% (40/40) | 87.50% (35/40) | 92.50% (37/40) | 82.50% (33/40) |

## 2. Evidence decomposition (original and counterfactual separately)

Strict = category + series + value (frozen formal matching). Category+Value ignores series/unit. Series/Unit are field-level diagnostics, not replacements for formal strict metrics. Unit denominators are only outputs in the reliable-unit subset. Both-operands paired is full 40-pair denominator.

### E7-150

| scope | Strict target | Strict non-target | Both operands strict | Category+Value target | Series match any | Series match all | Unit match any (reliable) | Unit match all (reliable) | Parse success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 92.50% (37/40) | 92.50% (37/40) | 92.50% (37/40) | 100.00% (40/40) | 92.50% (37/40) | 92.50% (37/40) | 21.05% (4/19) | 21.05% (4/19) | 100.00% (40/40) |
| Counterfactual | 97.50% (39/40) | 97.50% (39/40) | 97.50% (39/40) | 100.00% (40/40) | 97.50% (39/40) | 97.50% (39/40) | 21.05% (4/19) | 21.05% (4/19) | 100.00% (40/40) |
| Paired | — | — | 92.50% (37/40) | 100.00% (40/40) | — | — | — | — | — |

### Mix

| scope | Strict target | Strict non-target | Both operands strict | Category+Value target | Series match any | Series match all | Unit match any (reliable) | Unit match all (reliable) | Parse success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 35.00% (14/40) | 35.00% (14/40) | 35.00% (14/40) | 87.50% (35/40) | 35.00% (14/40) | 35.00% (14/40) | 26.32% (5/19) | 26.32% (5/19) | 95.00% (38/40) |
| Counterfactual | 45.00% (18/40) | 45.00% (18/40) | 45.00% (18/40) | 87.50% (35/40) | 45.00% (18/40) | 45.00% (18/40) | 26.32% (5/19) | 26.32% (5/19) | 95.00% (38/40) |
| Paired | — | — | 35.00% (14/40) | 87.50% (35/40) | — | — | — | — | — |

### E8

| scope | Strict target | Strict non-target | Both operands strict | Category+Value target | Series match any | Series match all | Unit match any (reliable) | Unit match all (reliable) | Parse success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 62.50% (25/40) | 62.50% (25/40) | 62.50% (25/40) | 85.00% (34/40) | 62.50% (25/40) | 62.50% (25/40) | 42.11% (8/19) | 42.11% (8/19) | 90.00% (36/40) |
| Counterfactual | 70.00% (28/40) | 70.00% (28/40) | 70.00% (28/40) | 87.50% (35/40) | 70.00% (28/40) | 70.00% (28/40) | 42.11% (8/19) | 42.11% (8/19) | 92.50% (37/40) |
| Paired | — | — | 60.00% (24/40) | 85.00% (34/40) | — | — | — | — | — |

### E9-432

| scope | Strict target | Strict non-target | Both operands strict | Category+Value target | Series match any | Series match all | Unit match any (reliable) | Unit match all (reliable) | Parse success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 72.50% (29/40) | 72.50% (29/40) | 72.50% (29/40) | 97.50% (39/40) | 72.50% (29/40) | 72.50% (29/40) | 36.84% (7/19) | 36.84% (7/19) | 97.50% (39/40) |
| Counterfactual | 75.00% (30/40) | 75.00% (30/40) | 75.00% (30/40) | 97.50% (39/40) | 75.00% (30/40) | 75.00% (30/40) | 42.11% (8/19) | 42.11% (8/19) | 97.50% (39/40) |
| Paired | — | — | 70.00% (28/40) | 97.50% (39/40) | — | — | — | — | — |

## 3. Arithmetic error diagnostics

All denominators are 40 outputs per image variant; unexecutable/parse-failed outputs remain incorrect in the full denominator. `Operands` = both target and non-target strict evidence correct. `Expr` = safe-parsed expression semantically matches the required operation on mapped target/non-target variables. `Ans=Exec` = direct numeric answer equals executed model expression (abs <= 0.005000001). `Exec=Gold` = executed expression equals unrounded gold (abs <= 0.005000001).

| model | variant | Operands correct | Expr parse OK | Expr correct | Ans=Exec | Exec=Gold | Executable |
|---|---|---:|---:|---:|---:|---:|---:|
| E7-150 | Original | 92.50% (37/40) | 100.00% (40/40) | 100.00% (40/40) | 85.00% (34/40) | 100.00% (40/40) | 100.00% (40/40) |
| E7-150 | Counterfactual | 97.50% (39/40) | 100.00% (40/40) | 100.00% (40/40) | 87.50% (35/40) | 100.00% (40/40) | 100.00% (40/40) |
| Mix | Original | 35.00% (14/40) | 100.00% (40/40) | 85.00% (34/40) | 80.00% (32/40) | 92.50% (37/40) | 95.00% (38/40) |
| Mix | Counterfactual | 45.00% (18/40) | 100.00% (40/40) | 87.50% (35/40) | 82.50% (33/40) | 95.00% (38/40) | 95.00% (38/40) |
| E8 | Original | 62.50% (25/40) | 100.00% (40/40) | 82.50% (33/40) | 75.00% (30/40) | 87.50% (35/40) | 90.00% (36/40) |
| E8 | Counterfactual | 70.00% (28/40) | 100.00% (40/40) | 85.00% (34/40) | 80.00% (32/40) | 90.00% (36/40) | 92.50% (37/40) |
| E9-432 | Original | 72.50% (29/40) | 100.00% (40/40) | 97.50% (39/40) | 85.00% (34/40) | 97.50% (39/40) | 97.50% (39/40) |
| E9-432 | Counterfactual | 75.00% (30/40) | 100.00% (40/40) | 97.50% (39/40) | 90.00% (36/40) | 97.50% (39/40) | 97.50% (39/40) |

## 4. Deterministic expression execution comparison

Safe AST whitelist parser (+ - * / parentheses, unary signs, numeric constants, abs); no Python `eval`; only model-generated evidence and expression are used. Unexecutable outputs remain in full denominators. Primary counts below use high-precision answer correctness; 5% counts and per-variant/paired scopes are in `supplement_summary.csv` and `supplement_summary.json`.

| model | scope | Coverage | Direct 5% | Exec 5% | Direct HP | Exec HP | Corrected (HP) | Degraded (HP) | Unexecutable |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E7-150 | All 80 | 100.00% (80/80) | 97.50% (78/80) | 100.00% (80/80) | 86.25% (69/80) | 100.00% (80/80) | 13.75% (11/80) | 0.00% (0/80) | 0.00% (0/80) |
| E7-150 | Original 40 | 100.00% (40/40) | 97.50% (39/40) | 100.00% (40/40) | 85.00% (34/40) | 100.00% (40/40) | 15.00% (6/40) | 0.00% (0/40) | 0.00% (0/40) |
| E7-150 | Counterfactual 40 | 100.00% (40/40) | 97.50% (39/40) | 100.00% (40/40) | 87.50% (35/40) | 100.00% (40/40) | 12.50% (5/40) | 0.00% (0/40) | 0.00% (0/40) |
| Mix | All 80 | 95.00% (76/80) | 97.50% (78/80) | 93.75% (75/80) | 85.00% (68/80) | 93.75% (75/80) | 13.75% (11/80) | 0.00% (0/80) | 5.00% (4/80) |
| Mix | Original 40 | 95.00% (38/40) | 95.00% (38/40) | 92.50% (37/40) | 82.50% (33/40) | 92.50% (37/40) | 15.00% (6/40) | 0.00% (0/40) | 5.00% (2/40) |
| Mix | Counterfactual 40 | 95.00% (38/40) | 100.00% (40/40) | 95.00% (38/40) | 87.50% (35/40) | 95.00% (38/40) | 12.50% (5/40) | 0.00% (0/40) | 5.00% (2/40) |
| E8 | All 80 | 91.25% (73/80) | 97.50% (78/80) | 88.75% (71/80) | 82.50% (66/80) | 88.75% (71/80) | 13.75% (11/80) | 0.00% (0/80) | 8.75% (7/80) |
| E8 | Original 40 | 90.00% (36/40) | 97.50% (39/40) | 87.50% (35/40) | 80.00% (32/40) | 87.50% (35/40) | 15.00% (6/40) | 0.00% (0/40) | 10.00% (4/40) |
| E8 | Counterfactual 40 | 92.50% (37/40) | 97.50% (39/40) | 90.00% (36/40) | 85.00% (34/40) | 90.00% (36/40) | 12.50% (5/40) | 0.00% (0/40) | 7.50% (3/40) |
| E9-432 | All 80 | 97.50% (78/80) | 100.00% (80/80) | 97.50% (78/80) | 90.00% (72/80) | 97.50% (78/80) | 10.00% (8/80) | 0.00% (0/80) | 2.50% (2/80) |
| E9-432 | Original 40 | 97.50% (39/40) | 100.00% (40/40) | 97.50% (39/40) | 87.50% (35/40) | 97.50% (39/40) | 12.50% (5/40) | 0.00% (0/40) | 2.50% (1/40) |
| E9-432 | Counterfactual 40 | 97.50% (39/40) | 100.00% (40/40) | 97.50% (39/40) | 92.50% (37/40) | 97.50% (39/40) | 7.50% (3/40) | 0.00% (0/40) | 2.50% (1/40) |

Paired execution checks (denominator 40 pairs; both images):

- E7-150: executable both 100.00% (40/40); direct paired HP 80.00% (32/40); executed paired HP 100.00% (40/40); executed paired 5% 100.00% (40/40)
- Mix: executable both 95.00% (38/40); direct paired HP 77.50% (31/40); executed paired HP 92.50% (37/40); executed paired 5% 92.50% (37/40)
- E8: executable both 90.00% (36/40); direct paired HP 72.50% (29/40); executed paired HP 87.50% (35/40); executed paired 5% 87.50% (35/40)
- E9-432: executable both 97.50% (39/40); direct paired HP 82.50% (33/40); executed paired HP 97.50% (39/40); executed paired 5% 97.50% (39/40)

## 5. By-operation results

Full per-operation metrics in `supplement_by_operation.csv`; key summary below (O=original, CF=counterfactual, Pair=paired, HP=high precision).

### E7-150

| op | HP O | HP CF | HP Pair | Both strict Pair | Expr O | Expr CF | Ans=Exec O | Ans=Exec CF | Exec=Gold O | Exec=Gold CF | Coverage | Direct HP | Exec HP | Corr | Degr | Unexec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | 100.00% (10/10) | 90.00% (9/10) | 90.00% (9/10) | 80.00% (8/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| difference | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 90.00% (9/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 90.00% (18/20) | 100.00% (20/20) | 10.00% (2/20) | 0.00% (0/20) | 0.00% (0/20) |
| average | 90.00% (9/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| ratio | 60.00% (6/10) | 70.00% (7/10) | 50.00% (5/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 60.00% (6/10) | 70.00% (7/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 65.00% (13/20) | 100.00% (20/20) | 35.00% (7/20) | 0.00% (0/20) | 0.00% (0/20) |

### Mix

| op | HP O | HP CF | HP Pair | Both strict Pair | Expr O | Expr CF | Ans=Exec O | Ans=Exec CF | Exec=Gold O | Exec=Gold CF | Coverage | Direct HP | Exec HP | Corr | Degr | Unexec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | 100.00% (10/10) | 90.00% (9/10) | 90.00% (9/10) | 30.00% (3/10) | 80.00% (8/10) | 80.00% (8/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| difference | 80.00% (8/10) | 100.00% (10/10) | 80.00% (8/10) | 50.00% (5/10) | 70.00% (7/10) | 80.00% (8/10) | 70.00% (7/10) | 80.00% (8/10) | 70.00% (7/10) | 80.00% (8/10) | 80.00% (16/20) | 90.00% (18/20) | 75.00% (15/20) | 5.00% (1/20) | 0.00% (0/20) | 20.00% (4/20) |
| average | 90.00% (9/10) | 100.00% (10/10) | 90.00% (9/10) | 40.00% (4/10) | 100.00% (10/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| ratio | 60.00% (6/10) | 60.00% (6/10) | 50.00% (5/10) | 20.00% (2/10) | 90.00% (9/10) | 90.00% (9/10) | 60.00% (6/10) | 60.00% (6/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 60.00% (12/20) | 100.00% (20/20) | 40.00% (8/20) | 0.00% (0/20) | 0.00% (0/20) |

### E8

| op | HP O | HP CF | HP Pair | Both strict Pair | Expr O | Expr CF | Ans=Exec O | Ans=Exec CF | Exec=Gold O | Exec=Gold CF | Coverage | Direct HP | Exec HP | Corr | Degr | Unexec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | 100.00% (10/10) | 90.00% (9/10) | 90.00% (9/10) | 60.00% (6/10) | 90.00% (9/10) | 90.00% (9/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| difference | 80.00% (8/10) | 90.00% (9/10) | 80.00% (8/10) | 60.00% (6/10) | 70.00% (7/10) | 70.00% (7/10) | 70.00% (7/10) | 80.00% (8/10) | 70.00% (7/10) | 70.00% (7/10) | 80.00% (16/20) | 85.00% (17/20) | 70.00% (14/20) | 5.00% (1/20) | 0.00% (0/20) | 20.00% (4/20) |
| average | 90.00% (9/10) | 100.00% (10/10) | 90.00% (9/10) | 80.00% (8/10) | 90.00% (9/10) | 90.00% (9/10) | 80.00% (8/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (18/20) | 95.00% (19/20) | 90.00% (18/20) | 5.00% (1/20) | 0.00% (0/20) | 10.00% (2/20) |
| ratio | 50.00% (5/10) | 60.00% (6/10) | 30.00% (3/10) | 40.00% (4/10) | 80.00% (8/10) | 90.00% (9/10) | 50.00% (5/10) | 60.00% (6/10) | 90.00% (9/10) | 100.00% (10/10) | 95.00% (19/20) | 55.00% (11/20) | 95.00% (19/20) | 40.00% (8/20) | 0.00% (0/20) | 5.00% (1/20) |

### E9-432

| op | HP O | HP CF | HP Pair | Both strict Pair | Expr O | Expr CF | Ans=Exec O | Ans=Exec CF | Exec=Gold O | Exec=Gold CF | Coverage | Direct HP | Exec HP | Corr | Degr | Unexec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | 100.00% (10/10) | 90.00% (9/10) | 90.00% (9/10) | 60.00% (6/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| difference | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 70.00% (7/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (18/20) | 100.00% (20/20) | 90.00% (18/20) | 0.00% (0/20) | 0.00% (0/20) | 10.00% (2/20) |
| average | 90.00% (9/10) | 100.00% (10/10) | 90.00% (9/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 90.00% (9/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 95.00% (19/20) | 100.00% (20/20) | 5.00% (1/20) | 0.00% (0/20) | 0.00% (0/20) |
| ratio | 60.00% (6/10) | 80.00% (8/10) | 50.00% (5/10) | 60.00% (6/10) | 100.00% (10/10) | 100.00% (10/10) | 60.00% (6/10) | 80.00% (8/10) | 100.00% (10/10) | 100.00% (10/10) | 100.00% (20/20) | 70.00% (14/20) | 100.00% (20/20) | 30.00% (6/20) | 0.00% (0/20) | 0.00% (0/20) |

## 6. Representative error/behavior cases

Selected deterministically from actual per-output rows (full cases with raw outputs in `supplement_cases.csv`).

| reason | model | pair_id | variant | op | direct_hp | strict_target | expr_correct | executable | executed_value | exec=gold | outcome_hp |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| high_precision_vs_5pct_disagreement | E7-150 | cf_average_10 | original | average | False | True | True | True | 22.990000000000002 | True | corrected |
| category_value_correct_but_series_wrong | E7-150 | cf_ratio_04 | counterfactual | ratio | True | False | True | True | 1.8304190571214767 | True | unchanged_correct |
| expression_wrong_with_parseable_evidence | E8 | cf_difference_05 | counterfactual | difference | False | True | False | True | -354.29999999999995 | False | unchanged_wrong |
| answer_inconsistent_with_execution | E7-150 | cf_difference_02 | counterfactual | difference | False | True | True | True | 12506170.2 | True | corrected |
| execution_result_not_gold | E8 | cf_difference_05 | original | difference | False | False | False | True | -471.0 | False | unchanged_wrong |
| execution_corrects_direct_answer | E7-150 | cf_difference_02 | original | difference | False | True | True | True | 10856148.0 | True | corrected |
| unexecutable | E8 | cf_average_06 | counterfactual | average | True | False | False | False | None | False | unexecutable |
| operands_wrong | E7-150 | cf_ratio_04 | original | ratio | True | False | True | True | 1.5916687453230232 | True | unchanged_correct |
| reliable_unit_match_available | E7-150 | cf_average_03 | counterfactual | average | True | True | True | True | 46.325 | True | unchanged_correct |

Case raw output snippets:

- **high_precision_vs_5pct_disagreement** — E7-150 / cf_average_10 / original (average), direct answer `23.0`, gold `22.99` (true `22.990000000000002`), expression `(a+b)/2`: `<evidence>a=Consumer & Business Banking|Revenue in billion U.S. dollars|29.86|billion; b=Global Markets|Revenue in billion U.S. dollars|16.12|billion</evidence><expression>(a+b)/2</expression><answer>23.0</answer>`
- **category_value_correct_but_series_wrong** — E7-150 / cf_ratio_04 / counterfactual (ratio), direct answer `1.83`, gold `1.83` (true `1.8304190571214767`), expression `a/b`: `<evidence>a=Marshawn Lynch|series|7338.15|; b=Ricky Watters|series|4009|</evidence><expression>a/b</expression><answer>1.83</answer>`
- **expression_wrong_with_parseable_evidence** — E8 / cf_difference_05 / counterfactual (difference), direct answer `-354.3 thousand metric tons`, gold `354.30` (true `354.29999999999995`), expression `a-b`: `<evidence>a=2016|Import volume in thousand metric tons|894.7|thousand metric tons; b=2014|Import volume in thousand metric tons|1249|thousand metric tons</evidence><expression>a-b</expression><answer>-354.3 thousand metr...`
- **answer_inconsistent_with_execution** — E7-150 / cf_difference_02 / counterfactual (difference), direct answer `11210170.2`, gold `12506170.20` (true `12506170.2`), expression `abs(a-b)`: `<evidence>a=Jun 9 - Jun 30, 2008, Illinois, Iowa, Kansas|Number of people affected|12650170.2|; b=Jun 30 - Jul 23, 2002, New Braunfels, Bandera|Number of people affected|144000|</evidence><expression>abs(a-b)</expression...`
- **execution_result_not_gold** — E8 / cf_difference_05 / original (difference), direct answer `-471 thousand metric tons`, gold `471.00` (true `471.0`), expression `a-b`: `<evidence>a=2016|Import volume in thousand metric tons series|778|thousand metric tons; b=2014|Import volume in thousand metric tons series|1249|thousand metric tons</evidence><expression>a-b</expression><answer>-471 tho...`
- **execution_corrects_direct_answer** — E7-150 / cf_difference_02 / original (difference), direct answer `9560148`, gold `10856148.00` (true `10856148.0`), expression `abs(a-b)`: `<evidence>a=Jun 9 - Jun 30, 2008, Illinois, Iowa, Kansas|Number of people affected|11000148|; b=Jun 30 - Jul 23, 2002, New Braunfels, Bandera|Number of people affected|144000|</evidence><expression>abs(a-b)</expression><...`
- **unexecutable** — E8 / cf_average_06 / counterfactual (average), direct answer `2801.73`, gold `2801.73` (true `2801.73`), expression `(a+b)/2`: `<evidence>a=2019|Revenue in million U.S. dollars|3175.16; b=2013|Revenue in million U.S. dollars|2428.3</evidence><expression>(a+b)/2</expression><answer>2801.73</answer>`
- **operands_wrong** — E7-150 / cf_ratio_04 / original (ratio), direct answer `1.59`, gold `1.59` (true `1.5916687453230232`), expression `a/b`: `<evidence>a=Marshawn Lynch|series|6381|; b=Ricky Watters|series|4009|</evidence><expression>a/b</expression><answer>1.59</answer>`
- **reliable_unit_match_available** — E7-150 / cf_average_03 / counterfactual (average), direct answer `46.32 million`, gold `46.33` (true `46.325`), expression `(a+b)/2`: `<evidence>a=Q3 '18|Unit sales in millions|51.62|million; b=Q3 '17|Unit sales in millions|41.03|million</evidence><expression>(a+b)/2</expression><answer>46.32 million</answer>`

## Definitions and files

- High-precision threshold: `0.005000001` absolute error against unrounded manifest answer value (`Decimal`), not rounded gold string.
- Frozen 5% relaxed flags are taken from preserved D6.2 `paired_records.jsonl`; the original D6.2 reports were not overwritten.
- Strict evidence = category + series + value with tolerance `1e-9*max(1,abs(gold))`, target and non-target separately; category+value ignores series/unit; series/unit are diagnostics only and are NOT substitutions for formal strict metrics.
- Unit subset: explicit series unit labels extracted from parentheses `(in ...)` or `in ...` containing known unit words (`thousand/million/billion/euro/dollar/yen/metric ton/barrel per day`); canonicalized singular/currency/scale aliases; `unit_match_any` and `unit_match_all` both reported, denominator only reliable-subset outputs.
- Both operands strictly correct paired: strict target and strict non-target correct on both original and counterfactual images, denominator all 40 pairs.
- Expression correctness uses safe AST parsing (`+ - * /`, unary signs, numeric constants, parentheses, `abs` only; no `eval`) and semantic checks after mapping predicted variables to target/non-target categories; sum/average/ratio are checked on positive symbol-free test points, while difference checks actual frozen target/non-target orientation so non-negative `a-b`/`b-a` or either `abs(...)` form can be correct.
- Executed answer uses only model-generated evidence values and expression; no gold completion/fallback. Unexecutable outputs are retained in all full denominators.
- Exact metric paths and numerators/denominators are in `supplement_summary.csv` (all models) and `supplement_by_operation.csv`; full per-output and per-pair diagnostics are in `supplement_per_output.csv` and `supplement_per_pair.csv`.
