# D6.3 Policy v2 Boundary Fix and Policy Effect Report

Policy version: `v5_d63_execution_policy_v2`  
New policy SHA256: `be1fdf9744250890087081a4b7b8af3b72cc1583db53d4143297fa1d451dc3f3`  
Previous v1 policy: `v5_d63_execution_policy_v1` at `1fd535b`, SHA256 `5132b04ca208263fe90a34b6c16b363b15782fad015df990a07ed024b4d0f705`  
Scope: existing frozen 320 D6.2 predictions only; no training, no re-inference, no final test data.

## Boundary fixes

- All evidence numeric values must satisfy `math.isfinite()` before execution; `nan`, `inf`, `-inf` operands reject the whole execution even if a downstream operation could yield a finite-looking value.
- Expression must reference at least one valid evidence variable. Pure constant expressions such as `42` are rejected and follow the existing fallback path.
- Valid expressions using constants with evidence variables remain supported: `(a+b)/2`, `a*100`, `a + 1`, `abs(a-b)*2`.
- Valid single-variable expressions remain supported: `a`, `a*2`.
- On validation/parse/evaluation failure: use existing direct `<answer>` fallback; if absent return `no_answer`.

## Unit tests

Command: `python -m unittest v5/tests/test_d63_execution_policy.py v5/tests/test_d63_execution_policy_v2.py -v` — **22/22 passed**; log: `v5/reports/d6/d63/policy_v2_unit_tests.txt`.

## Sample ID and before/after verification

- All 4 models × 80 predictions = 320 IDs complete and unique; exact expected ID match: `True`.
- Old v1 records: 320; new v2 records: 320; ID sets identical: `True`; old/new unique: `True` / `True`.
- Changed decisions v1→v2: 0; changed final answers: 0.
- Existing v1 files preserved (`git show 1fd535b` hashes): see `policy_v2_manifest.json`.

## Policy effect report (full denominators)

Definitions: `Direct` = frozen direct answer; `Execution Only` = execute expression only, unexecutable counts as wrong; `Execution + Fallback` = v2 policy. All unexecutable/fallback samples stay in denominators (per-model output denominator 80, original/counterfactual 40 each, paired 40; all-models output 320, paired 160). `Corrected` = direct wrong → protocol correct; `Degraded` = direct correct → protocol wrong. Direct coverage/fallback/corrected/degraded are reference 0/N (N/A).

### 5% relaxed scoring

| model | protocol | Single Orig | Single CF | Single All | Paired | Coverage | Fallback | Corrected | Degraded |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E7-150 | direct | 97.50% (39/40) | 97.50% (39/40) | 97.50% (78/80) | 97.50% (39/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| E7-150 | execution_only | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | 100.00% (80/80) | 0.00% (0/80) | 2.50% (2/80) | 0.00% (0/80) |
| E7-150 | execution_with_fallback | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | 100.00% (80/80) | 0.00% (0/80) | 2.50% (2/80) | 0.00% (0/80) |
| Mix | direct | 95.00% (38/40) | 100.00% (40/40) | 97.50% (78/80) | 95.00% (38/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| Mix | execution_only | 92.50% (37/40) | 95.00% (38/40) | 93.75% (75/80) | 92.50% (37/40) | 95.00% (76/80) | 5.00% (4/80) | 1.25% (1/80) | 5.00% (4/80) |
| Mix | execution_with_fallback | 97.50% (39/40) | 100.00% (40/40) | 98.75% (79/80) | 97.50% (39/40) | 95.00% (76/80) | 5.00% (4/80) | 1.25% (1/80) | 0.00% (0/80) |
| E8 | direct | 97.50% (39/40) | 97.50% (39/40) | 97.50% (78/80) | 97.50% (39/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| E8 | execution_only | 87.50% (35/40) | 90.00% (36/40) | 88.75% (71/80) | 87.50% (35/40) | 91.25% (73/80) | 8.75% (7/80) | 0.00% (0/80) | 8.75% (7/80) |
| E8 | execution_with_fallback | 97.50% (39/40) | 97.50% (39/40) | 97.50% (78/80) | 97.50% (39/40) | 91.25% (73/80) | 8.75% (7/80) | 0.00% (0/80) | 0.00% (0/80) |
| E9-432 | direct | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| E9-432 | execution_only | 97.50% (39/40) | 97.50% (39/40) | 97.50% (78/80) | 97.50% (39/40) | 97.50% (78/80) | 2.50% (2/80) | 0.00% (0/80) | 2.50% (2/80) |
| E9-432 | execution_with_fallback | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | 97.50% (78/80) | 2.50% (2/80) | 0.00% (0/80) | 0.00% (0/80) |
| ALL (4 models) | direct | 97.50% (156/160) | 98.75% (158/160) | 98.12% (314/320) | 97.50% (156/160) | N/A (0/320) | N/A (0/320) | 0.00% (0/320) | 0.00% (0/320) |
| ALL (4 models) | execution_only | 94.38% (151/160) | 95.62% (153/160) | 95.00% (304/320) | 94.38% (151/160) | 95.94% (307/320) | 4.06% (13/320) | 0.94% (3/320) | 4.06% (13/320) |
| ALL (4 models) | execution_with_fallback | 98.75% (158/160) | 99.38% (159/160) | 99.06% (317/320) | 98.75% (158/160) | 95.94% (307/320) | 4.06% (13/320) | 0.94% (3/320) | 0.00% (0/320) |

### High-precision scoring (abs error <= 0.005000001)

| model | protocol | Single Orig | Single CF | Single All | Paired | Coverage | Fallback | Corrected | Degraded |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E7-150 | direct | 85.00% (34/40) | 87.50% (35/40) | 86.25% (69/80) | 80.00% (32/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| E7-150 | execution_only | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | 100.00% (80/80) | 0.00% (0/80) | 13.75% (11/80) | 0.00% (0/80) |
| E7-150 | execution_with_fallback | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | 100.00% (80/80) | 0.00% (0/80) | 13.75% (11/80) | 0.00% (0/80) |
| Mix | direct | 82.50% (33/40) | 87.50% (35/40) | 85.00% (68/80) | 77.50% (31/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| Mix | execution_only | 92.50% (37/40) | 95.00% (38/40) | 93.75% (75/80) | 92.50% (37/40) | 95.00% (76/80) | 5.00% (4/80) | 13.75% (11/80) | 5.00% (4/80) |
| Mix | execution_with_fallback | 97.50% (39/40) | 100.00% (40/40) | 98.75% (79/80) | 97.50% (39/40) | 95.00% (76/80) | 5.00% (4/80) | 13.75% (11/80) | 0.00% (0/80) |
| E8 | direct | 80.00% (32/40) | 85.00% (34/40) | 82.50% (66/80) | 72.50% (29/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| E8 | execution_only | 87.50% (35/40) | 90.00% (36/40) | 88.75% (71/80) | 87.50% (35/40) | 91.25% (73/80) | 8.75% (7/80) | 13.75% (11/80) | 7.50% (6/80) |
| E8 | execution_with_fallback | 95.00% (38/40) | 97.50% (39/40) | 96.25% (77/80) | 95.00% (38/40) | 91.25% (73/80) | 8.75% (7/80) | 13.75% (11/80) | 0.00% (0/80) |
| E9-432 | direct | 87.50% (35/40) | 92.50% (37/40) | 90.00% (72/80) | 82.50% (33/40) | N/A (0/80) | N/A (0/80) | 0.00% (0/80) | 0.00% (0/80) |
| E9-432 | execution_only | 97.50% (39/40) | 97.50% (39/40) | 97.50% (78/80) | 97.50% (39/40) | 97.50% (78/80) | 2.50% (2/80) | 10.00% (8/80) | 2.50% (2/80) |
| E9-432 | execution_with_fallback | 100.00% (40/40) | 100.00% (40/40) | 100.00% (80/80) | 100.00% (40/40) | 97.50% (78/80) | 2.50% (2/80) | 10.00% (8/80) | 0.00% (0/80) |
| ALL (4 models) | direct | 83.75% (134/160) | 88.12% (141/160) | 85.94% (275/320) | 78.12% (125/160) | N/A (0/320) | N/A (0/320) | 0.00% (0/320) | 0.00% (0/320) |
| ALL (4 models) | execution_only | 94.38% (151/160) | 95.62% (153/160) | 95.00% (304/320) | 94.38% (151/160) | 95.94% (307/320) | 4.06% (13/320) | 12.81% (41/320) | 3.75% (12/320) |
| ALL (4 models) | execution_with_fallback | 98.12% (157/160) | 99.38% (159/160) | 98.75% (316/320) | 98.12% (157/160) | 95.94% (307/320) | 4.06% (13/320) | 12.81% (41/320) | 0.00% (0/320) |

## Output files

- `v5/reports/d6/d63/policy_v2_metrics.json`
- `v5/reports/d6/d63/policy_v2_per_output.csv`
- `v5/reports/d6/d63/policy_v2_per_pair.csv`
- `v5/reports/d6/d63/policy_v2_manifest.json`
- `v5/reports/d6/d63/policy_v2_report.md`
- `v5/reports/d6/d63/policy_v2_unit_tests.txt`
- Existing v1 report files remain unchanged: `policy_report.md`, `policy_audit.json`, `policy_per_output.csv`, `unit_tests.txt`.
