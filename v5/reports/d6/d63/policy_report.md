# D6.3 Deterministic Execution and Failure-Fallback Policy

Policy module: `v5/d6/execution_policy.py` (`v5_d63_execution_policy_v1`). It consumes only model raw output; no gold, table, or external inference context is accepted.

## Frozen policy

1. Parse model-generated `<evidence>` with `chart_eval.parse_evidence` (non-empty, complete, valid variables).
2. Parse model-generated `<expression>` with a safe AST whitelist: `+`, `-`, `*`, `/`, parentheses, unary signs, finite numeric constants, and `abs` only; max 512 chars / 128 AST nodes; no Python eval or arbitrary calls.
3. Evaluate using only model-generated evidence numeric values; reject undefined variables, division by zero, non-finite results.
4. If execution succeeds, answer = deterministic executed numeric result (`mode=structured_execution`).
5. If execution fails, fallback = model direct `<answer>` text verbatim (`mode=direct_fallback`); if no direct answer exists, return empty answer (`mode=no_answer`). No gold fallback or retry.

## Unit tests

`v5/tests/test_d63_execution_policy.py`: 12 tests pass (whitelist arithmetic, unsafe syntax rejection, malformed evidence, unknown vars, division by zero, non-finite, fallback modes, precision formatting, no-gold API).

## Integration validation on existing frozen 320 D6.2 outputs (no re-inference)

| model | outputs | structured_execution | direct_fallback | no_answer | fallback reasons |
|---|---:|---:|---:|---:|---|
| E7-150 | 80 | 80 | 0 | 0 | {} |
| Mix | 80 | 76 | 4 | 0 | {"evidence_parse_failed:ValueError:bad pipe evidence: 'a=0-2 yrs|0-2 yrs|2012|101|'": 1, "evidence_parse_failed:ValueError:bad pipe evidence: 'a=0-2 yrs|0-2 yrs|2013|127.65|'": 1, "evidence_parse_failed:ValueError:could not convert string to float: 'Feb 12'": 1, "evidence_parse_failed:ValueError:could not convert string to float: 'Series'": 1} |
| E8 | 80 | 73 | 7 | 0 | {"evidence_parse_failed:ValueError:could not convert string to float: 'Series'": 5, "evidence_parse_failed:ValueError:bad pipe evidence: 'a=2019|Revenue in million U.S. dollars|2540.13'": 1, "evidence_parse_failed:ValueError:bad pipe evidence: 'a=2019|Revenue in million U.S. dollars|3175.16'": 1} |
| E9-432 | 80 | 78 | 2 | 0 | {"evidence_parse_failed:ValueError:bad pipe evidence: 'a=Jul 12|Asia|Series|10|'": 1, "evidence_parse_failed:ValueError:bad pipe evidence: 'a=Jul 12|Asia|Series|13.5|'": 1} |

All 320 policy execution-vs-fallback decisions match frozen D6.2 supplemental executable flags: `True`.

Outputs: `v5/reports/d6/d63/policy_audit.json`, `v5/reports/d6/d63/policy_per_output.csv`, `v5/reports/d6/d63/policy_report.md`, `v5/reports/d6/d63/unit_tests.txt`.
