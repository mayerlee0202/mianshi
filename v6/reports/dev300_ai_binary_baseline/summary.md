# dev300 AI review slices and E9 exploratory baseline

Source: `v6/reports/ai_review/dev300_ai.csv` (AI reviewer provenance retained). **Original rule labels unchanged; human fields remain blank/unconfirmed.**

## Slice counts

| slice | n | notes |
|---|---:|---|
| AI binary exploratory slice | 198 | lookup 157, calculate 41; ai_binary_candidate only |
| priority=check pending | 37 | all exclude; remains pending/unconfirmed |
| non-binary other | 102 | independent AI task-type stats |

AI task-type counts: all `{"counting": 21, "lookup": 161, "comparison": 9, "arithmetic": 44, "extremum": 49, "other_or_uncertain": 16}`; binary slice `{"lookup": 157, "arithmetic": 41}`; priority pending `{"comparison": 5, "other_or_uncertain": 14, "extremum": 11, "arithmetic": 3, "lookup": 4}`; other `{"counting": 21, "comparison": 9, "extremum": 49, "other_or_uncertain": 16, "arithmetic": 3, "lookup": 4}`.

## E9-432 existing-prediction baseline on the 157/41 AI binary slice

| protocol | structured_answer_accuracy | strict_format_validity | evidence_f1 | plan_accuracy_full | plan_accuracy_given_valid | expression_decision_accuracy | lookup_unnecessary_computation_rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 159/198 (0.803) | — | — | — | — | — | — |
| P2 | 37/198 (0.187) | 185/198 (0.934) | — | 0/198 (0.000) | — | 38/198 (0.192) | 144/157 (0.917) |

P2 task slices: `{"calculate": {"n": 41, "structured_answer_accuracy": "22/41 (0.537)"}, "lookup": {"n": 157, "structured_answer_accuracy": "15/157 (0.096)"}}`.

Manifests: `v6/manifests/dev300_ai_binary_slice.jsonl`, `dev300_ai_priority_check_pending.jsonl`, `dev300_ai_nonbinary_other.jsonl`, `dev300_ai_all_300.jsonl`.
