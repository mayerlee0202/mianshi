# dev_300 task-type annotation summary

n=300; human_confirmed=0/300; status=`rule_prelabel_unconfirmed`.

| task_type prelabel | count |
|---|---:|
| other_or_uncertain | 93 |
| lookup | 66 |
| arithmetic | 66 |
| extremum | 39 |
| comparison | 21 |
| counting | 15 |

By source:
`{"augmented": {"other_or_uncertain": 74, "arithmetic": 26, "lookup": 40, "extremum": 9, "comparison": 1}, "human": {"counting": 15, "lookup": 26, "arithmetic": 40, "comparison": 20, "other_or_uncertain": 19, "extremum": 30}}`

Rules are heuristic and explicitly unconfirmed; questions without arithmetic-like cues are **not** automatically lookup (unmatched -> other_or_uncertain).

Offline review HTML: `v6/reports/dev300_task_types_review.html`; CSV: `v6/reports/dev300_task_types.csv`.

E9 dev_300 baseline: {"dev_300_predictions_available": false, "dev_300_missing_reason": "No E9 dev_300 prediction manifest found under v5/predictions (only val_selection / nat37 / H-full E9 prediction files exist). No inference was run.", "checked_existing_prediction_dirs": 101, "matching_dirs": [], "checked_existing": [{"dir": "e9eval_native_val_e9432", "n": 300, "dev300_id_overlap": 0}, {"dir": "e9eval_native_val_e9216", "n": 300, "dev300_id_overlap": 0}], "val_selection_native_reference": {"n": 300, "content_answer_accuracy": 0.7533333333333333, "correct": 226, "by_source": {"human": 0.6466666666666666, "augmented": 0.86}, "note": "not dev_300; reference only"}}
