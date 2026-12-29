# Final evaluation deduplication audit

- Main eval gold: 1050 records, 900 unique `(image, question)` pairs, 450 unique parent charts.
- Duplicate content: 150 extra records in 150 duplicate groups (H-full/H-lookup overlap with Stage3 Original); deduplicated unique set = 900 items; process-750 deduplicated = 600 items.
- Keyword controls: 450 records, 450 unique IDs/questions, 75 parent charts; zero exact `(image, question)` overlap with eval1050, but 75 parent charts overlap H-lookup.
- Held-out instruction sentinels: 300 distinct items per instruction, 150 parent charts; 4 instructions x 2 models = 2,400 outputs are repeated measures, not 2,400 independent samples.

## Rules frozen for final archival reporting

- Raw per-dataset metrics remain unchanged; deduplicated item-level summaries are labeled separately.
- Inference intervals must cluster by parent_chart_id; repeated instruction/S1/S2 outputs never counted as independent samples.
- All listed evaluation sets are seen diagnostic/development sets; no fresh blind test set was available. ChartQA Clean/Official and ChartQAPro Holdout were previously viewed in earlier project stages and remain marked as such.

Artifact: `eval_dedup_audit.json`.
