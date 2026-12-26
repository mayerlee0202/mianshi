# E11 pilot 100 report

Generated: 2026-12-27T03:56:10

Status: pilot only (100 rewrites; 50 lookup + 50 calculate); full 974 rewrites not yet generated.

## Validation

- Checks all pass: `True`; {"n_100": true, "lookup_50": true, "calculate_50": true, "all_ops_present": true, "unique_sample_ids": true, "unique_questions": true, "no_auto_flags": true, "target_exact_preserved": true, "all_evidence_entities_preserved": true, "number_multiset_preserved": true, "unit_cues_preserved": true, "ratio_operand_order_preserved": true, "source_e10a_hash_matches_config": true, "target_byte_identical": true}
- Task counts: {'calculate': 50, 'lookup': 50}; operations: {'difference': 16, 'sum': 12, 'lookup': 50, 'average': 13, 'ratio': 9}; charts: {'bar': 89, 'line': 9, 'pie': 2}.
- 100 unique questions; template ids used: 62; top template share: 0.06.
- Lexical: mean words 14.96→16.1; token Jaccard 0.5771; char edit sim 0.5871.
- Auto/informational risk rows: 4 (screen only; not automatic approval).
- Fixed selection: `v7/data/e11/rewrite_selection.jsonl` / `rewrite_selection_config.json` (seed 42); no model predictions used.

## Artifacts

- `pilot_100.jsonl`, `pilot_100_review.csv`, `pilot_100_review_offline.html`, `validation_report.json`, `distribution_comparison.csv`, `lexical_diversity.csv`, `risk_cases.csv`.

## Review boundary

Review is **AI-assisted**, not human gold. No Codex credentials were available in this environment; review was performed by the assistant as an independent semantic-audit pass over the pilot, with the materials ready for human/Codex follow-up. Do not treat auto-pass as human approval.
