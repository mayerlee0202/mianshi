# E10 full 974 lookup audit

Generated: 2026-12-24T22:03:29

Method: every current lookup was checked against its source table cell, OCR label visibility, scale/percent suffix consistency, table zero/nan cells, and context labels. OCR is a development artifact, not human review. **No row is declared a human pass.**

## Summary

- Total: **974**
- Auto status: `{'needs_manual_review': 288, 'auto_consistent_unconfirmed': 686}`
- Deterministic flags: **0**
- Auto-consistent unconfirmed (not human pass): **686**
- Needs manual review separately recorded: **288**

Uncertain reason counts: `{"context_labels_not_confirmed_in_ocr": 92, "numeric_value_multiple_ocr_occurrences": 124, "ocr_numeric_merged_or_partial": 62, "ocr_numeric_context_merged_with_text": 14, "visible_rounded_only_not_exact": 3, "parent_table_contains_zero_or_nan_cells": 41, "no_visible_exact_value_in_ocr": 3, "table_target_zero_requires_manual_review": 2}`

Resolution notes for known issues: the original four rejected parents and the extra deterministic full-audit issues (506k scale, 13 million scale, table-zero conflicts) were cleaned in `e10_final_cleaning_report.md`; remaining 288 uncertain rows are retained in CSV with `human_verified=false` and are not auto-passed.

Full row CSV: `v6/reports/e10_lookup_full_audit.csv`; machine summary: `v6/reports/e10_lookup_full_audit_summary.json`; OCR cache: `v6/reports/e10_lookup_ocr_cache.json`.
