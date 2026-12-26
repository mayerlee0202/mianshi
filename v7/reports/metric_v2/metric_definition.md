# Metric v2: raw process coverage, variable alignment, and semantic expression evaluation

This document defines the **new** metric layer in `v7/scripts/metric_v2.py`. It supplements—but does **not** overwrite or replace—historical metrics in `v6` (`strict_format_rate`, `process_fidelity`, `plan_aware_process_fidelity`, `evidence_f1`, `expression_exact_correct`, etc.). All v2 outputs are re-scores of frozen `raw_output`; no model was loaded or re-run.

## 1. Raw tag generation vs parseable process

Raw generation indicators inspect **tag presence only** (opening and closing tag pair present; content is not required to parse). Empty `<expression></expression>` is allowed. Duplicate tags and tag-order anomalies are recorded separately and do not silently change raw coverage or strict format.

| Metric | Definition |
|---|---|
| `raw_evidence_coverage` | complete `<evidence>...</evidence>` pair present |
| `raw_expression_coverage` | complete `<expression>...</expression>` pair present (empty allowed) |
| `raw_answer_coverage` | complete `<answer>...</answer>` pair present |
| `raw_process_coverage` | complete `<evidence>`, `<expression>`, `<answer>` pairs all present |
| `raw_plan_process_coverage` | complete `<plan>`, `<evidence>`, `<expression>`, `<answer>` pairs all present |
| `parseable_process_coverage` | existing Evidence parse valid **and** Expression valid **and** non-empty Answer tag present (historical E+X+A) |
| `strict_format_rate` | existing frozen `strict_format_check(protocol='p2')` (optional Plan for Direct and P2; required for P3/D3/D4 retained in historical calls) |
| `process_parse_failure_given_generated` | numerator: `raw_process_coverage` true and `parseable_process_coverage` false; denominator: `raw_process_coverage` true. This is not a multiple of n; report numerator/denominator/rate. |

Additional diagnostic fields per item: `raw_tag_duplicate`, `raw_duplicate_tags`, `raw_tag_order_anomaly`, `raw_tag_order_observed`, `raw_tag_counts`.

## 2. Evidence variable alignment

Gold Evidence is a list of `{id, category, series, value, unit}`; predicted Evidence is the frozen `parse_evidence` result with variables (`a`, `b`, ...), `category`, `series`, numeric `value`, normalized `unit`.

For every calculate item we construct a one-to-one mapping from predicted variables to gold evidence IDs. Two evidence items are matchable only when **all** of the following agree after frozen normalization (`norm_text` for category/series, `norm_unit` for unit):

1. normalized `category` equal;
2. normalized `series` equal;
3. normalized `unit` equal;
4. numeric `value` equal within `1e-9 * max(1, |gold_value|)` (finite values only).

Matching by value alone is never allowed. Candidate mapping behavior:

- every predicted variable must have exactly one gold candidate and every gold ID must be used once → `aligned`, with `variable_mapping = {pred_var: gold_id}`;
- any variable with >1 candidate, or two variables targeting the same gold ID → `ambiguous` (no favorable mapping is forced);
- missing/malformed evidence, cardinality mismatch, non-finite value, or unmatched entity/unit/value → `alignment_failed`;
- no gold evidence → `not_applicable` (NA, not zero).

The variable substitution uses safe AST parsing/renaming only (`ast.parse` restricted to `Expression`, `BinOp(+,-,*,/ )`, `UnaryOp(+, -)`, numeric `Constant`, `Name`, `abs()`; no `eval`, no arbitrary code). For lookup items an empty expression is the target; a single-variable expression is recorded as `valid_single_variable` and is **not** silently accepted as lookup.

## 3. Expression correctness fields

- `original_expression_exact_correct`: historical normalized string equality, unchanged (`norm_expr(pred) == norm_expr(gold)` with valid tag).
- `aligned_expression_exact_correct`: after safe variable renaming using the unique alignment mapping, normalized string equality with gold expression; captures variable-permutation-only matches (e.g. `b/a` mapped to `a/b`) without algebraic reordering.
- `expression_semantic_correct`: calculate: aligned, valid arithmetic expression, and canonical algebraic form (after variable mapping) equals the gold canonical form. Lookup: true only for valid empty expression (`valid_empty`), false for single-variable/invalid/missing. Alignment must be `aligned`; ambiguous/failed alignment yields false (reason recorded).
- `expression_instance_correct`: calculate only: execute the predicted expression on its parsed predicted Evidence values via the safe AST evaluator, execute the gold expression on gold evidence values, and compare the two finite results within display tolerance (`display_tolerance(gold_answer)`; fallback `1e-8 * max(1, |gold_value|)`). Division by zero, non-finite results, invalid/missing expression or parsed evidence yield false with `expression_instance_error`. Lookup is NA (`None`).
- Additional fields: `expression_instance_value`, `gold_expression_instance_value`, `expression_instance_error`, `variable_alignment_status`, `variable_alignment_reason`, `variable_alignment_details`, `variable_mapping`, `semantic_recovery_reason`, `abs_difference_variant`, `direction_sensitive`, `semantic_process_fidelity`, `semantic_plan_aware_fidelity`.

### Safe canonical algebra rules

Canonicalization is limited to reliable rules for the existing task algebra, not a general CAS. Constants are normalized as exact decimal fractions; addition/subtraction and multiplication are flattened and represented as a polynomial over atoms, so commutativity and associativity of `+` and `*` hold (`a+b == b+a`, `a*b == b*a`, `(a+b)/2 == (b+a)/2`, `a/2 == 0.5*a`). Division by a constant is scaled; division by a non-constant is preserved as an ordered atom, so `a/b != b/a`. Subtraction remains ordered: `a-b != b-a`. `abs(x)` is an explicit atom: `abs(a-b) != a-b` even if the current numbers make their values equal. Non-finite constants, disallowed operators/functions/variables, and constant division by zero are rejected as invalid (never `eval`ed).

### Lookup-specific handling

For lookup, gold expression is empty. `lookup_empty_expression_accuracy` counts valid empty Expression outputs over lookup items; `lookup_single_variable_count` and `lookup_nonempty_arithmetic_count` are reported separately. An illegal or non-empty expression is never converted to lookup.

### Fidelity extensions

- Historical `original_process_fidelity` and `plan_aware_process_fidelity` are preserved exactly from `e10_stage3_metrics.score_raw_item`.
- `semantic_process_fidelity`: gold-process lookup/calculate items only; lookup = answer correct + Evidence exact (F1=1) + valid empty Expression + strict format; calculate = answer correct + Evidence exact + `expression_semantic_correct` + strict format.
- `semantic_plan_aware_fidelity`: `semantic_process_fidelity` AND valid explicit Plan label matching task. E10-A has no Plan training target; its Plan-aware values remain 0/NA, and E+X+A is its core coverage.

## 4. Current-instance numeric agreement vs mathematical semantics

The report separates three concepts:

1. **Expression structural / string exactness** (`original_expression_exact_correct`, `aligned_expression_exact_correct`): variable naming/order and surface normalization.
2. **Mathematical semantics** (`expression_semantic_correct`): canonical equality after valid entity alignment, independent of the current data values.
3. **Current-instance numeric agreement** (`expression_instance_correct`): both expressions evaluate to the same number on this chart's current values. For example, for gold `a-b` with `a>b`, prediction `abs(a-b)` can be `expression_instance_correct=True` while `expression_semantic_correct=False`. `abs_difference_variant` and `direction_sensitive` are recorded to make this distinction explicit.

`difference_direction_audit.csv` separately audits current training, H-full, and Stage 3 difference construction: `a>b`, `a<b`, `a=b` counts, gold `a-b` vs `abs(a-b)` counts, natural-language directional wording, and existing model predictions' `abs(a-b)` generation rate. No difference labels or samples were modified.

## 5. NA and denominator rules

- Natural task rows without Gold Evidence/Gold Expression (`dev300`) have `evidence_f1`, expression exact/semantic/instance, `original_process_fidelity`, `semantic_process_fidelity`, and Plan-aware fidelity = **NA (blank/None)**, never zero.
- `process_fidelity` denominators use gold-process rows (150 on Stage 3). Lookup and calculate expression metrics use separate denominators; expression fields for lookup are reported separately as empty-expression accuracy.
- Paired bootstrap CIs use 10,000 paired resamples clustered by `parent_chart_id` (seed 42); exact two-sided McNemar tests are used for binary metrics. All Python outputs are in `v7/reports/metric_v2/`; per-item Stage-3 scores with every v2 field and full `raw_output` are in `stage3_items_v2.jsonl` (600 rows).
