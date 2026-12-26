# E10 Stage-3 Phase A metric audit report

Scope: reparse existing Stage-1/Stage-2 raw predictions only; no inference/training. Historical `process_fidelity`, Stage-1/2 reports and original predictions were preserved. Corrected outputs are new under `v6/reports/e10_stage3/metric_audit/`.

## Corrected metrics

- **Original `process_fidelity` preserved**: for gold-process rows in H-full/H-lookup: lookup = answer correct AND Evidence exact AND valid empty Expression AND strict format; calculate = answer correct AND Evidence exact AND Expression exact AND strict format. Dev300 has no process gold => NA (blank/None, never 0).
- **`plan_aware_process_fidelity` / `explicit_plan_full_joint_correct`**: original process conditions AND valid explicit Plan label equals true task (`lookup`/`calculate`); missing/invalid/wrong Plan is false. For no-Plan-required protocols (D1_reparse, D2_training_prompt, P2) original process fidelity is retained separately and the explicit-Plan full-joint metric is also reported; expr/plan missing never counted as joint correct. Both columns are present in `corrected_metrics.csv`/`process_fidelity_audit.csv`.
- **`plan_action_conflict`**: lookup Plan + valid arithmetic Expression = conflict; calculate Plan + valid empty Expression = conflict; lookup+empty and calculate+arithmetic = consistent. Single-variable, valid-other, invalid/missing Expression and invalid/missing Plan are separately counted. Reports conflict/all samples, conflict/plan-action-judgeable rows, and judgeable coverage; category counts sum to n.
- **Coverage**: Plan coverage, Evidence coverage, Expression coverage, Evidence+Expression+Answer coverage, and Plan+Evidence+Expression+Answer coverage. E10-A has no Plan target but its Evidence/Expression/Answer coverage is reported nonzero (e.g., H-full P2 `evidence_expression_answer_coverage=96.33%`, `plan_evidence_expression_answer_coverage=0%`), avoiding a false all-zero process judgment.

## Stage-1/Stage-2 reparse reproduction (E10-B H-full)

| prompt | original process_fidelity | plan-aware process_fidelity | original process correct but Plan wrong |
|---|---:|---:|---:|
| D3 concise | **8/300** (2.67%) | **0/300** (0.00%) | 8 |
| D4 swapped | **52/300** (17.33%) | **2/300** (0.67%) | **50** |

These match the requested expected values exactly; no numbers were adjusted. Independent verification recomputed them from raw outputs in `verification.json`: all_pass=True, 168 checks pass, plus 51 unit tests pass.

## Raw prediction recovery (Stage-2 D3/D4)

- Recovered `raw_output` from server inference files `v6/runs/e10_stage2_eval/{e9,e10a,e10b}_{D3,D4}/predictions.jsonl` (not from enriched Stage-2 files, which lacked raw_output).
- New directory (old files untouched): `v6/reports/e10_stage3/metric_audit/raw_predictions/{model}/{dataset}_{D3,D4}.jsonl`; 18 files, 4,500 rows total (750 predictions per model/prompt; 150/300/300 per dataset).
- Every row carries id, model, dataset, prompt, question, gold, raw_output, parsed_answer, plan_label, evidence, expression, answer_correct, process_fidelity, plan_aware_process_fidelity, plan_action_conflict (plus states/category and source hashes). Alignment by ID verified: no missing/extra/duplicate IDs; raw_output byte-matches server raw files.
- Index: `raw_recovery_index.csv`.

## Prompt-comparison direction correction

- Historical `v6/reports/e10_stage2_diagnostics/prompt_comparison.csv` used D4 as `old_prompt` and D3 as `new_prompt` for `D4_vs_D3`, so its positive diff was D3−D4; the historical file is preserved untouched.
- Corrected file `prompt_comparison_corrected.csv` explicitly defines `old_prompt`, `new_prompt`, `value_old`, `value_new`, `diff_new_minus_old`; every non-null row satisfies diff = new − old; for `D4_vs_D3`, old_prompt is `D3` and new_prompt is `D4` (diff = D4−D3). Example E10-B H-full answer: D3=0.7667, D4=0.7600, diff=-0.0067; D4−D3 process fidelity=+0.1467; D4−D3 plan-aware=+0.0067.

## Key plan/action findings from corrected audit

- E10-B H-full P3: valid Plan is lookup for all 300, expressions are missing/invalid for 252, single/other 1; judgeable coverage 15.67%, conflict rate among judgeable 17.02% (all judged conflict is lookup Plan + arithmetic expression).
- E10-B H-full D3: 289 lookup + 11 invalid Plan (0 calculate); 45 valid-arithmetic and 11 missing expressions; conflict/all=12.00%, judgeable coverage=89.33%, conflict/judgeable=13.43%; plan-aware fidelity 0/300 vs original 8/300 (8 original-process-correct rows had wrong invalid lookup Plan).
- E10-B H-full D4: 240 lookup + 5 calculate + 55 invalid Plan; expression arithmetic 168, empty 78, invalid 51, missing 3; conflict/all=39.67%, judgeable coverage=67.33%, conflict/judgeable=58.91%; original process fidelity 52/300 vs plan-aware 2/300, with 50 original-process-correct rows having a wrong Plan.
- Coverage highlights E10-B H-full: P2 plan coverage 0%, evidence_expression_answer 98.33%; D3 plan coverage 96.33%, evidence_expression_answer 69.33%, all-four 67.33%; D4 plan coverage 81.67%, all-four 61.00%; D1/D2 (=Direct) plan coverage 99.67% with complete process 99.67% but process fidelity 43.67%.

## Artifacts

- `corrected_metrics.csv`, `plan_action_conflicts.csv`, `process_fidelity_audit.csv`, `prompt_comparison_corrected.csv`, `raw_recovery_index.csv`, `raw_predictions/`, `verification.json`, `unit_tests.txt`. 
- Metrics definitions and denominators are encoded in each CSV (`n`, `gold_process_n`, numerator/denominator/rate via `process_fidelity_audit.csv`); dev300 process rows are blank NA.

## Unresolved / caveats

- Automatic parsing can still mis-handle malformed model outputs; missing/invalid tags are conservatively counted as non-correct for fidelity/joint metrics and separately as invalid/missing categories.
- Stage-2 old historical enriched files remain lacking `raw_output` by design; new recovered files are the authoritative raw source. Prompt comparison historical direction bug is documented; corrected file is authoritative.
