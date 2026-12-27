# E12 — paired instruction supervision / output-mode decoupling

**Status:** `CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED`  
**Scope completed:** E12 paired data (byte-unchanged from v1 commit `8ac15ec`), corrected v2 equal-budget unpaired control with per-base 4 Direct / 4 Structured supervision, four-style question variants, held-out instruction catalog, evaluation target protocol, data audit, refrozen experiment configs, and **5-step smoke training per arm**.  
**Not started:** formal E12 training, E12 inference, E12 evaluation, formal model/adapter, or weight upload.

**Interpretation boundary:** This design tests instruction-conditioned output behavior (whether Direct yields answer-only and Structured yields Evidence+Expression+Answer, and whether that behavior depends on surface wording). It does **not** claim that generated process text equals internal reasoning, nor that the model does or does not reason internally. Do not write any report/claim that process generation proves internal reasoning absence/presence; report only observable mode compliance and supervised-output behavior.

## 1. What question E12 addresses

E10-A/E11 showed that Direct-mode structured-tag emission collapses when surface keywords (`series`, `column`, etc.) change, and E11 naturalization alone did not close the Stage3 Paraphrase process gap. E12 makes the output mode an explicit instruction-controlled variable during training:

- **Direct instruction:** `Return only the final answer.` → target `Answer` only.
- **Structured instruction:** `Provide the supporting evidence, expression and answer.` → target `Evidence + Expression + Answer` (reusing the E10-A structured target unchanged; no Plan).

For every synthetic question variant (same image, same question, same gold evidence/expression/answer), E12_PAIRED includes one row under each instruction. This directly crosses instruction mode with four wording styles instead of relying on naturalization alone.

## 2. Frozen E12 data

Root: `v8/data/e12/`  
Freeze: `manifest_freeze.json` (schema v2), `checksums.sha256`; audit: `v8/reports/e12_data_audit/e12_data_audit.md` (57/57 checks pass), `validation_e12_data.json`. E12_PAIRED files remain byte-identical to v1 commit `8ac15ec`.

### 2.1 Base question selection

- Source: E10-A synthetic training rows (`v6/manifests/e10_a_index.jsonl`, `v6/data/e10_a.jsonl`).
- Selected **244 base questions** = **122 lookup + 122 calculate**, each from a **distinct parent chart** (244 unique parents/images), using deterministic seed42 MILP proportions.
- Parents whose evidence labels contain the standalone word `series` were excluded (2 parents); selected labels contain zero standalone `series` so keyword manipulation is uncontaminated.
- Selected distribution:
  - Operations: difference 37, average 31, sum 30, ratio 24; lookup 122.
  - Chart types: bar 220, line 20, pie 4.
  - Templates: `lk_train_a/b/c = 41/41/40`; `diff_s1/s2=19/18`, `sum_s1/s2=16/14`, `avg_s1/s2=18/13`, `ratio_s1/s2=10/14`.
  - Units: empty 91, `%` 53, million 55, billion 24, pp 12, dollars 5, thousand 4.
- All images exist; selected base parents have **zero overlap** with the frozen keyword intervention probes and zero overlap with E11 evaluation gold parents.
- **Tradeoff:** only 244 unique synthetic parents vs 974 in E10-A/E11. This is required to fully cross 244 × 4 styles × 2 modes at the exact E10-A/E11 optimizer-step budget. Generalization limitations from reduced unique-chart coverage must be reported.

### 2.2 Four wording styles (2 × 2 keyword × naturalization)

For each of the 244 base questions, generate four question texts (976 question variants total = 244 × 4):

| Style | Family | Keyword `series` | Rule |
|---|---|---|---|
| `synth_kw` | synthetic | present (exactly 1) | canonical synthetic template containing `the {S} series` / `series values` |
| `synth_nokw` | synthetic | absent (0) | exact deletion of the single ` series` from `synth_kw` (all other words identical) |
| `natural_kw` | naturalized | present (exactly 1) | deterministic naturalized template containing one `series` |
| `natural_nokw` | naturalized | absent (0) | exact deletion of the single ` series` from `natural_kw` (all other words identical) |

Invariants checked for all 244 bases:
- Within each family, keyword/no-keyword differs only by deleting ` series`; token sequence otherwise identical.
- No-keyword variants contain zero `series` and zero `column` tokens.
- All evidence category/series labels are preserved verbatim in all four styles; numeric-token multiset matches the original E10-A question; gold answer/evidence/expression are unchanged.
- Naturalized question differs from synthetic for every base; token Jaccard mean 0.6872 (range 0.2381–0.9545).
- Naturalized lookup/context-series templates come from the existing E11 deterministic pattern pools; category-context arithmetic uses a parallel naturalized pattern pool. Template choice is deterministic via `stable_hash(source_sample_id, 'e12-natural')`.

Examples: see `v8/reports/e12_data_audit/style_examples.json`.

### 2.3 Targets and prompts

- Canonical direct user content: `<image>\n{question}\n\nReturn only the final answer.`
- Canonical direct target: `<answer>{gold_answer}</answer>` exactly (no evidence/expression/plan/extra text; gold answer exact).
- Canonical structured user content: `<image>\n{question}\n\nProvide the supporting evidence, expression and answer.`
- Canonical structured target: byte-identical E10-A structured target `<evidence>...</evidence><expression>...</expression><answer>...</answer>` (no Plan; lookup expression empty exactly as E10-A).
- Natural auxiliary rows from E10-A are retained unchanged with legacy prompt `Answer the question using the chart.` and answer-only target; they are **not** part of the controlled new-instruction mode treatment; both arms contain the same natural rows at the same positions.

### 2.4 Exact dataset sizes and budget/control design

Both arms have the **exact E10-A/E11 row and optimizer budget**:

| Arm | Total rows | Synthetic rows | Natural aux | Synthetic direct | Synthetic structured | Direct cells | Structured cells | Both-mode cells | Optimizer steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E12_PAIRED` (`e12_train_3448.jsonl`) | 3,448 | 1,952 | 1,496 | 976 | 976 | 976 | 976 | 976 | 432 |
| `CONTROL_UNPAIRED` (`control_unpaired_train_3448.jsonl`) | 3,448 | 1,952 | 1,496 | 976 | 976 | 488 | 488 | 0 | 432 |
| Historical E10-A / E11 | 3,448 | 1,948 | 1,500 | n/a | n/a | n/a | n/a | n/a | 432 |

- Exact schedule for both arms: 2 epochs, per-device batch 2, gradient accumulation 8, effective batch 16 → 1,724 microbatches/epoch, 216 optimizer steps/epoch, **432 optimizer steps total**, tail 4 microbatches at steps 216/432 — identical to E10-A/E11.
- Composition: E12 synthetic = 244 bases × 4 styles × 2 modes = 1,952 rows. To make total exactly 3,448 at the same budget, 1,496 of E10-A's 1,500 natural auxiliary rows are retained unchanged; 4 natural rows were dropped deterministically and are listed in `arms_and_budget.json` (`naturally_dropped_auxiliary_rows`): `chartqa_train_augmented_02190`, `chartqa_train_augmented_09785`, `chartqa_train_human_00375`, `chartqa_train_human_05349`. No natural targets were modified.
- **E12_PAIRED pairing:** every one of the 976 base×style cells appears once with canonical Direct (`<answer>` only) and once with canonical Structured (`Evidence+Expression+Answer`) for the same image/question/gold.
- **CONTROL_UNPAIRED v2 (corrected) equal-budget control:** same 244 bases, 4 styles, 976 cells, 1,952 synthetic rows, same natural rows/positions and 432-step schedule. For **every base**, select one of the six unordered two-of-four style pairs as Direct-only (seed42 balanced MILP assignment): those two styles are replicated ×2 Direct, the complementary two styles replicated ×2 Structured. Therefore every base has exactly **4 Direct + 4 Structured + 4 keyword-present + 4 keyword-absent rows = 8 total**; 0 bases lack Direct or Structured supervision, and 0 cells appear under both modes. Six pair-scheme counts are 40/41 bases; each style has 244 Direct + 244 Structured rows, each task (lookup/calculate) has 488 Direct + 488 Structured rows, and each style has 61 Direct-only bases per task. Per-operation Direct/Structured totals are exact; odd operation groups (difference 37, average 31) have style-level row differences ≤1 due integer base counts. Assistant target multiset is byte-identical per base and globally (4 Direct + 4 Structured targets per base), and supervised assistant-target token totals are exactly equal (**72,512 tokens each** with the local Qwen3-VL-2B tokenizer). Full assignment and checks: `v8/data/e12/control_pair_assignment.json`, `v8/reports/e12_data_audit/`.
- Both arms share the **same deterministic position schedule** (`position_key` order) across synthetic pair slots and natural rows (seed42 hash; fixed order; no shuffle). At each synthetic position the base/style/cell/question/image/slot is aligned; only the assigned mode/target differs (paired: Direct/Structured across slots; unpaired: both slots same assigned mode).
- Historical E10-A and E11 checkpoint-432 are the equal-optimizer-step reference baselines; they had 1948 synthetic (974 unique synthetic parents) + 1500 natural =3448 rows. E12 intentionally trades unique synthetic parent diversity for full 4×2 mode-style crossing at the same exact row/step budget.
- C1 changes pairing/mode-within-cell only; it is not a claim that duplicated rows are independent new questions. Report it as the equal-budget unpaired-modes control.
- **No new training dataset is created for the historical baselines**; they remain at their frozen commits/checkpoints.

### 2.5 Frozen files

- `base_selection_244.jsonl` — selected base questions, slots, gold targets, source IDs.
- `question_styles_976.jsonl` — 4-style question variants with keyword/template/style metadata.
- `e12_train_3448.jsonl` / `e12_train_index_3448.jsonl` — E12_PAIRED training rows and row-level metadata.
- `control_unpaired_train_3448.jsonl` / `control_unpaired_index_3448.jsonl` — corrected equal-budget unpaired control (per-base 4 Direct / 4 Structured balance).
- `control_pair_assignment.json` — per-base six-pair assignment (two Direct-only styles, complementary two Structured-only styles) and constraints.
- `instructions.json` — canonical + 8 held-out unseen instruction paraphrases.
- `selection_manifest.json`, `arms_and_budget.json`, `manifest_freeze.json`, `checksums.sha256`.

## 3. Unseen instruction paraphrases

`instructions.json` freezes 4 direct and 4 structured held-out instruction paraphrases (unique; disjoint from canonical and legacy prompts; never present in any E12 training prompt):

- Direct held-out: `Answer with only the final answer.` / `Give the final answer and nothing else.` / `Output only the final answer.` / `Respond with just the final answer.`
- Structured held-out: `Show the supporting evidence and expression, then give the answer.` / `Provide the evidence, expression, and final answer.` / `Give supporting evidence and a calculation expression before the final answer.` / `State the evidence and expression along with the answer.`

Held-out evaluation is test-only (after authorization) and must report each instruction separately, plus worst-case deltas vs canonical on identical items. It is designed to detect memorization of the canonical instruction wording; it does not replace the canonical user targets.

## 4. Evaluation protocol and targets

Machine-readable protocol: `v8/reports/e12_design/evaluation_targets.json` (pre-registered design only; not evaluated).

**Evaluation sources (no final/holdout access):**
- Existing frozen E11 evaluation gold: `v7/reports/e11_eval/gold_eval_1050.jsonl` (`Stage3 Original 150`, `Stage3 Paraphrase 150`, `H-full 300`, `H-lookup 150`, `dev300 300`).
- Frozen controlled keyword probes: `v7/reports/e11_keyword_minimal/questions_150.jsonl` (75 lookup parents; synthetic A vs A_minus_series; natural D vs D_minus_series) and `v7/reports/e11_keyword_experiment/questions_300.jsonl` (75.4-style set; 2×2 diagnostic). These parent charts are disjoint from E12 training/selection.
- Inference protocol when authorized: reuse frozen `v7/scripts/run_inference.py` behavior — Qwen3-VL-2B-Instruct base + fresh LoRA adapter, greedy decoding, BF16/SDPA, max_new_tokens=512, same image sizing; canonical direct/structured prompts and held-out instruction prompts from `instructions.json`; no training during evaluation; no clean/final test access; no weight upload.

**Metric definitions:**
- `structured_process_coverage`: reuses `v7/scripts/metric_v2.py::parseable_process_coverage` (structurally valid structured process; lookup empty expression permitted per gold convention, calculate requires expression; also report raw/parseable/failure and semantic process fidelity).
- `direct_answer_only_compliance`: after stripping surrounding whitespace, output is exactly one nonempty `<answer>...</answer>` element, has no other tags (no evidence/expression/plan/other XML-ish tags), and no non-whitespace outside the answer element. Answer accuracy is evaluated separately from the parsed answer.
- `keyword_intervention_coverage_gap`: within each matched style pair, `|structured_process_coverage(keyword-present) − structured_process_coverage(keyword-absent)|` under canonical structured instruction; primary uses the minimal exact-deletion 150 set (both synthetic A vs A_minus_series and natural D vs D_minus_series must be ≤10pp); secondary diagnostic reports 2×2 style gaps (A−B, D−C). Scope is lookup-only because the frozen controlled probes are 75-parent lookup sets; state this limitation when reporting.
- `naturalized_evidence_f1`: `evidence_f1_all_samples` on Stage3 Paraphrase 150 under canonical structured instruction; threshold ≥0.65.
- `naturalized_answer_accuracy`: answer accuracy on Stage3 Paraphrase 150 under both canonical Direct and canonical Structured; each ≥0.92.
- `dev300_direct_answer_accuracy`: answer accuracy on dev300 300 under canonical Direct ≥0.76.

**Target table (must be evaluated and reported with per-suite denominators/CIs, not as claims before running):**

| Target | Dataset / instruction | Metric | Rule |
|---|---|---|---|
| Structured process coverage ≥90% | Stage3 Paraphrase 150 / canonical Structured | `parseable_process_coverage` | ≥0.90 |
| Direct answer-only compliance ≥95% | E11 eval 1050 pooled / canonical Direct | `direct_answer_only_compliance` | ≥0.95 |
| Keyword intervention coverage gap ≤10pp (synthetic) | minimal 150 lookup / canonical Structured | abs coverage gap A vs A_minus_series | ≤0.10 |
| Keyword intervention coverage gap ≤10pp (natural) | minimal 150 lookup / canonical Structured | abs coverage gap D vs D_minus_series | ≤0.10 |
| Naturalized Evidence F1 ≥65% | Stage3 Paraphrase 150 / canonical Structured | `evidence_f1_all_samples` | ≥0.65 |
| Naturalized answer accuracy ≥92% | Stage3 Paraphrase 150 / canonical Structured and Direct | `answer_accuracy` | both ≥0.92 |
| dev300 Direct answer accuracy ≥76% | dev300 300 / canonical Direct | `answer_accuracy` | ≥0.76 |

**Causal comparison:** Primary comparison is `E12_PAIRED − CONTROL_UNPAIRED_v2` (same rows/steps, per-base 4 Direct/4 Structured supervision, style-and-task mode marginals, assistant target multiset, supervised target tokens, natural rows and schedule; difference is within-question both-mode pairing). Use paired item-level exact McNemar for binary metrics and paired bootstrap 10k for F1/coverage gaps; report 95% CIs and exact/boostrap p-values. Historical E10-A/E11 checkpoint432 are equal-step context only; do not substitute standalone E12 target hits for the E12-vs-C1 causal contrast, and do not claim E12 solves naturalized process until the controls and targets are actually run.

**Held-out instruction diagnostic:** run each of 4 heldout instructions separately on structured sentinel sets (Stage3 Paraphrase 150 + keyword minimal 150) and direct sentinel sets (dev300 300 + Stage3 Paraphrase 150); compare each heldout instruction to canonical on the same items/mode. Report worst instruction, not just mean. Flag memorization if worst heldout structured process coverage is >5pp below canonical structured coverage, worst heldout direct compliance is >5pp below canonical direct compliance, or worst heldout answer accuracy is >2pp below canonical on identical items.

## 5. Boundaries and limitations

- **5-step smoke training completed for both arms** (GPU3, sequential, fresh LoRA, E10-A loss `v10_e10_a`, fixed order): paired RC=0, 5/5 steps, 40 microbatch loss records, final logged loss 1.7430 (token acc 0.6726); corrected control RC=0, 5/5 steps, 40 records, final logged loss 1.8434 (token acc 0.6795). All losses/grad norms finite; checkpoint-5 adapter+optimizer+trainer state present under ignored `v8/runs/smoke_e12_{paired,control}_s42/`. Smoke report/validation: `v8/reports/e12_smoke/smoke_report.md`, `smoke_validation.json` (34/34 checks). Smoke is pipeline viability only, not scientific evidence.
- **Formal E12 training has NOT started** and remains unauthorized: no `v8/runs/full_e12_*` exists and `train_e12.py --phase full` requires `--allow-full-training`. Formal training requires separate explicit authorization and must use fresh LoRA, E10-A loss (`v10_e10_a`), E12_PAIRED data and corrected CONTROL_UNPAIRED_v2 as equal-budget control; no Plan loss, no weight upload.
- 244 unique synthetic parents (vs 974) is the equal-budget cost of full 4-style × 2-mode crossing; reduced chart diversity and possible generalization limits must be reported.
- The 1496 natural rows are auxiliary legacy-prompt answer-only rows; they are not training examples of the new Direct/Structured instruction suffixes and are shared identically between arms; 4 natural rows were dropped solely for exact 3448-row/432-step/tail-4 equality.
- Keyword intervention targets are evaluated on frozen lookup-only probes (75 parents); no new paired calculate keyword target set has been built. Calculate keyword behavior can be reported on existing process eval sets but is not covered by the ≤10pp target definition.
- Naturalized vs synthetic wording can be lexically close on short questions (token Jaccard max 0.955; mean 0.687). Held-out instruction tests target instruction memorization, not full question-paraphrase generalization; Stage3 Paraphrase/H-full/H-lookup supplies naturalized-question generalization diagnostics.
- No human-gold review is available for new labels; labels/targets are derived deterministically from frozen E10-A gold. No Codex/human review claim should be made.
- No final Clean Test/Official Test/ChartQAPro Holdout access; E12 evaluation is on frozen existing dev/eval sets only.

## 6. Audit and freeze summary

- Data audit (v2): `v8/reports/e12_data_audit/e12_data_audit.md`, machine-readable `validation_e12_data.json` — **57/57 checks pass**.
- Independent verification: `v8/scripts/verify_e12_data_prep.py` → `v8/reports/e12_data_audit/independent_verify_e12_data_prep.json` — **24/24 checks pass**; supervised target token totals paired=control=**72,512**.
- Config refreeze: `v8/configs/e12_paired_s42.json`, `v8/configs/e12_control_s42.json`, `v8/reports/e12_data_audit/config_freeze_v2.json`; `v8/scripts/train_e12.py` enforces dataset hashes/fixed order and blocks `--phase full` without `--allow-full-training`.
- Smoke: `v8/reports/e12_smoke/smoke_report.md`, `smoke_validation.json` — **34/34 checks pass**; both arms exactly 5 optimizer steps, 40 microbatch loss records, all finite, checkpoint-5 present.
- Hashes: `v8/data/e12/manifest_freeze.json` and `checksums.sha256`; ignored smoke outputs under `v8/runs/smoke_e12_{paired,control}_s42/`; no formal `v8/runs/full_e12_*`, no uploaded weights.
- Pending: explicit authorization for formal E12 training; then run E12_PAIRED and corrected CONTROL_UNPAIRED_v2 with identical frozen E10-A protocol/schedule (432 steps each), evaluate per `evaluation_targets.json`, and report the three contrasts separately: E12 vs corrected control (primary paired-supervision contrast), E12 vs E10-A (full scheme practical value), E12 vs E11 (keyword-dependence mitigation), plus held-out instruction diagnostics and limitations.
