# E10 Experiment Protocol Draft (Phase 2 preparation — no formal training started)

Status: data/order audit frozen; phase-2 order repair, eval script, unit tests, 5-step smoke tests, and E9-432 development baselines completed; **no formal E10 training or final-test inference has been started**.

## Research hypothesis

E9 learning process supervision improved structured evidence/execution on synthetic arithmetic but over-generated arithmetic on natural lookup questions. E10 tests whether adding explicit calculation/lookup process supervision with an optional plan tag:
1. retains E9 synthetic calculation behavior (H-full),
2. transfers lookup behavior to held-out lookup questions (H-lookup),
3. reduces unnecessary computation on natural questions (dev_300 task-type slices, after human confirmation).

## Data arms

| arm | composition | process plan tag | total |
|---|---|---:|---:|
| E10-A | 974 calc S + 974 matched lookup S + 1500 unchanged natural N | no | 3448 |
| E10-B | exactly E10-A records/order/questions/images/evidence/expression/answer | yes: `<plan>lookup</plan>` or `<plan>calculate</plan>` before process target | 3448 |

- Calc selection preserves half E9 S proportions exactly: sum 243 / difference 293 / average 244 / ratio 194; bar 882 / line 77 / pie 15; 974 of 985 S parents (11 excluded), one calc + one lookup per covered parent.
- Lookup items reuse clean_final validated evidence and v3 `read_cells` table-cell validation; single evidence operand, empty expression, value+unit consistent; 3 new training template families (12 templates).
- Natural N rows are byte-for-byte unchanged messages/images; no plan tag.

## Training configuration (future, identical to E9 unless explicitly noted)

- Fresh LoRA initialization from original `/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct` for each arm.
- LoRA rank 16, alpha 32, dropout 0.05, all-linear; freeze ViT and aligner; bf16; SDPA; gradient checkpointing; max_length 4096; packing false.
- Data order: E10 trains on the audited seed-42 file permutation (`v6/manifests/e10_shuffle_permutation.json`); E10 must pass `--dataset_shuffle false` and `--train_dataloader_shuffle false` so the effective order equals the audited permutation.
- Batch/step accounting: 2 epochs × 3,448 samples/epoch; per-device batch 2 → **1,724 microbatches/epoch** and **3,448 total microbatches**; gradient accumulation 8 → **216 optimizer steps/epoch**, **432 total optimizer steps**; each epoch's final accumulation group has 4 microbatches (tail denominator 4); effective batch size = 16; AdamW, lr 1e-4, cosine, warmup ratio 0.05, weight decay 0.01, max grad norm 1.0, seed 42, data_seed 42.
- E9 order-conflict note: E9's `args.json` had `dataset_shuffle=True` (Swift then applies an additional HF `Dataset.shuffle` before sequential DataLoader loading; exact runtime permutation was not logged). E9 is frozen and was **not** retrained. E10's explicit seed-42 order / no extra shuffle is a deliberate control change and must be reported as a confound.
- E10-A loss: unchanged E9 field-loss configuration (outer evidence 0.30 / expression 0.20 / answer 0.50; field weights category 1, series 1, value 1, unit 4, value_separator 3, separator 1, variable 1, evidence_tag 1).
- E10-B loss: E9 field loss with minimal `<plan>` compatibility wrapper (`v6/scripts/loss_compat.py`): plan tokens mapped to existing answer segment id 2; no new planning loss hyperparameter. Plan tokens are supervised with the existing answer weight; evidence field mapping unchanged.
- No training started; training must not begin until data review/blind audit and protocol approval.

## Evaluation design (no final test access)

1. **H-full** (existing 300 H-full synthetic arithmetic items): calculation/evidence/execution/format retention.
2. **H-lookup** (new, 150 items, 1 per H-full parent): lookup accuracy, single-evidence exactness, empty-expression format validity; parent pairing with H-full recorded; eval templates isolated from all training templates and existing H-full template families.
3. **dev_300 task-type annotation**: rule prelabels only, all unconfirmed, offline HTML/CSV for human review; slices: lookup/arithmetic/comparison/counting/extremum/other_or_uncertain. Do not treat no-keyword questions as automatically lookup; unmatched are `other_or_uncertain`.
4. **E9 baselines**: phase 2 generates E9-432 dev_300 and H-lookup Direct/P2 predictions from frozen checkpoints (development evaluation only); H-full P2 reuses tracked `v5/predictions/e9eval_hfull_p2_e9432/predictions.jsonl`; H-full Direct remains unavailable unless generated. E9 val_selection reference is reported separately.
5. **Future final benchmark policy**: Clean Test / Official Test / ChartQAPro Holdout remain untouched and are not used for data auditing/tuning in this phase.

## Controls and confounds to keep visible

- Parent coverage: E9 S 985 parents vs E10 process 974 parents; E9 all parents 1940 vs E10 1929; 11 excluded S parents (10 bar, 1 line).
- Process samples per parent: E10 2 (1 calc + 1 lookup) for each covered parent; E9 S had 963 parents with 2 and 22 with 1.
- Token counts (exact Swift template encoding, see `v6/reports/e10_data_report.json`): E9 full supervised 139,864; E10-A 117,789; E10-B 129,477 (including 11,688 plan tokens); E9 full input 1,789,017; E10-A 1,762,579; E10-B 1,774,267. Natural N token contribution unchanged (17,260 supervised).
- E10-A vs E10-B differ only by plan prefix; all other shared fields/order are identical.
- Order-repaired data: fixed seed-42 shuffle applied identically to E10-A/B bodies and indexes; pre-shuffle max same-task run 1500 → post-shuffle 7; task counts unchanged 974/974/1500. Audited windows: 16-window calculate 0–9 / lookup 0–9 / natural 1–12; 100-window 21–34 / 18–42 / 34–54. E9 order audit is provided for reference only.
- E10-B plan tokens are evidence/answer-compatible (`<plan>` mapped to segment 2), supervised under existing answer outer weight 0.50; no new loss weight was introduced. Plan diagnostics and `E10_LOSS_LOG` are training-only instrumentation.
- E10 evaluation adds plan accuracy, lookup unnecessary-computation rate, arithmetic operation recall, single-evidence accuracy, empty-expression validity, structured-answer accuracy, execution+fallback accuracy, Evidence F1, format validity, plan-expression consistency, plan-correct-but-execution-error, and plan-wrong-but-answer-correct. dev_300 rule prelabels remain unconfirmed and are never called human ground truth.
- All results must retain negative/non-significant outcomes; no final test or holdout tuning; no formal E10 training until protocol approval; smoke tests are limited to 5 optimizer steps and are not reported as experiment results.

## Stage outputs

See `v6/reports/e9_data_audit.md`, `v6/reports/e10_data_report.md`, `v6/reports/e10_order_audit.md`, `v6/reports/loss_compatibility.md`, `v6/reports/e10_baseline/`, `v6/reports/dev300_annotation_summary.json`, `v6/reports/lookup_blind_audit_100.html`, `v6/data/e10_a.jsonl`, `v6/data/e10_b.jsonl`, `v6/manifests/e10_*`, `v6/manifests/h_lookup.jsonl`, `v6/manifests/eval_inputs/`.
