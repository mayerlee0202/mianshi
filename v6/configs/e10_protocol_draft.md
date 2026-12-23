# E10 Experiment Protocol Draft (First Phase — no training started)

Status: data/audit frozen for review; **no formal training or inference has been started**.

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
- 2 epochs, 3,448 microbatches per epoch, per-device batch 2, gradient accumulation 8, effective batch 16; AdamW, lr 1e-4, cosine, warmup ratio 0.05, weight decay 0.01, max grad norm 1.0, seed 42, data_seed 42, no data shuffling.
- E10-A loss: unchanged E9 field-loss configuration (outer evidence 0.30 / expression 0.20 / answer 0.50; field weights category 1, series 1, value 1, unit 4, value_separator 3, separator 1, variable 1, evidence_tag 1).
- E10-B loss: E9 field loss with minimal `<plan>` compatibility wrapper (`v6/scripts/loss_compat.py`): plan tokens mapped to existing answer segment id 2; no new planning loss hyperparameter. Plan tokens are supervised with the existing answer weight; evidence field mapping unchanged.
- No training started; training must not begin until data review/blind audit and protocol approval.

## Evaluation design (no final test access)

1. **H-full** (existing 300 H-full synthetic arithmetic items): calculation/evidence/execution/format retention.
2. **H-lookup** (new, 150 items, 1 per H-full parent): lookup accuracy, single-evidence exactness, empty-expression format validity; parent pairing with H-full recorded; eval templates isolated from all training templates and existing H-full template families.
3. **dev_300 task-type annotation**: rule prelabels only, all unconfirmed, offline HTML/CSV for human review; slices: lookup/arithmetic/comparison/counting/extremum/other_or_uncertain. Do not treat no-keyword questions as automatically lookup; unmatched are `other_or_uncertain`.
4. **Missing predictions**: H-lookup and E9 dev_300 predictions are not available; this phase reports missing rather than launching inference. Existing E9 val_selection native reference only is reported separately.
5. **Future final benchmark policy**: Clean Test / Official Test / ChartQAPro Holdout remain untouched and are not used for data auditing/tuning in this phase.

## Controls and confounds to keep visible

- Parent coverage: E9 S 985 parents vs E10 process 974 parents; E9 all parents 1940 vs E10 1929; 11 excluded S parents (10 bar, 1 line).
- Process samples per parent: E10 2 (1 calc + 1 lookup) for each covered parent; E9 S had 963 parents with 2 and 22 with 1.
- Token counts (exact Swift template encoding, see `v6/reports/e10_data_report.json`): E9 full supervised 139,864; E10-A 117,789; E10-B 129,477 (including 11,688 plan tokens); E9 full input 1,789,017; E10-A 1,762,579; E10-B 1,774,267. Natural N token contribution unchanged (17,260 supervised).
- E10-A vs E10-B differ only by plan prefix; all other shared fields/order are identical.
- All results must retain negative/non-significant outcomes; no final test or holdout tuning.

## Stage outputs

See `v6/reports/e9_data_audit.md`, `v6/reports/e10_data_report.md`, `v6/reports/loss_compatibility.md`, `v6/reports/dev300_annotation_summary.json`, `v6/reports/lookup_blind_audit_100.html`, `v6/data/e10_a.jsonl`, `v6/data/e10_b.jsonl`, `v6/manifests/e10_*`, `v6/manifests/h_lookup.jsonl`.
