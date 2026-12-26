# E10 Stage-2 inference-protocol diagnostics

Status: **diagnostics complete; no training started**. Existing step-432 checkpoints E9-432 / E10-A-432 / E10-B-432 only. No new weights, no extra seeds, no E10-C, no Clean/Official Test or ChartQAPro Holdout access. Stage-1 original results preserved.

## Diagnostics design

- **D1**: reparse existing Stage-1 Direct raw outputs for Plan/Evidence/Expression tags (no inference).
- **D2**: training-consistent instruction; verified identical to Direct for all 3448×2 E10 training records and 750 eval prompts after image-token handling; reused Direct outputs.
- **D3**: concise structured instruction (Plan + Evidence + Expression + Answer; empty expression when lookup) frozen at `v6/reports/e10_stage2_diagnostics/prompts/D3_concise.txt`.
- **D4**: same concise instruction with calculate listed before lookup; tests option-order bias; frozen at `v6/reports/e10_stage2_diagnostics/prompts/D4_concise_swapped.txt`.
- **D5**: process-tag/complete-process coverage by synthetic vs natural, and natural human vs augmented source.
- Prompt SHA256: D3 `f36ec98a77c7eb00aae8e0dd1e02a240ffd3f68187bb073f81e09363c9560d2b`; D4 `b6117809b2fbc0cafe5c48440593288a9494f42c0314a7572ecb39b73e4e1746`. All models use identical frozen prompts and frozen greedy inference config (`max_new_tokens=512`, SDPA, bfloat16).

## D1 / D2: Direct raw-output reparse confirms autonomous E10-B planning

D2 prompt-equivalence check: equivalence=True, training records checked E10-A=3448, E10-B=3448, eval prompts=750; no bad records.

| model | dataset | n | valid lookup | valid calculate | invalid | missing | plan acc | evidence present | evidence correct | expr present | expr valid | expr empty | strict(p2 opt Plan) | complete process | process fidelity | answer acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| E9 | h_full | 300 | 0 | 0 | 0 | 300 | 0/300 | 251 | 221 | 251 | 251 | 0 | 250 | 0 | 108/300 | 90.67% |
| E9 | h_lookup | 150 | 0 | 0 | 0 | 150 | 0/150 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/150 | 96.67% |
| E9 | dev300 | 300 | 0 | 0 | 0 | 300 | 0/300 | 3 | 0 | 3 | 3 | 0 | 2 | 0 | — | 76.00% |
| E10_A | h_full | 300 | 0 | 0 | 0 | 300 | 0/300 | 281 | 243 | 281 | 281 | 0 | 278 | 0 | 131/300 | 90.67% |
| E10_A | h_lookup | 150 | 0 | 0 | 0 | 150 | 0/150 | 128 | 118 | 128 | 128 | 128 | 128 | 0 | 118/150 | 97.33% |
| E10_A | dev300 | 300 | 0 | 0 | 0 | 300 | 0/300 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | 77.67% |
| E10_B | h_full | 300 | 0 | 299 | 0 | 1 | 299/300 | 299 | 252 | 299 | 299 | 0 | 299 | 299 | 131/300 | 93.00% |
| E10_B | h_lookup | 150 | 149 | 0 | 0 | 1 | 149/150 | 149 | 134 | 149 | 149 | 149 | 149 | 149 | 134/150 | 98.00% |
| E10_B | dev300 | 300 | 0 | 2 | 0 | 298 | 2/300 | 2 | 0 | 2 | 2 | 0 | 2 | 2 | — | 76.33% |

- Validated user observation: E10-B Direct outputs Plan correctly for H-full **299/300** (`calculate`), H-lookup **149/150** (`lookup`), and emits any valid Plan on dev300 only **2/300** (both `calculate`). E9/E10-A Direct never emit Plan. D2 is byte-identical raw output to Direct for all 27 model×dataset combos.
- E10-B Direct also emits parseable Evidence for 299/300 H-full and 149/150 H-lookup, with evidence-correct 252/300 and 134/150; process fidelity 131/300 and 134/150. Thus autonomous process generation exists under the training instruction, even though the prompt does not ask for tags.

## P2/P3/D3/D4 plan behavior: strong prompt sensitivity, not explained by option order alone

E10-B valid-Plan counts by prompt (lookup / calculate / invalid+missing):

| dataset | Direct(D1/D2) | P2 | P3 | D3 concise | D4 swapped |
|---|---|---|---|---|---|
| h_full | 0 / 299 / 1 | 0 / 0 / 300 | 300 / 0 / 0 | 289 / 0 / 11 | 240 / 5 / 55 |
| h_lookup | 149 / 0 / 1 | 0 / 0 / 150 | 150 / 0 / 0 | 150 / 0 / 0 | 150 / 0 / 0 |
| dev300 | 0 / 2 / 298 | 0 / 0 / 300 | 300 / 0 / 0 | 289 / 1 / 10 | 289 / 5 / 6 |

- E10-B P3 outputs valid `<plan>lookup</plan>` on **all 750/750** predictions (H-full 300, H-lookup 150, dev300 300); under P3 its E10-B plan accuracy on H-full is 0% and H-lookup 100% (trivially lookup). P2 produces zero Plans for E10-B on all datasets. This exactly validates the reported anomaly.

- **D3 concise prompt** does not restore planning: E10-B D3 still selects lookup on 289/300 H-full and never calculate (11 invalid); H-lookup 150 lookup; dev300 289 lookup + 1 calculate. D3 changes answer behavior but not the lookup collapse; E10-A D3 H-full all invalid Plan (300/300), H-lookup 63 valid lookup + 87 invalid.

- **D4 swapped order** changes outputs but does not recover calculate: E10-B D4 H-full has 240 lookup, 5 calculate, 55 invalid; H-lookup 150 lookup; dev300 289 lookup + 5 calculate + 6 invalid. E10-A D4 H-full all 300 lookup (0 calculate). Order sensitivity is present (e.g., E10-B H-lookup D4 process fidelity 61.3% vs D3 11.3%, strict format 73.3% vs 14.0%; answer 97.3% vs 94.7%), but swapping lookup/calculate is not sufficient to fix the explicit-plan failure.

### D3/D4 answer and process summary

| model | dataset | D3 answer | D3 strict | D3 process fidelity | D4 answer | D4 strict | D4 process fidelity | D4−D3 answer delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E9 | h_full | 87.00% | 65.67% | 34.00% | 53.67% | 2.33% | 1.33% | -33.33% |
| E10_A | h_full | 91.67% | 0.00% | 0.00% | 82.67% | 18.33% | 13.33% | -9.00% |
| E10_B | h_full | 76.67% | 66.00% | 2.67% | 76.00% | 59.00% | 17.33% | -0.67% |
| E9 | h_lookup | 93.33% | 68.00% | 0.00% | 96.67% | 1.33% | 0.00% | 3.33% |
| E10_A | h_lookup | 96.00% | 0.67% | 0.00% | 92.67% | 0.67% | 0.00% | -3.33% |
| E10_B | h_lookup | 94.67% | 14.00% | 11.33% | 97.33% | 73.33% | 61.33% | 2.67% |
| E9 | dev300 | 48.67% | 44.67% | — | 61.33% | 6.00% | — | 12.67% |
| E10_A | dev300 | 65.00% | 0.00% | — | 68.67% | 12.00% | — | 3.67% |
| E10_B | dev300 | 68.00% | 38.67% | — | 64.00% | 51.67% | — | -4.00% |

### Prompt comparisons (selected)

`comparison` is named old_prompt_vs_new_prompt, and Δ = new − old (positive means the second prompt is higher).

| comparison | dataset | model | Δ answer | Δ plan coverage | Δ plan accuracy(all n) | Δ strict format | Δ process fidelity |
|---|---|---|---:|---:|---:|---:|---:|
| D3_vs_P3 | h_full | E9 | -37.00% | 25.33% | 0.33% | -64.67% | -34.00% |
| D3_vs_P3 | h_full | E10_A | -63.67% | 100.00% | 2.00% | 0.67% | 0.67% |
| D3_vs_P3 | h_full | E10_B | -29.33% | 3.67% | 0.00% | -65.33% | -2.33% |
| D3_vs_P3 | h_lookup | E9 | 2.67% | 0.00% | 0.00% | -68.00% | 0.00% |
| D3_vs_P3 | h_lookup | E10_A | 0.00% | 58.00% | 58.00% | -0.67% | 0.00% |
| D3_vs_P3 | h_lookup | E10_B | 0.67% | 0.00% | 0.00% | -12.67% | -11.33% |
| D3_vs_P3 | dev300 | E9 | 10.33% | 10.33% | 1.00% | -38.00% | — |
| D3_vs_P3 | dev300 | E10_A | -9.00% | 92.00% | 18.00% | 1.67% | — |
| D3_vs_P3 | dev300 | E10_B | 1.33% | 3.33% | 0.33% | -38.67% | — |
| D3_vs_P2 | h_full | E9 | 5.00% | -74.67% | 0.00% | 30.33% | 28.00% |
| D3_vs_P2 | h_full | E10_A | -0.33% | 0.00% | 0.00% | 94.00% | 54.33% |
| D3_vs_P2 | h_full | E10_B | 15.33% | -96.33% | 0.00% | 29.67% | 55.67% |
| D3_vs_P2 | h_lookup | E9 | -74.67% | -100.00% | -100.00% | 31.33% | 0.00% |
| D3_vs_P2 | h_lookup | E10_A | -3.33% | -42.00% | -42.00% | 91.33% | 42.00% |
| D3_vs_P2 | h_lookup | E10_B | -9.33% | -100.00% | -100.00% | 37.33% | -6.67% |
| D3_vs_P2 | dev300 | E9 | -32.67% | -89.67% | -21.67% | 44.00% | — |
| D3_vs_P2 | dev300 | E10_A | -15.67% | -8.00% | -4.67% | 83.33% | — |
| D3_vs_P2 | dev300 | E10_B | -30.33% | -96.67% | -21.67% | 30.00% | — |
| D4_vs_D3 | h_full | E9 | 33.33% | 9.33% | 0.00% | 63.33% | 32.67% |
| D4_vs_D3 | h_full | E10_A | 9.00% | -100.00% | 0.00% | -18.33% | -13.33% |
| D4_vs_D3 | h_full | E10_B | 0.67% | 14.67% | -1.67% | 7.00% | -14.67% |
| D4_vs_D3 | h_lookup | E9 | -3.33% | 0.00% | 0.00% | 66.67% | 0.00% |
| D4_vs_D3 | h_lookup | E10_A | 3.33% | -58.00% | -58.00% | 0.00% | 0.00% |
| D4_vs_D3 | h_lookup | E10_B | -2.67% | 0.00% | 0.00% | -59.33% | -50.00% |
| D4_vs_D3 | dev300 | E9 | -12.67% | 3.00% | 0.33% | 38.67% | — |
| D4_vs_D3 | dev300 | E10_A | -3.67% | -82.00% | -16.67% | -12.00% | — |
| D4_vs_D3 | dev300 | E10_B | 4.00% | -1.33% | -1.67% | -13.00% | — |
| D3_vs_D2 | h_full | E9 | 3.67% | -74.67% | 0.00% | 17.67% | 2.00% |
| D3_vs_D2 | h_full | E10_A | -1.00% | 0.00% | 0.00% | 92.67% | 43.67% |
| D3_vs_D2 | h_full | E10_B | 16.33% | 3.33% | 99.67% | 33.67% | 41.00% |
| D3_vs_D2 | h_lookup | E9 | 3.33% | -100.00% | -100.00% | -68.00% | 0.00% |
| D3_vs_D2 | h_lookup | E10_A | 1.33% | -42.00% | -42.00% | 84.67% | 78.67% |
| D3_vs_D2 | h_lookup | E10_B | 3.33% | -0.67% | -0.67% | 85.33% | 78.00% |
| D3_vs_D2 | dev300 | E9 | 27.33% | -89.67% | -21.67% | -44.00% | — |
| D3_vs_D2 | dev300 | E10_A | 12.67% | -8.00% | -4.67% | 0.00% | — |
| D3_vs_D2 | dev300 | E10_B | 8.33% | -96.00% | -21.00% | -38.00% | — |

## Answer-correct ≠ process-faithful

E10-A H-lookup P2 breakdown: answer correct **139/150** (92.67%), evidence correct **78/150**, valid empty expression **69/150**, strict format **138/150**, all four simultaneously (process fidelity) **63/150 = 42.00%**. Stage-1 expression states also include 45 single-variable expressions and 20 other legal expressions; some models repeat one operand and answer with a single-variable expression. Actual full-process fidelity by dataset/prompt is in `process_fidelity.csv`.

| dataset | prompt | model | answer correct | evidence correct | empty expr valid | expr exact | strict format | process fidelity |
|---|---|---|---:|---:|---:|---:|---:|---:|
| h_lookup | D1_reparse | E9 | 145/150 | 0/150 | 0/150 | 0/150 | 0/150 | 0/150 (0.00%) |
| h_lookup | D1_reparse | E10_A | 146/150 | 118/150 | 128/150 | 128/150 | 128/150 | 118/150 (78.67%) |
| h_lookup | D1_reparse | E10_B | 147/150 | 134/150 | 149/150 | 149/150 | 149/150 | 134/150 (89.33%) |
| h_lookup | P2 | E9 | 28/150 | 0/150 | 0/150 | 0/150 | 149/150 | 0/150 (0.00%) |
| h_lookup | P2 | E10_A | 139/150 | 78/150 | 69/150 | 69/150 | 138/150 | 63/150 (42.00%) |
| h_lookup | P2 | E10_B | 128/150 | 100/150 | 7/150 | 7/150 | 77/150 | 7/150 (4.67%) |
| h_lookup | P3 | E9 | 144/150 | 0/150 | 0/150 | 0/150 | 0/150 | 0/150 (0.00%) |
| h_lookup | P3 | E10_A | 144/150 | 0/150 | 28/150 | 28/150 | 0/150 | 0/150 (0.00%) |
| h_lookup | P3 | E10_B | 143/150 | 0/150 | 2/150 | 2/150 | 2/150 | 0/150 (0.00%) |
| h_lookup | D3 | E9 | 140/150 | 71/150 | 0/150 | 0/150 | 102/150 | 0/150 (0.00%) |
| h_lookup | D3 | E10_A | 144/150 | 38/150 | 51/150 | 51/150 | 1/150 | 0/150 (0.00%) |
| h_lookup | D3 | E10_B | 142/150 | 26/150 | 127/150 | 127/150 | 21/150 | 17/150 (11.33%) |
| h_lookup | D4 | E9 | 145/150 | 4/150 | 0/150 | 0/150 | 2/150 | 0/150 (0.00%) |
| h_lookup | D4 | E10_A | 139/150 | 0/150 | 1/150 | 1/150 | 1/150 | 0/150 (0.00%) |
| h_lookup | D4 | E10_B | 146/150 | 94/150 | 148/150 | 148/150 | 110/150 | 92/150 (61.33%) |
| h_full | D1_reparse | E9 | 272/300 | 221/300 | 0/300 | 127/300 | 250/300 | 108/300 (36.00%) |
| h_full | D1_reparse | E10_A | 272/300 | 243/300 | 0/300 | 158/300 | 278/300 | 131/300 (43.67%) |
| h_full | D1_reparse | E10_B | 279/300 | 252/300 | 0/300 | 160/300 | 299/300 | 131/300 (43.67%) |
| h_full | P2 | E9 | 276/300 | 231/300 | 0/300 | 244/300 | 288/300 | 186/300 (62.00%) |
| h_full | P2 | E10_A | 274/300 | 231/300 | 0/300 | 218/300 | 282/300 | 163/300 (54.33%) |
| h_full | P2 | E10_B | 276/300 | 244/300 | 0/300 | 221/300 | 287/300 | 175/300 (58.33%) |
| h_full | P3 | E9 | 150/300 | 0/300 | 0/300 | 4/300 | 3/300 | 0/300 (0.00%) |
| h_full | P3 | E10_A | 84/300 | 2/300 | 48/300 | 3/300 | 2/300 | 2/300 (0.67%) |
| h_full | P3 | E10_B | 142/300 | 1/300 | 39/300 | 2/300 | 2/300 | 1/300 (0.33%) |
| h_full | D3 | E9 | 261/300 | 141/300 | 0/300 | 157/300 | 197/300 | 102/300 (34.00%) |
| h_full | D3 | E10_A | 275/300 | 178/300 | 0/300 | 174/300 | 0/300 | 0/300 (0.00%) |
| h_full | D3 | E10_B | 230/300 | 128/300 | 232/300 | 21/300 | 198/300 | 8/300 (2.67%) |
| h_full | D4 | E9 | 161/300 | 4/300 | 0/300 | 7/300 | 7/300 | 4/300 (1.33%) |
| h_full | D4 | E10_A | 248/300 | 43/300 | 12/300 | 54/300 | 55/300 | 40/300 (13.33%) |
| h_full | D4 | E10_B | 228/300 | 148/300 | 78/300 | 107/300 | 177/300 | 52/300 (17.33%) |

## D5: synthetic vs natural process coverage

E10-B coverage by prompt and data group (complete process = valid Plan + parseable nonempty Evidence + valid Expression + nonempty Answer tag):

| prompt | synthetic H-full coverage | synthetic H-lookup coverage | natural all coverage | natural human | natural augmented | natural all plan valid | natural all answer |
|---|---:|---:|---:|---:|---:|---:|---:|
| D2_training_prompt | 0.997 | 0.993 | 0.007 | 0.013 | 0.000 | 0.67% | 76.33% |
| P2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00% | 37.67% |
| P3 | 0.010 | 0.013 | 0.000 | 0.000 | 0.000 | 100.00% | 69.33% |
| D3 | 0.673 | 0.140 | 0.390 | 0.500 | 0.280 | 96.67% | 68.00% |
| D4 | 0.610 | 0.733 | 0.530 | 0.467 | 0.593 | 98.00% | 64.00% |

Key coverage findings: E10-B Direct/D2 complete-process coverage is **100.0%** on synthetic H-full and **99.3%** on synthetic H-lookup, but **1.0%** on dev300 natural; natural human vs augmented 1.0% vs 0.0% (coverage), while answer accuracy is 64.0% human vs 89.3% augmented. Prompted protocols do not uniformly fix this: P2 gives 0% plan coverage for E10-B; P3 gives 100% valid lookup Plans but almost no full process (H-full coverage 0.7%, H-lookup 0.7%, natural 0%); D3 raises natural plan coverage to 96.7% but mostly lookup (H-full plan calculate 0, dev300 plan accuracy 21.7%); D4 has similar lookup bias. This supports template/synthetic-distribution shortcut dependence and unstable transfer, not a general planning ability.

### dev300 P2 source split (matches user observation)

| model | Human answer acc | Augmented answer acc | Human correct /150 | Augmented correct /150 | Total correct /300 |
|---|---:|---:|---:|---:|---:|
| E9 | 22.67% | 9.33% | 34/150 | 14/150 | 48/300 |
| E10_A | 34.67% | 64.00% | 52/150 | 96/150 | 148/300 |
| E10_B | 28.67% | 46.67% | 43/150 | 70/150 | 113/300 |

E10-A vs E9 net gain: 100 more correct on dev300 P2: **82 augmented + 18 human**; E10-A improves human 22.67%→34.67% (+12pp) and augmented 9.33%→64.00% (+54.67pp). E10-B vs E9: human 28.67% (+6pp), augmented 46.67% (+37.33pp). Natural transfer is real but concentrated in augmented questions.

## Hypothesis assessment

1. **Training/inference instruction distribution shift (supported).** Training user text is the Direct suffix (`Answer the question using the chart.`); D2 reuses Direct and E10-B autonomously emits correct Plan on 299/300 H-full and 149/150 H-lookup. Explicit P2/P3/D3/D4 instructions shift behavior into a lookup collapse (P3 750/750 lookup; D3 289/300 lookup on H-full).
2. **High prompt sensitivity (supported).** E10-B P2 emits 0 Plans; P3 emits valid Plan tags on all 750 but all lookup; Direct emits mostly correct Plan labels. The model is not learning a prompt-invariant planner.
3. **Synthetic/template shortcut dependence (supported).** Direct full-process coverage is ~100% on synthetic H-full/H-lookup vs ~1% on natural dev300; P2/P3 explicit-plan gains are large on dev300/AI subsets but source split shows gains concentrated in augmented questions; natural human accuracy remains modest. D3/D4 still select lookup on synthetic arithmetic.
4. **Explicit-Plan benefit cannot be concluded yet.** P2/P3 training/inference mismatch masks E10-B planning; D3/D4 concise/swapped prompts do not rescue calculate selection. The earlier Stage-1 conclusion “explicit Plan has no benefit” is premature; current evidence says it is not reliably elicited by the tested prompts.
5. **Faithful process remains weak even when answers are right.** E10-A H-lookup P2 gets 139/150 answers but only 63/150 have answer+evidence+empty-expression+strict-format all correct (42%), with 45 single-variable expressions and duplicated operands. Gains are mostly answered via fallback/answer tag.
6. **Natural transfer is real but narrow.** dev300 P2 E10-A +33.33pp overall, but 82/100 net new correct are augmented; human +12pp. Do not treat natural transfer as uniformly solved.

## Recommended next action (no training yet)

Do not train a new model yet. First fix/inspect instruction formatting and training-prompt consistency: separate prompt-format learning from rule generalization, test training-compatible structured prompts with explicit tag-order/option-order variants, and evaluate process fidelity/plan coverage on human vs augmented splits. If training is later considered, include prompt-diverse formatting and human-written natural supervision; do not use current P2/P3 plan metrics as evidence that explicit planning is ineffective.

## Independent recheck and artifacts

- D3/D4 run configs validated: all six jobs use the same base model/adapter SHA256, greedy decoding, max_new_tokens=512, SDPA, image pixel bounds and record_prompt, with 750 predictions each; `inference_config_validation` in `diagnostics_manifest.json` is true.

- Independent recheck: `independent_recheck.json` all_pass=True, 467 checks, metrics rows=54; failed=[]; errors=[].
- Frozen prompts/manifests: `prompts/D3_concise.txt`, `prompts/D4_concise_swapped.txt`, `manifest_prep.json`, `diagnostics_manifest.json`.
- Tables: `metrics.csv`, `plan_distribution.csv`, `process_fidelity.csv`, `d1_direct_reparse.csv`, `d5_coverage.csv`, `prompt_comparison.csv`; predictions: `predictions/D1_reparse`, `D3`, `D4` (D2 reuses verified Direct; P2/P3 and original Direct remain in Stage-1 `v6/reports/e10_stage1_eval/predictions`).
- Inference logs/run configs: `logs/`; original Stage-1 results and training data/config untouched. No model weights uploaded.
