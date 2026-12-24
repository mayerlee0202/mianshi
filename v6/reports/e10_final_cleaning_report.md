# E10 final pre-training data cleaning report

Generated: 2026-12-24T22:03:29

Scope: final cleaning before E10 formal training. No training started; no final test/holdout access. Blind-audit files and dev300 rule annotation files remain unchanged; human review fields stay blank.

## Inputs and before/after SHA256

- AI review source: `v6/reports/ai_review/lookup_ai.csv` (SHA256 `cc54fdef38d4619cc595a8a4dbe19c5f6e58c81e52cc9050cd319e150403c288`), `v6/reports/ai_review/dev300_ai.csv` (SHA256 `ac2d2c6e248b1cac1c0b95e64cab453af600a52187a86d1a2ae913c771170edd`).

| file | before SHA256 | after SHA256 |
|---|---|---|
| `e10_a` | `65be4160b671115a02d7a353fe6cb365db59008afa81373851a8c4b51901fd8d` | `31b832b693788fbf6dbd1933071de98f26327151371b03c6656ae26d5fb2aa39` |
| `e10_b` | `8ecb024879b995dfc3a73007cfc6724f204b36b31c8a20bc22b0bbb8a95fc168` | `3746c98f4fde965ad3c8bfd0b395be659afae031768b6a4c40d379d8bacc12f9` |
| `e10_a_index` | `f8641e4a02189605a939bd9483b16401b3d62d6d3515d49fe7baba1af432549c` | `1fd4b860f7e262ec9e0978bd0b5873ed1a52f1b8948cc27d3369954cce405ddc` |
| `e10_b_index` | `152df96e47f7f15940abeb24395104cff5c3a1f8c184be81c9a5d1b3561eebd3` | `f1376d7d289f6950fa8eba4e84300a408ef011c58f8805ffb91ceca8d7be9a6a` |

`v6/manifests/e10_sha256.txt` updated with final hashes; blind-audit CSV/HTML hashes unchanged in that file.

## Section 1: four rejected samples resolved

All four parents were replaced as complete parent pairs (lookup + paired calculate) by unused, clean_final S-only parents; each replacement cell was checked against table + chart labels. Operation/chart counts were preserved with same-parent E9 diff→sum rebalances where needed.

| old calc slot | replacement calc / paired lookup | resolution |
|---|---|---|
| `v3_syn_0283` | `v4_clean2_0007`; calc op `difference`; lookup `e10_lookup_0037` | LA004: parent chart has no data labels; replacement parent two_col_104122 has readable labels/table match; lookup 2010=2002 million; calc difference retained. |
| `v3_syn_0062` | `v4_clean2_0008`; calc op `average`; lookup `e10_lookup_0227` | LA017: table 0% conflicts chart 21%; replacement parent two_col_103301 line avg; lookup 2001=37.2; calc average retained. |
| `v3_syn_0204` | `v4_clean_0008`; calc op `difference`; lookup `e10_lookup_0345` | LA030: chart 49.9k/66.2k vs table 49.9/66.2; entire table scale lost; replacement parent two_col_61346 diff/bar; lookup 2016=167.55 million. |
| `v3_syn_0192` | `v4_clean2_0003`; calc op `difference`; lookup `e10_lookup_0712` | LA072: stacked segments unlabeled; replacement parent two_col_21945 diff/bar; lookup 2010=197.3 billion. |
| `v3_syn_1588` | `v3_syn_0071`; calc op `difference`; lookup `e10_lookup_0922` | Full-audit 506k: chart 14k/506k/584k vs table 14/506/584; replacement parent OECD_FOREIGN... diff/bar; lookup Finland=63.5%. |
| `v3_syn_1094` | `v4_clean2_0001`; calc op `difference`; lookup `e10_lookup_0233` | Full-audit 13 million: chart 13 million tonnes vs table 13; replacement parent multi_col_20929 diff/bar; lookup Q4 '20 Pessimistic=8%. |
| `v3_syn_1357` | `v4_clean_0002`; calc op `average`; lookup `e10_lookup_0502` | Full-audit table DK=0 vs chart 1 (Jul/Sep 2015); replacement parent two_col_21106 avg/bar; lookup 2008=57.01; pair calc average 57.43. |
| `v3_syn_0348` | `v4_clean2_0006`; calc op `average`; lookup `e10_lookup_0183` | Full-audit table Favorable zeros/nan vs chart values (Israel 7); replacement parent two_col_103214 avg/bar; lookup 2010=1.61 million; pair calc avg 1.56 million. |

Operation rebalances (same parent, E9 diff→sum; counts preserved): `v3_syn_0341`→`v3_syn_0342`, `v3_syn_0265`→`v3_syn_0266`, `v3_syn_0031`→`v3_syn_0032`.

## Section 2: unit review (9 AI-flagged samples) and full-audit remediations

| audit | lookup | category | action | unit | basis |
|---|---|---|---|---|---|
| LA009 | `e10_lookup_0100` | 合法的单位省略 | keep_unchanged | `` | Chart labels directly show 3.76 kg and subtitle says kilograms per animal; series is 'Eggs per bird, 1991'. Existing standardized unit vocabulary encodes %/pp/scale words/dollars only; kg is a non-standard physical ratio unit. Per 'do not mechanically add units', keep unitless; numeric label/table value 3.76 agrees. |
| LA025 | `e10_lookup_0299` | 明确单位缺失 | fix_unit | `million` | Chart y-axis explicitly says Revenue in million GBP and labels 7.2; series 'Other'/table has no unit. 'million' is a supported scale unit; add unit million, value unchanged (7.2 million). |
| LA028 | `e10_lookup_0333` | 明确单位缺失 | fix_unit | `billion` | Chart axis explicitly says Content spend in billion U.S. dollars and labels 1; series '2013'/table lacks unit. Add supported scale unit billion, value unchanged (1 billion). |
| LA033 | `e10_lookup_0384` | 明确单位缺失 | fix_unit | `%` | Chart title explicitly says '% following each story very closely'; series 'Values' and table omit %. % is a supported unit; add %, value unchanged (16%). |
| LA043 | `e10_lookup_0441` | 合法的单位省略 | keep_unchanged | `` | Chart labels directly show 0.18 hectares and subtitle defines hectares per person; series 'Arable land use per person, 1975'. hectares is a non-standard physical ratio unit not in canonical unit vocabulary; keep unitless rather than mechanically adding. |
| LA047 | `e10_lookup_0478` | 明确单位缺失 | fix_unit | `%` | Pie slice labels directly show President Obama 40%; table 'Value'=40.0 lacks %. % is supported; add %, value unchanged (40%). |
| LA058 | `e10_lookup_0577` | 明确单位缺失 | fix_unit | `million` | Chart y-axis says Sales in millions and labels 18.5; series/table lacks unit. Add supported scale unit million, value unchanged (18.5 million). |
| LA066 | `e10_lookup_0644` | 明确单位缺失 | fix_unit | `billion` | Chart y-axis says Profit in billion U.S. dollars and labels 1.75; series/table lacks unit. Add supported scale unit billion, value unchanged (1.75 billion). |
| LA095 | `e10_lookup_0900` | 明确单位缺失 | fix_unit_and_period | `%` | Chart subtitle says '% of U.S. teens...' and labels 20; table 'Less often'=20.0 lacks %. Add supported %, value unchanged (20%). Also normalize table period '2014 2015' to chart label '2014-2015' in question/evidence; paired calc remains frozen E9 target. |

Nine-sample classification summary: `明确单位缺失=7` (fixed unit only, value unchanged: LA025, LA028, LA033, LA047, LA058, LA066, LA095), `合法的单位省略=2` (LA009 kg, LA043 hectares; non-standard physical ratio units not in canonical unit vocabulary, not mechanically added), `数值倍率错误=0` among the 9 (LA030 handled in section 1), `单位已包含在series中=0`. LA095 also normalized table period `2014 2015` to chart label `2014-2015` in question/evidence; paired calc remains frozen E9 target.

Additional full-974-audit fixes (not in the AI 9 list): `FULL-UNIT-01` e10_lookup_0797 明确单位缺失 -> `%`, `FULL-UNIT-02` e10_lookup_0533 明确单位缺失 -> `%`, `FULL-UNIT-03` e10_lookup_0907 明确单位缺失 -> `%`, `FULL-UNIT-04` e10_lookup_0066 明确单位缺失 -> `%`; full parent replacements for table-zero/scale issues listed above. Full details: `v6/reports/e10_unit_audit.csv` / `.json` / `.md`.

## Section 3-4: full lookup audit and experimental controls

- All 974 lookups audited against table cell + OCR visibility + scale/percent/zero checks. Final auto status: `{'needs_manual_review': 288, 'auto_consistent_unconfirmed': 686}`; deterministic flags: 0; auto-consistent unconfirmed: 686; needs manual review separate: 288. No row is called a human pass. See `v6/reports/e10_lookup_full_audit.md` and CSV.
- Counts preserved: `{'lookup': 974, 'calculate': 974, 'natural': 1500}`; calc ops `{'average': 244, 'ratio': 194, 'difference': 293, 'sum': 243}`; calc/lookup chart types `{'bar': 882, 'line': 77, 'pie': 15}`/`{'bar': 882, 'line': 77, 'pie': 15}`; lookup families `{'lk_train_c': 324, 'lk_train_a': 325, 'lk_train_b': 325}`; calc parents 974 unique; lookup questions 974 unique; lookup shares same parents as calc; A/B same samples/parents/order/questions (`True`); only Plan prefix differs.
- Parent isolation: `{'train_hfull_parent_overlap': 0, 'train_hfull_table_overlap': 0, 'train_dev_val_eval_image_sha_overlap': 0}`; template isolation: overlap train lookup vs H-lookup = `[]`, vs H-full = `[]`.
- Exact Swift token totals before -> after:
  - E10-A: `{'input_tokens': 1762579, 'supervised_tokens': 117789, 'evidence_tokens': 65935, 'expression_tokens': 11058, 'answer_tokens': 40796, 'plan_tokens': 0}` -> `{'input_tokens': 1764167, 'supervised_tokens': 117937, 'evidence_tokens': 66044, 'expression_tokens': 11058, 'answer_tokens': 40835, 'plan_tokens': 0}`
  - E10-B: `{'input_tokens': 1774267, 'supervised_tokens': 129477, 'evidence_tokens': 65935, 'expression_tokens': 11058, 'answer_tokens': 40796, 'plan_tokens': 11688}` -> `{'input_tokens': 1775855, 'supervised_tokens': 129625, 'evidence_tokens': 66044, 'expression_tokens': 11058, 'answer_tokens': 40835, 'plan_tokens': 11688}`
- Validation: `v6/reports/e10_data_validation.json` all_pass=`True` (33 checks); max input tokens `1342`; all <=4096 `True`.
- Preserved audit materials: blind audit CSV `95c0df93a958b328850eb391090ee0d25256dd82ea2228e56c8a035a648a2bf9`, HTML `782c2de0fccc9cf362a5144e36609fc3922c686c3bcc626fc7175e06655e9a84`; dev300 rule manifest `a6dadeda45597b2d93dbfde339239d0463dffc725ca7557bb0c2c64f81526bd0`; no human fields filled.

## Section 5: dev300 AI-reviewed exploratory slice

- Binary AI slice: **157 lookup + 41 calculate = 198** (`ai_binary_candidate` from `dev300_ai.csv`; AI provenance retained, human fields blank/unconfirmed, original rule labels preserved separately). Priority=check pending: 37 (all excluded from binary, kept pending). Non-binary other: 102 with independent task-type stats. Files under `v6/manifests/dev300_ai_*.jsonl`; report `v6/reports/dev300_ai_binary_baseline/summary.md`.
- E9-432 existing-prediction baseline on 198 slice: Direct structured answer `159/198` (0.803); P2 structured answer `37/198` (0.187); P2 strict_format_validity `185/198`. Slice is exploratory/unconfirmed, not human ground truth.

## Changed rows

Total changed rows: 30; full before/after diff: `v6/reports/e10_training_cleaning_diff.csv` and `.jsonl`.
