# E10 final training-readiness report

Generated: 2026-12-24T22:38:58

**Status: READY_TO_LAUNCH_NOT_STARTED**. Formal training was NOT started; E9 was NOT retrained; loss function was NOT modified; no final test/holdout access. Blind-audit 100 and dev300 rule annotations remain unchanged/unconfirmed.

## 1. Paired lookup/calculate unit consistency (11 pairs)

All 11 specified pairs had their calculate Evidence units synchronized with the same lookup data point; ratio answers remain dimensionless, percent differences use `pp`, average/sum retain the original unit. Full before/after diff: `v6/reports/e10_unit_pair_patch_diff.csv` / `.jsonl`; patch manifest: `v6/manifests/e10_unit_pair_patch_manifest.json`.

| lookup | paired calculate | op | operand units after | answer after | rule |
|---|---|---|---|---|---|
| `e10_lookup_0333` | `v3_syn_0106` | average | `['billion', 'billion']` | `1 billion` (unit `billion`) | average preserves original unit billion |
| `e10_lookup_0797` | `v3_syn_0023` | difference | `['%', '%']` | `22.52pp` (unit `pp`) | percent difference -> pp; operands retain % |
| `e10_lookup_0533` | `v3_syn_0016` | sum | `['%', '%']` | `5.43%` (unit `%`) | sum preserves original unit % |
| `e10_lookup_0384` | `v3_syn_1741` | average | `['%', '%']` | `18%` (unit `%`) | average preserves original unit % |
| `e10_lookup_0907` | `v3_syn_0976` | sum | `['%', '%']` | `29.62%` (unit `%`) | sum preserves original unit % |
| `e10_lookup_0644` | `v3_syn_1640` | sum | `['billion', 'billion']` | `2.41 billion` (unit `billion`) | sum preserves original unit billion |
| `e10_lookup_0066` | `v3_syn_0458` | difference | `['%', '%']` | `2.96pp` (unit `pp`) | percent difference -> pp; operands retain % |
| `e10_lookup_0299` | `v3_syn_0735` | ratio | `['million', 'million']` | `0.04` (unit ``) | ratio answer dimensionless; operands retain original unit |
| `e10_lookup_0478` | `v3_syn_1487` | ratio | `['%', '%']` | `0.12` (unit ``) | ratio answer dimensionless; operands retain original unit |
| `e10_lookup_0577` | `v3_syn_1828` | sum | `['million', 'million']` | `19.9 million` (unit `million`) | sum preserves original unit million |
| `e10_lookup_0900` | `v3_syn_0807` | ratio | `['%', '%']` | `1.2` (unit ``) | ratio answer dimensionless; operands retain original unit |

## 2. Full paired Evidence unit audit

- Same-cell lookup/calculate evidence matches checked: **967**; mismatches: **0**.
- Calculate operand mixed-unit pairs: **0**; calculate answer-unit rule issues: **0**.
- Validation all_pass: **True** (37 checks); failed: `[]`.
- Counts: 3448 total = 974 calculate + 974 lookup + 1500 natural; seed42 line positions preserved; A/B same samples/parents/order/questions; only Plan prefix differs; parent/template isolation verified in `v6/reports/e10_data_validation.json` and `v6/reports/e10_final_cleaning_report.md`.

## 3. 8 OCR high-risk samples

- Independent offline HTML: `v6/reports/e10_ocr_high_risk_8_review.html` (SHA256 `c9fc96a6080976ca36ff8c5693a425a3da380fa901a785e3b3e0f2648bc588e9`); summary: `v6/reports/e10_ocr_high_risk_8_summary.md`.
- All 8 were inspected against original images/tables/paired calc: values are readable with noted OCR formatting (thousands spaces, merged labels, zero labels, reversed sign); no training target changed. Human review fields in HTML remain blank; no human pass is claimed.

| lookup | finding | status |
|---|---|---|
| `e10_lookup_0575` | 可见数据标签：2010 = 3.18（线图点标签 3.18 清晰）；表=3.18；series 含 U.S. dollars；配对 calculate 3.18+4.0=7.18 dollars，图中 2011* 标签为 4。 | `readable_exact; no change` |
| `e10_lookup_0974` | 图中 2011 标签为 12 201（千分位空格），对应表值 12201；OCR 误读为 12.201。配对 calculate 12201+12523=24724 million，图中 2010/2011 标签为 12 523/12 201。 | `readable_with_thousands_space; no change` |
| `e10_lookup_0425` | Orderbook 为 0 长度柱，图上零值标签/基线与表 0 一致；OCR 未稳定抽取 0。配对 calculate 34+0=34。 | `actual_zero_confirmed; no change` |
| `e10_lookup_0750` | 图中 2000 点标签 9.5% 清晰；表 9.5%；配对 calculate abs(11.63-9.5)=2.13pp，图中 2001/2000 标签 11.63%/9.5%。 | `readable_exact; no change` |
| `e10_lookup_0457` | 图中 Super 8 的 2019 标签为 2 925（千分位空格），对应表 2925；OCR 拆成 2/925。配对 average (2889+2925)/2=2907。 | `readable_with_thousands_space; no change` |
| `e10_lookup_0703` | 图中 Białystok 的 April 2020/March 2020 深色柱标签为 -8%；表=-8%；OCR 方向/负号识别为 %8-。配对 difference abs(-8-6)=14pp。 | `readable_exact; no change` |
| `e10_lookup_0510` | 图中 2021 的 August 2020 为 0% 零值标签/基线，表=0%；配对 difference abs(3-0)=3pp；OCR 可识别 0%。 | `actual_zero_confirmed; no change` |
| `e10_lookup_0521` | 图中 1990/1991/1992 标签为 5.5% 且彼此重叠，OCR 合并为 5.59...；表 1991=5.5%。配对 difference abs(6.2-5.5)=0.7pp。保留并交由人工离线复核重叠标签。 | `readable_overlapping_labels; no change; human confirmation recommended` |

## 4. Final SHA256 and token totals

| file | SHA256 |
|---|---|
| `e10_a` | `1cd177949a533900642b2768e2d3250c689cfcd5ccabe7932737499b4ecf9839` |
| `e10_b` | `84674d597cf26dcd1c52b88e835cecbece99d69a97cbb473862f0f188853ab91` |
| `e10_a_index` | `e1934170f7fa101eea815615203581af011011376f05e50306c6f237bd6d1fd8` |
| `e10_b_index` | `dc369f9486d17474a274cd53fc60676fce7d3a262feeb92cccd90d95347bf9aa` |

- E10-A tokens: `{'input_tokens': 1764184, 'supervised_tokens': 117954, 'evidence_tokens': 66056, 'expression_tokens': 11058, 'answer_tokens': 40840, 'plan_tokens': 0}`
- E10-B tokens: `{'input_tokens': 1775872, 'supervised_tokens': 129642, 'evidence_tokens': 66056, 'expression_tokens': 11058, 'answer_tokens': 40840, 'plan_tokens': 11688}`

## 5. dev300 AI exploratory slice and final config

- AI binary slice: 157 lookup + 41 calculate = 198; 37 priority-check pending; 102 non-binary other; original rule labels preserved. E9 baseline: Direct 159/198 (0.803), P2 37/198 (0.187), strict_format 185/198.
- Final configuration and launch commands: `v6/configs/e10_final_training_config.md` / `.json`; formal training remains NOT started.

## 6. Final verdict

**READY_TO_LAUNCH_NOT_STARTED** — data/validation/unit consistency complete; no further training data edits pending. Do not launch formal training or access final test/holdout without separate authorization.
