# E10 data construction and order-audit report

Generated: 2026-12-23T21:45:22
Scope: data/order audit, E10-A/E10-B construction and seed-42 shuffle repair, H-lookup design, dev_300 rule annotation, loss compatibility, phase-2 training/eval smoke preparation and baselines. No formal E10 training, no final-test/holdout access.

## E10-A / E10-B datasets

| item | value |
|---|---:|
| E10-A records | 3448 |
| E10-B records | 3448 |
| task counts | `{'calculate': 974, 'lookup': 974, 'natural': 1500}` |
| source groups | `{'S': 1948, 'N': 1500}` |
| process samples | 1948 |
| natural unchanged vs E9 | True (1500) |
| E10-B plan counts | `{'calculate': 974, 'lookup': 974}` |
| max input tokens | 1342 (all <=4096: True) |

## Selection / parent coverage

| item | value |
|---|---:|
| original E9 S parents | 985 |
| selected parent charts | 974 |
| excluded parent charts | 11 ({'bar': 10, 'line': 1}) |
| parent coverage | 98.88% |
| calc operation counts | `{'ratio': 194, 'sum': 243, 'difference': 293, 'average': 244}` |
| calc chart counts | `{'bar': 882, 'line': 77, 'pie': 15}` |
| process samples per covered parent | 1 calc + 1 lookup on each selected parent (2 per covered parent) |

Operation/chart targets preserve exact half proportions from E9 S (243/293/244/194 and 882/77/15); 11 of 985 S parents are not in E10 because 974 calc records are required. Each covered parent gets 1 calc + 1 lookup (2 process samples), matching E9's typical 2-per-parent pattern. No validation/dev/H-full parents were added; H-full parents are held out.

## Lookup construction

- lookup records: 974; unique questions: 974; unique parents: 974; paired same parent as calc: True.
- unit distribution: `{'million': 233, '%': 287, '': 313, 'dollars': 23, 'billion': 102, 'thousand': 15, 'USD': 1}`
- chart distribution: `{'bar': 882, 'line': 77, 'pie': 15}`
- template families: 3 training families (`lk_train_a/b/c`), counts `{'lk_train_a': 325, 'lk_train_b': 325, 'lk_train_c': 324}`; template texts contain no arithmetic/comparison cues.
- Each lookup target is selected from clean_final evidence and independently validated against the existing v3 `read_cells` table-cell parser: exactly one matching (category row, series column) cell, finite value, matching cell value, single evidence operand, empty expression, answer parse equality, units preserved.
- Lookup answers use the serialized evidence value and unit (`value unit`; `%` attached), matching E9's synthetic answer conventions.

## H-lookup development set

- records: 150; unique parents: 150; parent set equals H-full: True; overlap with E10 training parents: 0.
- template families: `{'h_lookup_eval_a': 75, 'h_lookup_eval_b': 75}`; isolated from v3/H-full/E10-training families: True.
- One lookup record per H-full parent with `h_full_pair_id` and `h_full_record_ids`; phase-2 E9-432 baseline predictions for dev_300 and H-lookup are generated for development evaluation only; no E10 predictions exist yet and no final-test/holdout inference was run.

## Token budget differences vs E9 (exact Swift template encode)

| dataset | input tokens | supervised tokens | evidence | expression | answer | plan |
|---|---:|---:|---:|---:|---:|---:|
| E9_full | 1789017 | 139864 | 84670 | 14326 | 40868 | 0 |
| E9_selected_calc_records | 544237 | 61342 | 42318 | 7162 | 11862 | 0 |
| E10_A | 1762579 | 117789 | 65935 | 11058 | 40796 | 0 |
| E10_B | 1774267 | 129477 | 65935 | 11058 | 40796 | 11688 |

Parent counts: `{'E9_all': 1940, 'E9_S': 985, 'E10_calc': 974, 'E10_lookup': 974, 'E10_natural': 955, 'E10_all': 1929}`

The token counts make the confounds explicit: E10-A has fewer supervised tokens than E9 (lookup replaces half of the arithmetic process examples with shorter empty-expression records); E10-B adds plan-token supervision compared with E10-A. Both E10-A and E10-B retain exactly 1500 natural answer-only records unchanged.

## Training order audit

- seed=42 unified permutation applied to E10-A/B bodies and both indexes; permutation SHA256: `c2475af8ec509a12db60f8e275dfc8288718a0019a3573ee7581c97c091ee903`
- max consecutive same task type: before 1500 -> after 7
- post-shuffle 16-window task counts (min/max/mean): `{"calculate": {"min": 0, "max": 9, "mean": 4.511627906976744, "blocks_with": 214, "full_blocks": 215}, "lookup": {"min": 0, "max": 9, "mean": 4.52093023255814, "blocks_with": 214, "full_blocks": 215}, "natural": {"min": 1, "max": 12, "mean": 6.967441860465116, "blocks_with": 215, "full_blocks": 215}}`
- post-shuffle 100-window task counts (min/max/mean): `{"calculate": {"min": 21, "max": 34, "mean": 28.11764705882353, "blocks_with": 34, "full_blocks": 34}, "lookup": {"min": 18, "max": 42, "mean": 28.352941176470587, "blocks_with": 34, "full_blocks": 34}, "natural": {"min": 34, "max": 54, "mean": 43.529411764705884, "blocks_with": 34, "full_blocks": 34}}`
- E9 order/shuffle confound and window CSVs: `v6/reports/e10_order_audit.md` and `e9_order_windows{16,100}.csv`

## Data validation and blind audit

- Independent validation all_pass: `True` (33 checks).
- 100-case lookup blind audit: 100 stratified by chart type `{'bar': 90, 'line': 8, 'pie': 2}`; human reviewed=0; no human pass claimed. Files: `lookup_blind_audit_100.html`, `lookup_blind_audit_100.csv`.

## sha256

```text
65be4160b671115a02d7a353fe6cb365db59008afa81373851a8c4b51901fd8d  v6/data/e10_a.jsonl
8ecb024879b995dfc3a73007cfc6724f204b36b31c8a20bc22b0bbb8a95fc168  v6/data/e10_b.jsonl
f8641e4a02189605a939bd9483b16401b3d62d6d3515d49fe7baba1af432549c  v6/manifests/e10_a_index.jsonl
152df96e47f7f15940abeb24395104cff5c3a1f8c184be81c9a5d1b3561eebd3  v6/manifests/e10_b_index.jsonl
5f12e2ab257cb38cee54f4a74534bd8614f0bc5751c99c30ddf5a051e5f8266f  v6/manifests/h_lookup.jsonl
782c2de0fccc9cf362a5144e36609fc3922c686c3bcc626fc7175e06655e9a84  v6/reports/lookup_blind_audit_100.html
95c0df93a958b328850eb391090ee0d25256dd82ea2228e56c8a035a648a2bf9  v6/reports/lookup_blind_audit_100.csv
c2475af8ec509a12db60f8e275dfc8288718a0019a3573ee7581c97c091ee903  permutation
```
