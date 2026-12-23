# E10 first-phase data construction report

Generated: 2026-12-23T21:45:22  
Scope: data audit, E10-A/E10-B construction, H-lookup design, dev_300 annotation, loss compatibility and unit tests only. No training, no inference, no test/holdout access.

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
- One lookup record per H-full parent with `h_full_pair_id` and `h_full_record_ids`; no model predictions exist yet; no inference was run.

## Token budget differences vs E9 (exact Swift template encode)

| dataset | input tokens | supervised tokens | evidence | expression | answer | plan |
|---|---:|---:|---:|---:|---:|---:|
| E9_full | 1789017 | 139864 | 84670 | 14326 | 40868 | 0 |
| E9_selected_calc_records | 544237 | 61342 | 42318 | 7162 | 11862 | 0 |
| E10_A | 1762579 | 117789 | 65935 | 11058 | 40796 | 0 |
| E10_B | 1774267 | 129477 | 65935 | 11058 | 40796 | 11688 |

Parent counts: `{'E9_all': 1940, 'E9_S': 985, 'E10_calc': 974, 'E10_lookup': 974, 'E10_natural': 955, 'E10_all': 1929}`

The token counts make the confounds explicit: E10-A has fewer supervised tokens than E9 (lookup replaces half of the arithmetic process examples with shorter empty-expression records); E10-B adds plan-token supervision compared with E10-A. Both E10-A and E10-B retain exactly 1500 natural answer-only records unchanged.

## Data validation and blind audit

- Independent validation all_pass: `True` (31 checks).
- 100-case lookup blind audit: 100 stratified by chart type `{'bar': 90, 'line': 8, 'pie': 2}`; human reviewed=0; no human pass claimed. Files: `lookup_blind_audit_100.html`, `lookup_blind_audit_100.csv`.

## sha256

```text
608938fac3b36d72928a46a52f462f0b9fbfe31b7e8deba86be3ffdebf3e3418  v6/data/e10_a.jsonl
aac0fddddc441390fafe3ab51bd6012d2869f07d368cd426dbf306a8f346d53b  v6/data/e10_b.jsonl
275fe962b0586548b62b754755cb7c76d458d918d464c4839700cc9a31d4fc72  v6/manifests/e10_a_index.jsonl
7c5df6c05126e854f9cf54b1b9e53125530d5d7c9caef97b9255db94e38b4032  v6/manifests/e10_b_index.jsonl
5f12e2ab257cb38cee54f4a74534bd8614f0bc5751c99c30ddf5a051e5f8266f  v6/manifests/h_lookup.jsonl
782c2de0fccc9cf362a5144e36609fc3922c686c3bcc626fc7175e06655e9a84  v6/reports/lookup_blind_audit_100.html
95c0df93a958b328850eb391090ee0d25256dd82ea2228e56c8a035a648a2bf9  v6/reports/lookup_blind_audit_100.csv
```
