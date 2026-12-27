# E12 design/data-preparation audit

**Status:** `E12_DESIGN_DATA_PREP_ONLY_NOT_AUTHORIZED_FOR_TRAINING`; no E12 model/run/weights exist.

- Validation: **ALL PASS** (41/41 checks). Failed: []
- Files are frozen in `v8/data/e12/manifest_freeze.json` and `checksums.sha256`.

## Data summary

- 244 base synthetic questions = 122 lookup + 122 calculate; 244 distinct parent charts/images.
- 976 four-style question variants = 244 x 4; keyword-present/absent each 488; no-keyword variants contain zero `series`/`column` tokens and differ from keyword-present only by exact deletion of one ` series`.
- E12_PAIRED: 3,448 rows = 1,952 synthetic (244 bases x 4 styles x 2 canonical modes) + 1,496 unchanged E10-A natural auxiliary rows.
- CONTROL_UNPAIRED: 3,448 rows = same 1,952 synthetic rows/mode marginals + same 1,496 natural rows; 488 cells direct-only repeated twice + 488 cells structured-only repeated twice; zero cells with both modes.
- Exact budget both arms: 3,448 rows/epoch, 2 epochs, batch 2, accum 8 => 1,724 microbatches/epoch, 216 optimizer steps/epoch, **432 total optimizer steps**, tail 4 microbatches at steps 216/432 — exactly E10-A/E11.
- Four natural auxiliary rows were dropped deterministically (`naturally_dropped_auxiliary_rows`) to make 1,952 + 1,496 = 3,448 exact; they are not replaced/modified.

## Selected base distribution

| Axis | Counts |
|---|---|
| Task | {'calculate': 122, 'lookup': 122} |
| Operation | {'average': 31, 'difference': 37, 'lookup': 122, 'ratio': 24, 'sum': 30} |
| Chart type | {'bar': 220, 'line': 20, 'pie': 4} |
| Template family | {'avg_s1': 18, 'avg_s2': 13, 'diff_s1': 19, 'diff_s2': 18, 'lk_train_a': 41, 'lk_train_b': 41, 'lk_train_c': 40, 'ratio_s1': 10, 'ratio_s2': 14, 'sum_s1': 16, 'sum_s2': 14} |
| Unit | {'%': 53, '(empty)': 91, 'billion': 24, 'dollars': 5, 'million': 55, 'pp': 12, 'thousand': 4} |

## Mode / style balance

| Arm | Synthetic direct | Synthetic structured | Direct cells | Structured cells | Both-mode cells | Natural aux | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| E12_PAIRED | 976 | 976 | 976 | 976 | 976 | 1,496 | 3,448 |
| CONTROL_UNPAIRED | 976 | 976 | 488 | 488 | 0 | 1,496 | 3,448 |

## Instructions and targets

- Canonical direct: `Return only the final answer.` -> target strictly `<answer>GOLD</answer>` (checked: no other tags/text; gold exact).
- Canonical structured: `Provide the supporting evidence, expression and answer.` -> target byte-identical to E10-A structured target `<evidence>...</evidence><expression>...</expression><answer>...</answer>` (no Plan; empty lookup expression allowed as in E10-A).
- Held-out unseen catalog: 4 direct + 4 structured instruction paraphrases; all 8 are unique and disjoint from all training/canonical/legacy prompt strings; absent from every E12 training prompt.
- Legacy natural auxiliary prompt `Answer the question using the chart.` and answer-only E10-A messages are unchanged for the 1,496 retained natural rows; these are not part of the controlled new-instruction mode treatment.

## Leakage and invariants

- Selected base parents overlap with keyword 2x2 (75 parents): 0; with keyword minimal (75): 0.
- All E12 synthetic + natural training parent charts overlap with E11 eval gold parents (450): 0.
- Evidence labels preserved in all four styles; numeric-token multiset preserved versus original E10-A question; images exist; selected parents exclude standalone `series` label parents.
- Naturalized vs synthetic token Jaccard across 244 bases: mean 0.6872, range [0.2381, 0.9545]; no natural question equals its synthetic counterpart.

## Examples

### `e12b123` lookup (lookup)

- E10 original: `What is the value of 2001 in the Subscriptions per 100 inhabitants series?`
- synthetic keyword: `What is the value for 2001 in the Subscriptions per 100 inhabitants series?`
- synthetic no-keyword: `What is the value for 2001 in the Subscriptions per 100 inhabitants?`
- natural keyword: `What is the value for 2001 when reading the Subscriptions per 100 inhabitants series?`
- natural no-keyword: `What is the value for 2001 when reading the Subscriptions per 100 inhabitants?`
- gold answer: `0.3`

### `e12b001` calculate (sum)

- E10 original: `What is the sum of 2006 and 2007 in the Average ticket price in U.S. dollars column?`
- synthetic keyword: `What is the sum of 2006 and 2007 in the Average ticket price in U.S. dollars series?`
- synthetic no-keyword: `What is the sum of 2006 and 2007 in the Average ticket price in U.S. dollars?`
- natural keyword: `What total results from adding 2006 and 2007 in the Average ticket price in U.S. dollars series?`
- natural no-keyword: `What total results from adding 2006 and 2007 in the Average ticket price in U.S. dollars?`
- gold answer: `46.05 dollars`

## Design notes and limits

- E12 tests paired instruction supervision / output-mode control. It does **not** imply a claim that internal reasoning is absent or that generation equals internal reasoning; report mode-compliance/output behavior only.
- Budget preservation reduces unique synthetic parent coverage to 244 (from 974 in E10-A/E11) while keeping the exact row count/optimizer-step budget by fully crossing 244 bases x 4 styles x 2 modes and trimming 4 natural aux rows; generalization limitations must be reported.
- Counterfactual equal-budget unpaired control changes mode pairing only: same row count, same per-style/per-mode marginal counts, same base/style/question/target sets, same natural rows and same position schedule; only which rows share a cell and mode-within-cell differ.
- No E12 training, inference, model, optimizer, or weight artifact has been started or uploaded.
