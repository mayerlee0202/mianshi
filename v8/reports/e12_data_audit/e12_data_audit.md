# E12 design/data-preparation audit (v2 control refreeze)

**Status:** `CONTROL_REFROZEN_V2_SMOKE_ONLY_FORMAL_TRAINING_NOT_AUTHORIZED`; no formal E12 model/run/weights exist.

- Validation: **ALL PASS** (57/57 checks). Failed: []
- Files are frozen in `v8/data/e12/manifest_freeze.json` (schema v2) and `checksums.sha256`.
- **E12_PAIRED is byte-unchanged** from v1 commit `8ac15ec`: `e12_train_3448.jsonl` sha256 `fdc5c257a8c8...d4e57385`; `e12_train_index_3448.jsonl` sha256 `edf7ecab625d...633354c145`. Only CONTROL_UNPAIRED, assignment metadata, and experiment configs were refrozen.

## Data summary

- 244 base synthetic questions = 122 lookup + 122 calculate; 244 distinct parent charts/images.
- 976 four-style question variants = 244 x 4; keyword-present/absent each 488; no-keyword variants contain zero `series`/`column` tokens and differ from keyword-present only by exact deletion of one ` series`.
- E12_PAIRED: 3,448 rows = 1,952 synthetic (244 bases x 4 styles x 2 canonical modes) + 1,496 unchanged E10-A natural auxiliary rows.
- CONTROL_UNPAIRED v2: 3,448 rows = same 1,952 synthetic + same 1,496 natural rows; each base gets **4 Direct rows + 4 Structured rows + 4 keyword-present + 4 keyword-absent rows (8 total)**, with two styles Direct-only (duplicated x2) and the complementary two styles Structured-only (duplicated x2); zero cells have both modes.
- Exact budget both arms: 3,448 rows/epoch, 2 epochs, batch 2, accum 8 => 1,724 microbatches/epoch, 216 optimizer steps/epoch, **432 total optimizer steps**, tail 4 microbatches at steps 216/432 — identical to E10-A/E11.
- Four natural auxiliary rows were dropped deterministically only to hit 3,448 exactly; they are listed in `arms_and_budget.json` and otherwise untouched.

## Base-level supervision balance (corrected control)

| Per-base / global balance | E12_PAIRED | CONTROL_UNPAIRED v2 |
|---|---:|---:|
| Bases total | 244 | 244 |
| Direct rows per base | 4 (all 244 bases) | 4 (all 244 bases) |
| Structured rows per base | 4 (all 244 bases) | 4 (all 244 bases) |
| Keyword-present rows per base | 4 (all 244 bases) | 4 (all 244 bases) |
| Keyword-absent rows per base | 4 (all 244 bases) | 4 (all 244 bases) |
| Total rows per base | 8 | 8 |
| Bases with Direct=0 | 0 | 0 |
| Bases with Structured=0 | 0 | 0 |
| Bases with matching 4/4 | 244 | 244 |
| Synthetic Direct rows total | 976 | 976 |
| Synthetic Structured rows total | 976 | 976 |
| Per-style Direct rows each | 244 | 244 |
| Per-style Structured rows each | 244 | 244 |
| Per-task Direct rows (lookup/calculate) | 488 / 488 | 488 / 488 |
| Per-task Structured rows (lookup/calculate) | 488 / 488 | 488 / 488 |

- Six-pair scheme counts (choose 2 of 4 styles as Direct-only, duplicated x2): `{'natural_kw+natural_nokw': 41, 'synth_kw+natural_kw': 41, 'synth_kw+natural_nokw': 40, 'synth_kw+synth_nokw': 41, 'synth_nokw+natural_kw': 40, 'synth_nokw+natural_nokw': 41}`; each scheme 40–41 bases; balanced within task (20–21 each) and within operation (floor/ceil of n/6).
- Global style×mode, task×style×mode, operation×mode, and keyword×mode marginal counts are identical between arms. Per-operation style-level Direct rows can differ by at most 1 row for odd groups (difference 37, average 31) because the balanced assignment uses 2 copies per assigned base; per-operation Direct/Structured totals remain exact.

## Assistant target and supervised-token equality

- Assistant target multiset: **identical per base for all 244 bases and globally** (`paired == control`). Each base has exactly 4 Direct targets and 4 Structured targets in both arms; held-out/natural target rows are shared unchanged.
- Supervised assistant-target token totals (local Qwen3-VL-2B tokenizer, target only, add_special_tokens=false): **E12_PAIRED 72,512**, **CONTROL_UNPAIRED 72,512**; exact equality across full dataset and for all 244 synthetic bases.

## Selected base distribution

| Axis | Counts |
|---|---|
| Task | {'calculate': 122, 'lookup': 122} |
| Operation | {'average': 31, 'difference': 37, 'lookup': 122, 'ratio': 24, 'sum': 30} |
| Chart type | {'bar': 220, 'line': 20, 'pie': 4} |
| Template family | {'avg_s1': 18, 'avg_s2': 13, 'diff_s1': 19, 'diff_s2': 18, 'lk_train_a': 41, 'lk_train_b': 41, 'lk_train_c': 40, 'ratio_s1': 10, 'ratio_s2': 14, 'sum_s1': 16, 'sum_s2': 14} |
| Unit | {'%': 53, '(empty)': 91, 'billion': 24, 'dollars': 5, 'million': 55, 'pp': 12, 'thousand': 4} |

## Instructions, targets, leakage and invariants

- Canonical direct: `Return only the final answer.` -> target strictly `<answer>GOLD</answer>` (no other tags/text; gold exact).
- Canonical structured: `Provide the supporting evidence, expression and answer.` -> target byte-identical to E10-A structured target `<evidence>...</evidence><expression>...</expression><answer>...</answer>` (no Plan; empty lookup expression allowed as in E10-A).
- Held-out unseen catalog: 4 direct + 4 structured instruction paraphrases; unique, disjoint from canonical/legacy/training prompts, absent from every E12 training prompt.
- Legacy natural auxiliary prompt `Answer the question using the chart.` and 1,496 retained natural rows are unchanged and shared identically between arms.
- Selected base parents overlap with keyword 2x2 probes: 0; keyword minimal probes: 0; all E12 training parents overlap with E11 eval gold parents: 0.
- Evidence labels preserved in all four styles; numeric-token multiset preserved versus original E10-A question; all images exist; selected parents exclude standalone `series` label parents.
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

- E12 tests instruction-conditioned output behavior; it does **not** claim generated process equals internal reasoning or that internal reasoning is absent. Report mode-compliance/output behavior only.
- Budget preservation reduces unique synthetic parent coverage to 244 (from 974 in E10-A/E11) while fully crossing 244 bases x 4 styles x 2 modes and trimming 4 natural aux rows; generalization limitations must be reported.
- Corrected equal-budget control changes mode pairing only; same per-base 4 Direct/4 Structured supervision, same global/task/style/operation/keyword marginals (with odd-operation style-row tolerance <=1), same assistant target multiset and supervised target tokens, same natural rows and same position schedule. Primary comparison: E12_PAIRED vs CONTROL_UNPAIRED_v2; historical E10-A/E11 remain secondary equal-step baselines.
- No formal E12 training has been authorized or started. Smoke training (5 steps per arm) is the only authorized GPU step; no weight upload.
