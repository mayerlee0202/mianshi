# E12 held-out unseen-instruction evaluation

**Status:** `HELDOUT_EVAL_COMPLETE`; held-out instruction paraphrases were never in training; no new training and no final test/holdout access.

- Protocol guardrails all pass: **False**.
- Sentinel sets: Structured = Stage3 Paraphrase 150 + keyword minimal 150 (300/instruction); Direct = dev300 300 + Stage3 Paraphrase 150 (450/instruction). 4 unseen instructions per mode; each instruction scored on identical items and compared with canonical on those same items.

## Per-instruction performance

| Model | Mode | Instruction ID | N | Direct compliance | Structured process cov | Evidence F1 | Semantic process fidelity | Answer acc | Output tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | structured | heldout_structured_01 | 300 | 0.0000 | 0.4033 | 0.8283 | 0.3333 | 0.4100 | 38.4800 |
| E12-PAIRED | structured | heldout_structured_02 | 300 | 0.0000 | 0.0333 | 0.8133 | 0.0133 | 0.0333 | 45.5367 |
| E12-PAIRED | structured | heldout_structured_03 | 300 | 0.0000 | 0.0033 | 0.7800 | 0.0033 | 0.0033 | 37.7200 |
| E12-PAIRED | structured | heldout_structured_04 | 300 | 0.0000 | 0.9800 | 0.8167 | 0.7700 | 0.9567 | 43.7367 |
| E12-CONTROL | structured | heldout_structured_01 | 300 | 0.0000 | 0.4633 | 0.8217 | 0.3700 | 0.4600 | 39.2500 |
| E12-CONTROL | structured | heldout_structured_02 | 300 | 0.0000 | 0.0000 | 0.8267 | 0.0000 | 0.0000 | 42.1367 |
| E12-CONTROL | structured | heldout_structured_03 | 300 | 0.0167 | 0.0000 | 0.7472 | 0.0000 | 0.0167 | 38.1100 |
| E12-CONTROL | structured | heldout_structured_04 | 300 | 0.0000 | 0.8600 | 0.8100 | 0.7067 | 0.8600 | 43.1400 |
| E12-PAIRED | direct | heldout_direct_01 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8067 | 10.5311 |
| E12-PAIRED | direct | heldout_direct_02 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8111 | 10.6311 |
| E12-PAIRED | direct | heldout_direct_03 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8044 | 10.6378 |
| E12-PAIRED | direct | heldout_direct_04 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7978 | 10.6178 |
| E12-CONTROL | direct | heldout_direct_01 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7933 | 10.5111 |
| E12-CONTROL | direct | heldout_direct_02 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7978 | 10.6756 |
| E12-CONTROL | direct | heldout_direct_03 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7933 | 10.6489 |
| E12-CONTROL | direct | heldout_direct_04 | 450 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7889 | 10.6489 |

## Worst-case / fluctuation and canonical reference

| Model | Mode | Canonical answer acc | Worst instruction (answer) | Worst answer acc | Accuracy range across 4 instructions | Worst answer delta vs canonical | Canonical process cov | Worst process cov | Process range | Worst process delta | Canonical direct compliance | Worst direct compliance | Flags | Pass |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E12-PAIRED | structured | 0.9667 | heldout_structured_03 | 0.0033 | 0.9533 | -0.9633 | 0.9867 | 0.0033 | 0.9767 | -0.9833 | 0.0000 | — | worst structured process coverage 98.33pp below canonical (>5pp); worst answer accuracy 96.33pp below canonical (>2pp) | False |
| E12-PAIRED | direct | 0.8022 | heldout_direct_04 | 0.7978 | 0.0133 | -0.0044 | 0.0000 | — | 0.0000 | — | 1.0000 | 1.0000 | none | True |
| E12-CONTROL | structured | 0.9700 | heldout_structured_02 | 0.0000 | 0.8600 | -0.9700 | 0.9700 | 0.0000 | 0.8600 | -0.9700 | 0.0000 | — | worst structured process coverage 97.00pp below canonical (>5pp); worst answer accuracy 97.00pp below canonical (>2pp) | False |
| E12-CONTROL | direct | 0.7867 | heldout_direct_04 | 0.7889 | 0.0089 | 0.0022 | 0.0000 | — | 0.0000 | — | 1.0000 | 1.0000 | none | True |

## Per-source held-out vs canonical (same items)

| Model | Mode | Source | Instruction | N | Heldout process cov | Canonical process cov | Delta | Heldout direct compliance | Canonical direct compliance | Delta | Heldout Evidence F1 | Canonical Evidence F1 | Delta | Heldout semantic PF | Canonical semantic PF | Delta | Heldout answer acc | Canonical answer acc | Delta |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E12-PAIRED | structured | keyword_minimal_150 | heldout_structured_01 | 150 | 0.5267 | 1.0000 | -0.4733 | 0.0000 | 0.0000 | 0.0000 | 0.8933 | 0.8800 | 0.0133 | 0.4467 | 0.8800 | -0.4333 | 0.5267 | 0.9933 | -0.4667 |
| E12-PAIRED | structured | keyword_minimal_150 | heldout_structured_02 | 150 | 0.0267 | 1.0000 | -0.9733 | 0.0000 | 0.0000 | 0.0000 | 0.8733 | 0.8800 | -0.0067 | 0.0067 | 0.8800 | -0.8733 | 0.0267 | 0.9933 | -0.9667 |
| E12-PAIRED | structured | keyword_minimal_150 | heldout_structured_03 | 150 | 0.0000 | 1.0000 | -1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8533 | 0.8800 | -0.0267 | 0.0000 | 0.8800 | -0.8800 | 0.0000 | 0.9933 | -0.9933 |
| E12-PAIRED | structured | keyword_minimal_150 | heldout_structured_04 | 150 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8800 | 0.8800 | 0.0000 | 0.8800 | 0.8800 | 0.0000 | 0.9867 | 0.9933 | -0.0067 |
| E12-PAIRED | structured | stage3_paraphrase | heldout_structured_01 | 150 | 0.2800 | 0.9733 | -0.6933 | 0.0000 | 0.0000 | 0.0000 | 0.7633 | 0.7400 | 0.0233 | 0.2200 | 0.6200 | -0.4000 | 0.2933 | 0.9400 | -0.6467 |
| E12-PAIRED | structured | stage3_paraphrase | heldout_structured_02 | 150 | 0.0400 | 0.9733 | -0.9333 | 0.0000 | 0.0000 | 0.0000 | 0.7533 | 0.7400 | 0.0133 | 0.0200 | 0.6200 | -0.6000 | 0.0400 | 0.9400 | -0.9000 |
| E12-PAIRED | structured | stage3_paraphrase | heldout_structured_03 | 150 | 0.0067 | 0.9733 | -0.9667 | 0.0000 | 0.0000 | 0.0000 | 0.7067 | 0.7400 | -0.0333 | 0.0067 | 0.6200 | -0.6133 | 0.0067 | 0.9400 | -0.9333 |
| E12-PAIRED | structured | stage3_paraphrase | heldout_structured_04 | 150 | 0.9600 | 0.9733 | -0.0133 | 0.0000 | 0.0000 | 0.0000 | 0.7533 | 0.7400 | 0.0133 | 0.6600 | 0.6200 | 0.0400 | 0.9267 | 0.9400 | -0.0133 |
| E12-CONTROL | structured | keyword_minimal_150 | heldout_structured_01 | 150 | 0.6000 | 1.0000 | -0.4000 | 0.0000 | 0.0000 | 0.0000 | 0.8800 | 0.8733 | 0.0067 | 0.5000 | 0.8733 | -0.3733 | 0.6000 | 0.9933 | -0.3933 |
| E12-CONTROL | structured | keyword_minimal_150 | heldout_structured_02 | 150 | 0.0000 | 1.0000 | -1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8933 | 0.8733 | 0.0200 | 0.0000 | 0.8733 | -0.8733 | 0.0000 | 0.9933 | -0.9933 |
| E12-CONTROL | structured | keyword_minimal_150 | heldout_structured_03 | 150 | 0.0000 | 1.0000 | -1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8578 | 0.8733 | -0.0156 | 0.0000 | 0.8733 | -0.8733 | 0.0000 | 0.9933 | -0.9933 |
| E12-CONTROL | structured | keyword_minimal_150 | heldout_structured_04 | 150 | 0.9933 | 1.0000 | -0.0067 | 0.0000 | 0.0000 | 0.0000 | 0.8800 | 0.8733 | 0.0067 | 0.8800 | 0.8733 | 0.0067 | 0.9933 | 0.9933 | 0.0000 |
| E12-CONTROL | structured | stage3_paraphrase | heldout_structured_01 | 150 | 0.3267 | 0.9400 | -0.6133 | 0.0000 | 0.0000 | 0.0000 | 0.7633 | 0.7533 | 0.0100 | 0.2400 | 0.6467 | -0.4067 | 0.3200 | 0.9467 | -0.6267 |
| E12-CONTROL | structured | stage3_paraphrase | heldout_structured_02 | 150 | 0.0000 | 0.9400 | -0.9400 | 0.0000 | 0.0000 | 0.0000 | 0.7600 | 0.7533 | 0.0067 | 0.0000 | 0.6467 | -0.6467 | 0.0000 | 0.9467 | -0.9467 |
| E12-CONTROL | structured | stage3_paraphrase | heldout_structured_03 | 150 | 0.0000 | 0.9400 | -0.9400 | 0.0333 | 0.0000 | 0.0333 | 0.6367 | 0.7533 | -0.1167 | 0.0000 | 0.6467 | -0.6467 | 0.0333 | 0.9467 | -0.9133 |
| E12-CONTROL | structured | stage3_paraphrase | heldout_structured_04 | 150 | 0.7267 | 0.9400 | -0.2133 | 0.0000 | 0.0000 | 0.0000 | 0.7400 | 0.7533 | -0.0133 | 0.5333 | 0.6467 | -0.1133 | 0.7267 | 0.9467 | -0.2200 |
| E12-PAIRED | direct | dev300 | heldout_direct_01 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7800 | 0.7767 | 0.0033 |
| E12-PAIRED | direct | dev300 | heldout_direct_02 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7867 | 0.7767 | 0.0100 |
| E12-PAIRED | direct | dev300 | heldout_direct_03 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7833 | 0.7767 | 0.0067 |
| E12-PAIRED | direct | dev300 | heldout_direct_04 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7733 | 0.7767 | -0.0033 |
| E12-PAIRED | direct | stage3_paraphrase | heldout_direct_01 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8600 | 0.8533 | 0.0067 |
| E12-PAIRED | direct | stage3_paraphrase | heldout_direct_02 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8600 | 0.8533 | 0.0067 |
| E12-PAIRED | direct | stage3_paraphrase | heldout_direct_03 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8467 | 0.8533 | -0.0067 |
| E12-PAIRED | direct | stage3_paraphrase | heldout_direct_04 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8467 | 0.8533 | -0.0067 |
| E12-CONTROL | direct | dev300 | heldout_direct_01 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7700 | 0.7633 | 0.0067 |
| E12-CONTROL | direct | dev300 | heldout_direct_02 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7767 | 0.7633 | 0.0133 |
| E12-CONTROL | direct | dev300 | heldout_direct_03 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7733 | 0.7633 | 0.0100 |
| E12-CONTROL | direct | dev300 | heldout_direct_04 | 300 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | — | — | — | — | — | — | 0.7667 | 0.7633 | 0.0033 |
| E12-CONTROL | direct | stage3_paraphrase | heldout_direct_01 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8400 | 0.8333 | 0.0067 |
| E12-CONTROL | direct | stage3_paraphrase | heldout_direct_02 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8400 | 0.8333 | 0.0067 |
| E12-CONTROL | direct | stage3_paraphrase | heldout_direct_03 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8333 | 0.8333 | 0.0000 |
| E12-CONTROL | direct | stage3_paraphrase | heldout_direct_04 | 150 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8333 | 0.8333 | 0.0000 |

## Boundary

- Unseen-instruction evaluation tests instruction-template generalization; it does not replace user target thresholds on canonical instructions and does not use final Clean/Official Test or ChartQAPro Holdout.
- Held-out sentinel sets are seen diagnostic items with new instructions; no new training or seed was added.

