# E9 field-aware process supervision smoke summary

E9 keeps the E8 outer loss `0.3*Evidence + 0.2*Expression + 0.5*Answer` (normalized over present segments) and changes only the Evidence token weighting. Mix and E8 are unchanged.

## Frozen field weights

| field | weight |
|---|---:|
| category | 1 |
| series | 1 |
| value | 1 |
| unit | 4 |
| value_separator | 3 |
| separator | 1 |
| variable | 1 |
| evidence_tag | 1 |

Evidence field loss is weighted-mean CE over Evidence tokens: `sum(w_t * CE_t) / sum(w_t)`. Empty units keep the trailing `|` as `value_separator` (weight 3). Cross-field tokens use priority `unit > value_separator > category > series > value > variable > separator > evidence_tag`.

## Unit tests

- `22` tests, status `OK` (includes E9 field mapping/weighting and existing Mix/E8 tests).

## Smoke result

- 64S+64N, 8 steps, 128 samples; calls=64; denominators=[8]; finite=True.
- trainer train_loss `1.70965965`, custom unscaled `1.70965962`, ratio `1.00000002`, scaled `0.21370745`.
- runtime `28.00s`, peak logged memory `14.27 GiB`, final grad norm `3.0460`.
- Adapter checkpoint-8 saved and reloaded: `True` (n=1, errors=0, nonempty=1).

## Field statistics in smoke

| field | token count | weight sum | mean CE | weighted mean CE |
|---|---:|---:|---:|---:|
| category | 529 | 529.0 | 0.9129 | 0.9129 |
| series | 718 | 718.0 | 0.5793 | 0.5793 |
| value | 466 | 466.0 | 0.1739 | 0.1739 |
| unit | 100 | 400.0 | 4.8541 | 4.8541 |
| value_separator | 128 | 384.0 | 0.5968 | 0.5968 |
| separator | 428 | 428.0 | 2.4885 | 2.4885 |
| variable | 128 | 128.0 | 5.5069 | 5.5069 |
| evidence_tag | 365 | 365.0 | 6.7129 | 6.7129 |

## Tokenizer alignment

- Actual tokenizer audit on S training targets: **19166** multi-field tokens; value-separator tokens in S: {'value_separator': 3896}.
- `field_from_labels` rejects any sample whose supervised token IDs differ from full-text re-encoding; all 64 smoke calls passed this check.
- Cross-field priority was unit-tested for spans covering `|;`, `|</`, `|billion`, and `2.5|`.

## Boundary

This is an implementation/unit-test/smoke validation only. Formal E9 training has not been started; no data, model base, outer weights, or existing E8/Mix configuration was changed.

