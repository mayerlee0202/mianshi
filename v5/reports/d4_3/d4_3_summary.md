# D4.3 paired parseable-subset audit

This is a post-hoc diagnostic on the H-full 300 predictions; it does not replace the full-set D4/D4.1/D4.2 metrics. Common parseable = all three models' lenient Evidence parse succeeds.

Subset counts: {'common_parseable': 251, 'only_Mix_parseable': 29, 'only_E8_parseable': 6, 'neither_parseable': 14}

## Common parseable subset (n=251)

| model | ignore-unit Evidence F1 | unit-kept Evidence F1 | execution accuracy | answer accuracy |
|---|---:|---:|---:|---:|
| E7 | 93.82% | 87.85% | 88.05% | 92.03% |
| Mix | 90.84% | 61.16% | 77.29% | 86.45% |
| E8 | 91.04% | 43.43% | 87.65% | 91.24% |

## Interpretation correction

- On the full 300, ignore-unit F1 is E7 93.50%, Mix 85.00%, E8 77.67%; this includes samples where lenient parsing fails and therefore scores zero.
- On the common parseable 251 subset, ignore-unit F1 is E7 93.82%, Mix 90.84%, E8 91.04%: E8 is essentially at Mix level under this diagnostic. E8 execution accuracy is 87.65% vs Mix 77.29% and E7 88.05% on the same subset.
- However, E8's unit-kept F1 on the subset is 43.43% vs Mix 61.16% and E7 87.85%, so unit/structure output quality remains a real defect and E9 target.
- The subset is selected by a post-outcome parse criterion (251/300) and is subject to selection bias; it cannot replace full-set strict scores or the failed preset D4 criteria.

The prior D4.2 statement that full-set ignore-unit decline alone proves a real visual evidence extraction loss is therefore too strong; the defensible statement is: pure parseability/unit effects explain a substantial part, but unit-kept evidence quality still differs strongly and execution/format reliability remains a problem.
