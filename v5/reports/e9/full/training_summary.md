# E9 full training summary

Source: actual `full_e9_s42` logs, loss stats, args, checkpoint hashes and checkpoint reload validation. No Clean Test or ChartQAPro Holdout was used; no formal evaluation was started.

## Training

| metric | value |
|---|---:|
| Complete | True |
| Epochs / optimizer steps | 2 / 432 |
| Steps per epoch | 216 (+ tail window) |
| Microbatches / samples | 3448 / 6896 |
| Runtime | 1468.94s (24m 29s) |
| Trainer train_loss | 0.153841 |
| Initial → final step loss | 2.446795 → 0.062732 |
| Peak logged memory | 9.26 GiB |
| Grad norm min / mean / max | 0.0615 / 0.7831 / 11.2807 |
| LR initial / final | 4.55e-06 / 0.00e+00 |

## Field weights and tail checks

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

- Tail steps [216, 432]: microbatches=4, samples=8, denominator=4 each; normal calls denominator 8=3440; tail calls denominator 4=8; tail_ok=True.
- Field mapping validation 3,448 records (1,948 S + 1,500 N): True; evidence segment tokens=84670; raw field-span tokens=86618; boundary tokens=1948 assigned to Expression and ignored by E9.
- No unmapped evidence token (log=0), no duplicate field weighting (log=0), no missing answer (log=0).

## Overall segment statistics

| segment | supervised samples | token count | mean CE | weighted contribution mean |
|---|---:|---:|---:|---:|
| evidence | 3896 | 169340 | 0.1493 | 0.0275 |
| expression | 3896 | 28652 | 0.1236 | 0.0143 |
| answer | 6896 | 81736 | 0.1322 | 0.1123 |

## Overall field statistics

| field | tokens | token share | weight sum | weight share | mean CE | weighted mean CE | contribution to Evidence loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| category | 31604 | 18.66% | 31604 | 15.48% | 0.1153 | 0.1153 | 0.0178 |
| series | 39824 | 23.52% | 39824 | 19.51% | 0.0456 | 0.0456 | 0.0089 |
| value | 27982 | 16.52% | 27982 | 13.71% | 0.0620 | 0.0620 | 0.0085 |
| unit | 6404 | 3.78% | 25616 | 12.55% | 0.3107 | 0.3107 | 0.0390 |
| value_separator | 7792 | 4.60% | 23376 | 11.45% | 0.0520 | 0.0520 | 0.0060 |
| separator | 25712 | 15.18% | 25712 | 12.60% | 0.1933 | 0.1933 | 0.0243 |
| variable | 7792 | 4.60% | 7792 | 3.82% | 0.2851 | 0.2851 | 0.0109 |
| evidence_tag | 22230 | 13.13% | 22230 | 10.89% | 0.3827 | 0.3827 | 0.0417 |

## Epoch segment mean CE

| epoch | Evidence | Expression | Answer |
|---:|---:|---:|---:|
| 1 | 0.2765 | 0.2470 | 0.2025 |
| 2 | 0.0222 | 0.0001 | 0.0620 |

## Checkpoint training loss

| step | Trainer step loss | custom unscaled | custom scaled | cumulative Trainer loss |
|---:|---:|---:|---:|---:|
| 54 | 0.092389 | 0.092389 | 0.011549 | 0.721953 |
| 108 | 0.065700 | 0.065700 | 0.008213 | 0.402463 |
| 162 | 0.092952 | 0.092952 | 0.011619 | 0.301856 |
| 216 | 0.097124 | 0.097124 | 0.024281 | 0.248751 |
| 270 | 0.032644 | 0.032644 | 0.004080 | 0.212497 |
| 324 | 0.022338 | 0.022338 | 0.002792 | 0.184754 |
| 378 | 0.069667 | 0.069667 | 0.008708 | 0.167672 |
| 432 | 0.062732 | 0.062732 | 0.015683 | 0.153841 |

## Checkpoints and integrity

- Checkpoints: 8 (E9) complete=True; validation all_verified=True.
- Integrity checks overall_pass: True.
- Runtime errors: [].

No model weights are included in the Git report.
