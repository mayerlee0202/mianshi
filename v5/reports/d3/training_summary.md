# D3 formal training summary

Source: actual `logging.jsonl`, `loss_stats.jsonl`, `train.log`, `args.json`, checkpoint hashes, and adapter validation predictions.

Note: Mix and E8 optimize different objectives (equal token CE vs 0.3/0.2/0.5 segment weights); total loss is not comparable as an algorithm ranking.

## Training completion and optimization

| arm | complete | epochs | optimizer steps | microbatches | samples | runtime | initial step loss | final step loss | train_loss | peak memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mix | True | 2 | 432 | 3448 | 6896 | 1328.20s (22m 8s) | 2.621619 | 0.057466 | 0.161717 | 8.06 GiB |
| e8 | True | 2 | 432 | 3448 | 6896 | 1360.33s (22m 40s) | 2.393749 | 0.052799 | 0.151880 | 8.07 GiB |

## Gradient and tail checks

| arm | grad norm min / mean / max | lr initial / final | tail steps | tail microbatches | tail samples | tail denominator | denominators |
|---|---:|---:|---|---:|---:|---:|---|
| mix | 0.0715 / 0.8128 / 11.9122 | 4.55e-06 / 0.00e+00 | [216, 432] | 4 | 8 | [4] | 8 calls=3440, 4 calls=8 |
| e8 | 0.0728 / 0.7908 / 11.4434 | 4.55e-06 / 0.00e+00 | [216, 432] | 4 | 8 | [4] | 8 calls=3440, 4 calls=8 |

## Segment CE (token-weighted, absent segments excluded) and weighted contribution

| arm | segment | supervised samples | token count | mean CE | weighted contribution mean |
|---|---|---:|---:|---:|---:|
| mix | evidence | 3896 | 169340 | 0.1227 | 0.0487 |
| mix | expression | 3896 | 28652 | 0.1410 | 0.0094 |
| mix | answer | 6896 | 81736 | 0.1425 | 0.1039 |
| e8 | evidence | 3896 | 169340 | 0.1443 | 0.0254 |
| e8 | expression | 3896 | 28652 | 0.1229 | 0.0142 |
| e8 | answer | 6896 | 81736 | 0.1324 | 0.1125 |

## Per-epoch segment mean CE

| arm | epoch | Evidence | Expression | Answer |
|---|---:|---:|---:|---:|
| mix | 1 | 0.2312 | 0.2818 | 0.2196 |
| mix | 2 | 0.0141 | 0.0001 | 0.0655 |
| e8 | 1 | 0.2675 | 0.2456 | 0.2025 |
| e8 | 2 | 0.0211 | 0.0002 | 0.0624 |

## Checkpoint training loss

| arm | step | Trainer step loss | custom unscaled | custom scaled | cumulative Trainer loss |
|---|---:|---:|---:|---:|---:|
| mix | 54 | 0.082419 | 0.082419 | 0.010302 | 0.784009 |
| mix | 108 | 0.074929 | 0.074929 | 0.009366 | 0.433782 |
| mix | 162 | 0.092121 | 0.092121 | 0.011515 | 0.323021 |
| mix | 216 | 0.099329 | 0.099329 | 0.024832 | 0.264576 |
| mix | 270 | 0.037015 | 0.037015 | 0.004627 | 0.225004 |
| mix | 324 | 0.024701 | 0.024701 | 0.003088 | 0.195099 |
| mix | 378 | 0.067689 | 0.067689 | 0.008461 | 0.176645 |
| mix | 432 | 0.057466 | 0.057466 | 0.014366 | 0.161717 |
| e8 | 54 | 0.070066 | 0.070066 | 0.008758 | 0.706735 |
| e8 | 108 | 0.064737 | 0.064737 | 0.008092 | 0.394484 |
| e8 | 162 | 0.093326 | 0.093326 | 0.011666 | 0.296324 |
| e8 | 216 | 0.092050 | 0.092050 | 0.023012 | 0.244450 |
| e8 | 270 | 0.031588 | 0.031588 | 0.003948 | 0.208955 |
| e8 | 324 | 0.021741 | 0.021741 | 0.002718 | 0.181972 |
| e8 | 378 | 0.069617 | 0.069617 | 0.008702 | 0.165345 |
| e8 | 432 | 0.052799 | 0.052799 | 0.013200 | 0.151880 |

## Checkpoint inventory and validation

- Inventory: 16 checkpoints, all complete=True.
- Adapter validation on 4 training samples for checkpoint-216/432: all_verified=True.
- Data order identical (Mix vs E8, 3,448 microbatch sequence): True.
- Integrity overall_pass: True.

No Clean Test or ChartQAPro Holdout was used; no D4 evaluation was started.
