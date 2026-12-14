# D1/D2 summary

## D1 mix

- total: 3448 (S=1948, N=1500)
- overlaps: {'N_S_parents': 0, 'N_S_tables': 0, 'N_S_images': 0, 'S_H_parents': 0, 'S_H_tables': 0, 'N_H_parents': 0, 'N_H_tables': 0}
- max input tokens: 1342; truncated: 0
- S segment shares: {'evidence_tokens': 0.6905973703957456, 'expression_tokens': 0.11684773743107892, 'answer_tokens': 0.19255489217317542}
- S segment totals: {'evidence_tokens': 84670, 'expression_tokens': 14326, 'answer_tokens': 23608}

## D2 loss and smoke

- unit tests: 11/11 status=OK (auto-read from v5/reports/loss_tests.txt)
- trainer_class: Seq2SeqTrainer; Mix/E8 share the same Swift Trainer and data order; only loss_type differs (v5_mix vs v5_e8).
- segment alignment examples: 10 (S=5, N=5); natural samples answer-only=True.

| mode | custom loss (unscaled) | scaled loss | trainer train_loss | grad_norm | peak memory | evidence tokens | expression tokens | answer tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mix | 1.8402 | 0.2300 | 1.8402 | 3.2928 | 13.69GB | 2862 | 465 | 1519 |
| e8 | 1.6877 | 0.2110 | 1.6877 | 3.0722 | 13.69GB | 2862 | 465 | 1519 |

Segment CE means exclude absent segments from the denominator; N samples contribute only answer tokens.
No formal training was started; Clean Test and ChartQAPro Holdout were not used.
