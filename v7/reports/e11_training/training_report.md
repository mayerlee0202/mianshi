# E11 formal training report (E11-A / seed42 / checkpoint432)

Generated: 2026-12-27T04:59:15

Status: **E11_TRAINING_COMPLETE**

- Training command: `CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/mnt/hdd/lhy/mianshi /mnt/hdd/lhy/env/chart_focus/bin/python v7/scripts/train_e11.py --phase full --output-dir /mnt/hdd/lhy/mianshi/v7/runs/full_e11_a_s42`
- Dataset: `v7/data/e11/e11_train.jsonl` (3448 rows; SHA256 `29a47b1814264cce4806b95bc72f2a6dacf582d1ef09034431c59de598339e20`); fresh LoRA from base; config matched E10-A except dataset/output_dir.
- Checkpoint 432: `v7/runs/full_e11_a_s42/checkpoint-432`; checkpoints 54…432 all complete: `True`; weight files are under ignored `v7/runs/` and NOT committed/uploaded.
- Progress: 432/432 optimizer steps; loss rows 3448; non-finite rows 0; tail denominators 4 at 8 tail microbatches and 8 elsewhere.
- Runtime: **1473.0965 s** (24.55 min); train_loss **0.16388909720289693**; final-step loss **0.007952721789479256**; final token_acc **0.9973753280839895**; final memory 19.26 GiB.
- E10-A reference: runtime 1486.53 s, train_loss 0.16425119, final-step loss 0.00771718, final token_acc 0.99737533 (comparable, not model selection by loss).
- Checks all pass: `True` (13/13).
- No E11 evaluation or final-test/holdout access was performed in this training step; no model weights committed/uploaded.
