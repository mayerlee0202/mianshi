# E11 preflight report (Phase D)

Generated: 2026-12-27T04:09:33

Status: **READY_FOR_TRAINING_PREFLIGHT_REVIEW_NOT_TRAINED**

- Scope: static config/path/environment checks, CPU data loading test, loss unit tests, and dry-run only. **No GPU optimization step, no smoke training, no formal training, no inference.**
- All checks passed: `True` (25/25).

## E10-A consistency

- E11 build_args compared against real `v6/runs/full_e10_a_s42/args.json` on 39 keys; unexpected differences: [].
- Allowed differences only: dataset (E11), output_dir (v7/runs/full_e11_a_s42). Loss type `v10_e10_a` (E9 field loss 0.30/0.20/0.50); no Plan; dataset_shuffle=false; train_dataloader_shuffle=false; fresh LoRA rank16/alpha32/dropout0.05/all-linear; freeze ViT/aligner; BF16/SDPA; max_length4096; seed/data_seed42.
- Step arithmetic: 3448 samples / batch2 = 1724 microbatches/epoch; 2 epochs = 3448 microbatches; accum8 => 216 optimizer steps/epoch, 432 total; tail 4 microbatches at steps 216 and 432 (E10-A/E9 loss uses current denominator; unchanged).

## Data loading / checks

- E11 rows: 3448 = 974 rewritten + 2474 original (487+487 rewritten sides, 1500 natural). E11 train SHA256 `29a47b1814264cce4806b95bc72f2a6dacf582d1ef09034431c59de598339e20`; index SHA256 `95ca252e40283c12a9643e39d8cb357da1e94d30d729a3242c2b810ceaf6c2fb`.
- All 3448 images exist: True; natural rows unchanged; assistant targets identical; supervised token totals E10-A=117954 / E11=117954.
- Tokenizer/image loading test: image_ok=True, tokenizer_loaded=True; max length estimate 1342 (<=4096).

## Unit tests and dry-run

- Existing E10 training/loss unit tests: returncode 0; log `v7/reports/e11_preflight/loss_unit_test_results.txt`.
- All v7 unit tests: returncode 0; log `v7/reports/e11_preflight/v7_unit_test_results.txt`.
- `train_e11.py --dry-run`: returncode 0, ok=True, output dir created=False; log `dry_run_stdout.txt`, args `dry_run_args.json`.

## Disk and outputs

- Disk available:  GiB; output path `/mnt/hdd/lhy/mianshi/v7/runs/full_e11_a_s42` did not exist and was not created by dry-run.
- Launch remains prohibited until explicit authorization. Checkpoints/logs stay under ignored `v7/runs/` and are not uploaded.
