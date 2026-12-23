# E10 order / shuffle audit

Seed: 42; permutation SHA256: `c2475af8ec509a12db60f8e275dfc8288718a0019a3573ee7581c97c091ee903`; permutation file: `v6/manifests/e10_shuffle_permutation.json`

## E10 before -> after

| property | before (blocked 974/974/1500) | after (seed42 shuffle) |
|---|---:|---:|
| max consecutive same task type | 1500 | 7 |
| task counts | `{'calculate': 974, 'lookup': 974, 'natural': 1500}` | `{'lookup': 974, 'calculate': 974, 'natural': 1500}` |
| 16-window max calculate / lookup / natural | `{'calculate': {'min': 0, 'max': 16, 'mean': 4.530232558139535, 'blocks_with': 61, 'full_blocks': 215}, 'lookup': {'min': 0, 'max': 16, 'mean': 4.530232558139535, 'blocks_with': 62, 'full_blocks': 215}, 'natural': {'min': 0, 'max': 16, 'mean': 6.93953488372093, 'blocks_with': 94, 'full_blocks': 215}}` | `{'calculate': {'min': 0, 'max': 9, 'mean': 4.511627906976744, 'blocks_with': 214, 'full_blocks': 215}, 'lookup': {'min': 0, 'max': 9, 'mean': 4.52093023255814, 'blocks_with': 214, 'full_blocks': 215}, 'natural': {'min': 1, 'max': 12, 'mean': 6.967441860465116, 'blocks_with': 215, 'full_blocks': 215}}` |
| 100-window max calculate / lookup / natural | `{'calculate': {'min': 0, 'max': 100, 'mean': 28.647058823529413, 'blocks_with': 10, 'full_blocks': 34}, 'lookup': {'min': 0, 'max': 100, 'mean': 28.647058823529413, 'blocks_with': 11, 'full_blocks': 34}, 'natural': {'min': 0, 'max': 100, 'mean': 42.705882352941174, 'blocks_with': 15, 'full_blocks': 34}}` | `{'calculate': {'min': 21, 'max': 34, 'mean': 28.11764705882353, 'blocks_with': 34, 'full_blocks': 34}, 'lookup': {'min': 18, 'max': 42, 'mean': 28.352941176470587, 'blocks_with': 34, 'full_blocks': 34}, 'natural': {'min': 34, 'max': 54, 'mean': 43.529411764705884, 'blocks_with': 34, 'full_blocks': 34}}` |

A/B bodies and both indexes use the same permutation; A/B shared fields and calc/lookup parent pairing remain invariant; natural content is unchanged.

## E9 actual order / sampler audit

- `build_mix.py` first shuffled mix.jsonl with `random.Random(42)`; mix_index file order max S/N run=12.
- E9 training args: `dataset_shuffle=True`, `train_dataloader_shuffle=False`, `seed=42`, `data_seed=42`, `dataloader_num_workers=0`, `dataloader_drop_last=False`.
- Swift source confirms `dataset_shuffle=True` invokes an additional HF Dataset.shuffle during load; `train_dataloader_shuffle=False` selects the sequential sampler over that already-shuffled dataset. Exact runtime permutation was not logged; E9 was not retrained.
- E10 uses the explicit permutation above, so E10 training must pass `--dataset_shuffle false` (and keep `--train_dataloader_shuffle false`) to keep effective order equal to the audited order. This deliberate control difference and E9's extra shuffle are recorded as confounds.

Window CSVs: `e10_order_windows16_{pre,post}.csv`, `e10_order_windows100_{pre,post}.csv`, `e9_order_windows{16,100}.csv`.
