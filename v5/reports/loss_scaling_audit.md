# D2.1 loss scaling audit

## Installed versions

- ms-swift: 4.6.2
- Transformers: 4.57.6
- Accelerate: 1.16.0
- Trainer class used by both arms: `Seq2SeqTrainer`

## Actual call chain

1. `v5/segment_loss.py:SegmentLoss.__call__`
   - Receives `outputs` and `labels` from `Seq2SeqTrainer.compute_loss`.
   - Calls `loss_and_stats(...)`, returning a per-sample unscaled mean loss vector.
   - Before the fix it returned `loss.mean()` without dividing by the current gradient-accumulation window size.

2. `transformers/trainer.py:compute_loss` (4.57.6)
   - `swift/trainers/seq2seq_trainer.py:212-214` calls the registered custom `compute_loss_func` (`MixLoss`/`E8Loss`) and passes `trainer=self`.
   - `Seq2SeqTrainer.__init__` sets `self.model_accepts_loss_kwargs = True` at line 31; with a custom loss function, `self.compute_loss_func` is non-`None`.

3. `transformers/trainer.py:training_step` lines 4058-4071
   - The only in-Trainer loss normalization is lines 4060-4064:
     ```python
     if (not self.model_accepts_loss_kwargs or num_items_in_batch is None) and self.compute_loss_func is None:
         loss = loss / self.current_gradient_accumulation_steps
     ```
   - For this custom-loss path, both conditions are false: `compute_loss_func` is not `None`, and Swift sets `model_accepts_loss_kwargs=True`. Therefore `Trainer.training_step` performs **no** division by gradient accumulation steps.

4. `transformers/trainer.py:create_accelerator_and_postprocess` lines 5442-5512
   - Line 5443 explicitly says: `We explicitly don't rely on the Accelerator to do gradient accumulation`.
   - `Accelerator(**args)` is constructed without `gradient_accumulation_steps`; the constructed Accelerator has `gradient_accumulation_steps == 1` (verified in the actual experiment JSON).

5. `accelerate/accelerator.py:backward` lines 2755-2767
   - For non-DeepSpeed, Accelerator divides by `self.gradient_accumulation_steps` (line 2757).
   - Here that value is 1, so this is a no-op.

6. `SegmentLoss.__call__` -> `Trainer.training_step` -> `Accelerator.backward` -> `Parameter.grad`
   - Before the fix, no step divided the loss by gradient accumulation. Every micro-batch contributed its full per-sample mean to `.grad`, so 8 micro-batches produced an 8x gradient (and 4 micro-batches produced 4x). The 8x difference between Trainer-reported loss and custom loss was the same missing normalization; `train_loss` is accumulated across micro-batches.

## Fix applied

- In `SegmentLoss.__call__`, after computing the raw per-sample mean loss, divide by:
  `self.trainer.current_gradient_accumulation_steps`
- Transformers sets this field in `trainer.py` line 2621 to `len(batch_samples)` for the current optimization window, including partial tail windows. It is not a hard-coded 8:
  - formal 3,448 samples, batch size 2, GAS 8: full windows use 8; the final 4-micro-batch tail uses 4.
  - 6-sample tail experiment: B uses 3 micro-batches; C uses 6 micro-batches.
- No double normalization: `Trainer.training_step` does not divide this custom-loss path, and Accelerator's GAS is 1.
- `loss_stats` retains the unscaled per-sample/statistical losses and additionally records `gradient_accumulation_denominator` and `loss_mean_scaled`.

## Verification

### Pre-fix diagnostic (actual Swift Trainer backward path, Mix, BF16)

- 8 samples = 4 N + 4 S; A batch 8/GAS 1, B batch 2/GAS 4, C batch 1/GAS 8.
- B/A gradient norm ratio: **3.9959**; C/A: **7.9523**.
- Tail 6 samples: B/A **3.0411** (3 micro-batches), C/A **5.9947** (6 micro-batches).
- This confirms unnormalized gradients, not merely a logging discrepancy.

### Post-fix gradient equivalence

- Production BF16: B/A and C/A gradient norm ratios are 0.9941-1.0140; cosine similarities 0.9984-0.9991; relative L2 errors 4.1-5.8%. This is BF16 batch-shape/accumulation numeric residual.
- FP32 control on the same samples, model initialization, data order, and Trainer path: ratios 0.999996-0.999999; cosine 1.000000; relative L2 errors 1e-5-3e-5.
- No 4x or 8x scaling remains. Thresholds and all metrics are recorded in `v5/reports/gradient_equivalence.json`.

### Smoke rerun after fix

- Mix: custom unscaled 1.840188, Trainer `train_loss` **1.840188** (ratio 1.000000003).
- E8: custom unscaled 1.687668, Trainer `train_loss` **1.687668** (ratio 1.000000003).
- Both smoke runs used `current_gradient_accumulation_steps=8`; final grad norms were 3.2928 (Mix) and 3.0722 (E8), down ~8x from the pre-fix smoke values.
- Adapter checkpoint-8 reloads were re-run with the actual inference script; both produced 1 prediction and 0 inference errors.

## Segment logging fix

- `ce_sum`: per-segment CE sum over all supervised tokens in the batch.
- `token_count`: per-segment valid token count.
- `supervised_samples`: number of samples that actually contain each segment.
- `segment_mean_ce`: `ce_sum / token_count`; `null` when absent instead of zero.
- `weighted_contribution_sum/mean`: per-segment contribution from the normalized Mix/E8 sample weights.
- Natural samples contribute only Answer; their absent Evidence/Expression segments are excluded from CE denominators.
