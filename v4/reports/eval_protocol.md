# ChartFocus evaluation protocol

- Prompt version: `v3-pipe-evidence`
- Evidence: `a=category|series|value|unit; b=category|series|value|unit`
- Inference: BF16, batch 1, greedy, max_new_tokens 512, SDPA.
- Checkpoint selection: `val_selection` Overall Answer Accuracy; tie Human Accuracy; then earlier checkpoint. Final checkpoint is retained only for learning-curve analysis.
- Not used for selection: H-full, Clean Test, Official Test, ChartQAPro Holdout.
- Metrics: Answer Accuracy, Unit-aware Accuracy, Evidence F1, Operation Type Accuracy, Direction-aware Operation Accuracy, Expression Exact Match, Execution Accuracy, Execution Consistency, Format Validity.
- Parser: restricted AST interpreter; no direct eval; supports a/b swap, sum/average commutativity, absolute-difference equivalence, directed subtraction, operand usage counts and ratio direction.
- Checkpoint human/augmented counts use the gold source field only, never prediction metadata.
- Execution tolerance: half a unit in the last displayed decimal of the gold answer; no global 0.05 absolute tolerance for values < 1.
- Prompt manifests: `v4/manifests/v3/`; checkpoint selector: `scripts/select_checkpoint.py`.
- Training config: 3 epochs, save_steps=25, save_total_limit=20, micro batch 2, grad accumulation 8, optim=adamw_torch, max_grad_norm=1.0, lr=1e-4, warmup=0.05, seeds=42.
- QC: original blind audit v2 is preserved at 0/100 and is not marked as a 95% human-audit pass; AI-assisted review is not human blind audit. Engineering gate is PASS; formal training is allowed by that engineering gate only. See `v4/reports/quality_gate.json`.
