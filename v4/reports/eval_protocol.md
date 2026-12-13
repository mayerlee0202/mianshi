# ChartFocus evaluation protocol

- Prompt version: `v3-pipe-evidence`
- Evidence: `a=category|series|value|unit; b=category|series|value|unit`
- Inference: BF16, batch 1, greedy, max_new_tokens 512, SDPA.
- Checkpoint selection: `val_selection` Overall Answer Accuracy; tie Human Accuracy; then earlier checkpoint. Final checkpoint is retained only for learning-curve analysis.
- Not used for selection: H-full, Clean Test, Official Test, ChartQAPro Holdout.
- Metrics: Answer Accuracy, Evidence F1, Operation Accuracy, Expression Exact Match, Execution Accuracy, Execution Consistency, Format Validity.
- Parser: restricted AST interpreter; no direct eval; supports a/b swap, sum/average commutativity, abs/difference direction and ratio direction.
- QC: original blind audit v2 is preserved at 0/100 and is not marked as a 95% human-audit pass; AI-assisted review is not human blind audit. Formal training has not started.
