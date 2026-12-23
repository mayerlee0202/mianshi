# E10 loss compatibility report

Tests: 19 ran; all pass: True; log: `v6/reports/unit_tests.txt`.

## E10-A compatibility

- Single-operand Evidence: supported; `field_from_labels` maps category/series/value/unit/separators/evidence tags, including empty trailing unit tokens.
- Empty Expression (`<expression></expression>`): supported; tag tokens remain in expression segment, no division by zero, no NaN, sample is not dropped.
- Non-empty Expression / different lengths / units: covered by unit tests and mixed padded batch test.
- Natural answer-only records: unchanged; only answer segment is present and normalized weight equals 1.0 (same as E9).
- Multimodal image tokens and user prompt tokens are outside supervised labels; test covers masked prefix and segment ids; Swift-encoded token counts confirm only assistant target tokens contribute supervised tokens.

## E10-B compatibility finding

`v5.segment_loss.segment_from_labels` does **not** recognize `<plan>...</plan>`. Because the plan tag precedes Evidence, its supervised tokens have segment -1 and E9 loss raises `token outside segment`.

### Minimal modification (no new loss hyperparameter)

1. Recognize optional `<plan>lookup</plan>` / `<plan>calculate</plan>` in the tag scanner.
2. Map plan tokens to the **existing ANSWER segment (id 2)**. Existing outer weight 0.50 and gradient normalization apply; no new weight is introduced.
3. Keep evidence field mapping unchanged; plan tokens are not evidence fields and never enter E9 field weighting.
4. Use `v6/scripts/loss_compat.py::segment_from_labels_with_plan` (or `e9_loss_with_plan_compat`) as a drop-in compatibility wrapper; v5 source remains untouched.

Plan supervision evidence: E10-B has 1,948 plan-prefixed process samples and 11,688 supervised plan tokens (5,844 calculate + 5,844 lookup) versus 0 in E10-A; unit tests confirm plan tokens receive segment id 2 and finite loss. All 19 tests pass.

## Test coverage

- pure plan compatibility: v5 failure captured, wrapper succeeds
- single-operand / empty-expression lookup
- natural answer-only behavior
- differing units and sequence lengths
- mixed padded batch with plan/lookup/natural
- masked user/image prefix not supervised
- E10 data construction checks
- E10 loss wrappers vs E9 scalar equivalence; plan-token supervision; contribution accounting; training arg construction; evaluator helper checks
