# E10 frozen evaluation protocol (v2)

Frozen at: 2026-12-23T23:14:29

**Scope:** Direct and original P2 remain the primary comparison protocols. P3 is a development-only supplementary planning-diagnostic protocol. No final test/holdout access. Existing historical E9/report results are preserved unchanged; corrected v2 metrics are recomputed from the same existing predictions.

## Primary protocols (unchanged)

| protocol | status | prompt | SHA256 |
|---|---|---|---|
| Direct | primary comparison | `v6/scripts/e10_prompts.py::build_direct_prompt` (suffix: `Answer the question using the chart.`) | n/a (native question + suffix) |
| P2 | primary structured comparison (original) | `v4/prompts/v3/P2.txt` / `v6/scripts/e10_prompts.py::build_p2_prompt` | `33cb97b9f76adc69b17041f1274f8db46a9c1b83c95a61e58373f67493fe3e23` |

Direct and P2 prompts are identical for E9, E10-A, and E10-B. No P2/Direct prompt or historical prediction was changed.

## P3 diagnostic protocol (frozen)

- Prompt file: `v6/prompts/P3.txt`
- Prompt SHA256: `c21831b533df03be7c4001bf5348925d64c175e9419f10ac1fa1bfb25493ef31`
- Builder: `v6/scripts/e10_prompts.py::build_p3_prompt`
- Same P3 prompt for E9-432, E10-A, and E10-B; development sets only.
- Required tags, in order: `<plan>lookup|calculate</plan>`, `<evidence>...</evidence>`, `<expression>...</expression>`, `<answer>...</answer>`.
- If no calculation is needed: `<plan>lookup</plan>` and explicitly empty `<expression></expression>`.
- If a calculation is needed: `<plan>calculate</plan>` and a legal arithmetic expression using evidence variable names.

Frozen P3 template (verbatim):

```text
{question}
First decide whether the question needs only a value lookup or an arithmetic calculation. Respond using exactly these four tags in this order:
<plan>lookup or calculate</plan><evidence>a=category|series|value|unit; b=category|series|value|unit</evidence><expression>calculation</expression><answer>final answer</answer>
Inside <plan> write exactly one word: lookup or calculate. Replace every other placeholder with actual chart labels, numbers, or the final answer. Do not write the words "category", "series", "value", or "unit" literally. Use as many evidence entries as needed. If no calculation is needed, use <plan>lookup</plan> and leave the expression empty: <expression></expression>. If a calculation is needed, use <plan>calculate</plan> and write a short arithmetic expression using the evidence variable names. Always include all four tags in the order shown.

```

Frozen P3 development inputs (no inference run in this fix):

| dataset | n | path | SHA256 |
|---|---:|---|---|
| dev300 | 300 | `v6/manifests/eval_inputs/dev300_p3.jsonl` | `c76547814d0c6a9e24f3a5b0250facc89c7f0cbe9d2903e4667270debcab0e13` |
| h_lookup | 150 | `v6/manifests/eval_inputs/h_lookup_p3.jsonl` | `d11461ca5373b8282be841cd2abfd31679287f6f298f24c2744e78278a0386a4` |
| h_full | 300 | `v6/manifests/eval_inputs/h_full_p3.jsonl` | `eea4805153c58cc3d1651328dc7e55750bf66664b1015069841fc3eb8493e004` |

Machine record: `v6/configs/e10_eval_protocol_frozen.json`.
