# E10 Stage-3 final data audit (frozen before inference)

Generated: 2026-12-27T01:04:09

Review source: **AI-assisted review** (`Codex_AI_semantic_review`) integrated by script. This is not a human gold annotation and not a human-authored real-user question dataset.

## Review integration

- Review decisions (pair_id key, no row-number association): {'accept': 132, 'revise': 16, 'uncertain': 2, 'reject': 0}.
- Selected versions: {'suggested': 116, 'custom_naturalization': 16, 'edited_question': 18}.
- Uncertain retained in 150 and excluded from 148: S3P011 (`visual_precision_risk`), S3P080 (`source_field_risk`). No uncertain item was relabeled as human-accepted.
- 148 sensitivity subset is a strict subset excluding only S3P011/S3P080; final questions were frozen before any model prediction was read.

## Final data checks

- all structural checks pass: `True`; 150 pairs / 150 unique parents; 75 lookup + 75 calculate; operations {'difference': 19, 'sum': 19, 'average': 19, 'ratio': 18}; original question/gold/image preserved exactly; no duplicate/empty final question.
- Validation details: `final_validation.json`; full per-item fields: `v6/data/e10_stage3/final/paired_eval_150.jsonl`, `review_decisions.csv`, `final_index.csv`.

## Natural-language diversity (original / initial / final)

| version | mean words | first-word top | top1 first-word share | unique opening-3 | top opening-3 share | unique skeleton | top skeleton share | Jaccard vs original mean | char edit sim mean | token edit sim mean |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 15.2733 | what (55) | 0.3667 | 46 | 0.2733 | 17 | 0.2733 | 1.0 | 1.0 | 1.0 |
| initial | 12.36 | what (121) | 0.8067 | 57 | 0.2933 | 75 | 0.06 | 0.4813 | 0.4913 | 0.3784 |
| final | 13.0133 | how (45) | 0.3 | 87 | 0.08 | 144 | 0.02 | 0.3982 | 0.3763 | 0.2388 |

- Final vs initial changed: 130/150 (share 0.8667); no mechanical first-word quota was imposed; targeted custom naturalizations were applied to 16 accepted items.
- Detailed first-word/top-2/top-3 distributions, delexicalized skeletons, per-operation template repetition, edit distances and per-pair metrics: `diversity_report.json`, `diversity_by_operation.csv`, `lexical_by_pair.csv`.

## Frozen files and SHA256

```
35505f77eb5e938109c9845a3c045f933b9c6f59c09ae27a80e633261dd4f876  v6/data/e10_stage3/final/paired_eval_150.jsonl
cd32e9a98444fcb9b06cdd528377271000fdf76494a88b068efc3c825cde544d  v6/data/e10_stage3/final/paired_eval_148_sensitivity.jsonl
fd604c2bedab871b66efa812b7dbe6f46d83bdd6c087f69cb35a9f99ba309b0d  v6/data/e10_stage3/final/final_index.csv
f0af25cffeb9c25577ccbbb9c0885d2864cf03f54d3bb9014d0cb3c83e12082e  v6/data/e10_stage3/final/review_decisions.csv
94f6fe781a2e9d554bd77c2b42175aaf88cb4b7a6592778f1797cb825c0f60ea  v6/data/e10_stage3/final/frozen_manifest.json
```

Freeze rule: these questions and gold fields are immutable with respect to inference results; do not select/rewrite samples after seeing predictions.
