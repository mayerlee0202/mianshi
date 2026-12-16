# D6 preparation report (data-driven)

Scope: D6 scripts, regenerated 40-pair counterfactual data and development-set functional checks only. No final test question/answer was read and no model was formally evaluated.

## Counterfactual audit (computed from manifest, images and HTML)

| check | actual |
|---|---:|
| pairs | 40 |
| unique parent charts | 40 |
| unique source images | 40 |
| rendered images present | 80 |
| unique image hashes | 80 |
| operations | {"sum": 10, "difference": 10, "average": 10, "ratio": 10} |
| strict display-tolerance disjoint | 40/40 |
| actual 5% relative-tolerance disjoint | 40/40 |
| same numeric answer cannot pass both | 40/40 |
| rendered title is original series only | 40/40 |
| readability checks | 40/40 |
| unique questions | 40/40 |
| minimum non-white pixel fraction | 0.0949 |
| review HTML images | 80 |
| counterfactual audit all_pass | True |

## Evaluation-script ID and answer-extraction tests

| check | actual |
|---|---:|
| counterfactual_duplicate_rejected | True |
| counterfactual_missing_rejected | True |
| counterfactual_extra_rejected | True |
| final_eval_duplicate_rejected | True |
| final_eval_missing_rejected | True |
| final_eval_extra_rejected | True |
| qpro_xml_answer_extracted | True |

## Development-set functional checks

- dev_300 final scorer: n=300, content_answer_accuracy=0.7633333333333333
- counterfactual evaluator self-test: n_pairs=40, paired_answer_accuracy=1.0
- efficiency summarizer on dev_300 E0: n=300, mean_tokens=4.323333333333333, p95_tokens=7.0, mean_latency_ms=405.3551, p95_latency_ms=525.824, tokens_per_second=10.665545674233119

## Files

```text
v5/d6/run_final_eval.py
v5/d6/build_counterfactual.py
v5/d6/evaluate_counterfactual.py
v5/d6/benchmark_efficiency.py
v5/d6/counterfactual_manifest.jsonl
v5/d6/counterfactual_review.html
v5/d6/counterfactual_audit.json
v5/d6/preparation_report.md
```

## Definitions

- paired_answer_accuracy: both original and counterfactual final answers are correct.
- evidence_update_accuracy: among pairs where original target evidence matches original gold, fraction where counterfactual target evidence matches the changed gold.
- answer_update_accuracy: among pairs where original answer is correct, fraction where counterfactual answer is correct.
- non_target_evidence_consistency: non-target evidence matches original gold in both original and counterfactual outputs; both-present denominator variant also reported.
